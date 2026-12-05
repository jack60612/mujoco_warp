# Copyright 2025 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Graph-capturable cuSOLVER factorizations for sparse Newton."""

import ctypes as ct

import warp as wp

from mujoco_warp._src import types
from mujoco_warp._src.types import OverflowType

# Preserve the production medium/large-model row-space and inverse threshold.
MIN_ROW_NEWTON_NV = 256


def use_row_newton(m: types.Model, d: types.Data) -> bool:
  """Whether the exact row-space Newton path applies to this model and data."""
  return (
    m.opt.solver == types.SolverType.NEWTON
    and m.opt.integrator == types.IntegratorType.DISCRETE
    and m.opt.cone == types.ConeType.ELLIPTIC
    and m.is_sparse
    and m.efm_qH_coupled
    and m.nflex == 0
    and m.nefmK == 0
    and not m.efm0_active
    and not m.has_flex_passive
    and not (m.opt.enableflags & types.EnableBit.SLEEP)
    and d.nworld == 1
    and d.newton_row_capacity > 0
    and m.nv >= MIN_ROW_NEWTON_NV
  )



@wp.kernel
def _select(nefc: wp.array[int], done: wp.array[bool], capacity: int, lower: int, upper: int,
            flags: wp.array[int]):
  world = wp.tid()
  flags[world] = int(not done[world] and nefc[world] <= capacity and nefc[world] > lower and nefc[world] <= upper)


@wp.kernel
def _pack(world: int, size: int, nefc: wp.array[int], h: wp.array3d[wp.float64],
          x: wp.array2d[wp.float64], packed: wp.array[wp.float32], rhs: wp.array2d[wp.float32],
          original: wp.array2d[wp.float64]):
  i, j = wp.tid()
  n = nefc[world]
  base = world * h.shape[1] * h.shape[1]
  value = wp.float32(0.0)
  if i < n and j < n:
    value = wp.float32(h[world, j, i])
  elif i == j:
    value = wp.float32(1.0)
  packed[base + i * size + j] = value
  if j == 0:
    v = wp.float64(0.0)
    if i < n:
      v = x[world, i]
      original[world, i] = v
      x[world, i] = wp.float64(0.0)
    rhs[world, i] = wp.float32(v)


@wp.kernel
def _add(world: int, nefc: wp.array[int], rhs: wp.array2d[wp.float32], x: wp.array2d[wp.float64]):
  i = wp.tid()
  if i < nefc[world]:
    x[world, i] += wp.float64(rhs[world, i])


_RESIDUAL_SPLIT_K = 16


@wp.kernel
def _residual_split(world: int, nefc: wp.array[int], h: wp.array3d[wp.float64],
                    x: wp.array2d[wp.float64], partials: wp.array2d[wp.float64]):
  chunk, row = wp.tid()
  n = nefc[world]
  acc = wp.float64(0.0)
  if row < n:
    start = (chunk * n) // _RESIDUAL_SPLIT_K
    end = ((chunk + 1) * n) // _RESIDUAL_SPLIT_K
    for col in range(start, end):
      acc += h[world, col, row] * x[world, col]
  partials[chunk, row] = acc


@wp.kernel
def _residual_finish(world: int, nefc: wp.array[int], b: wp.array2d[wp.float64],
                     partials: wp.array2d[wp.float64], rhs: wp.array2d[wp.float32],
                     residual64: wp.array2d[wp.float64]):
  row = wp.tid()
  n = nefc[world]
  value = wp.float64(0.0)
  if row < n:
    acc = wp.float64(0.0)
    for chunk in range(_RESIDUAL_SPLIT_K):
      acc += partials[chunk, row]
    value = b[world, row] - acc
  residual64[world, row] = value
  rhs[world, row] = wp.float32(value)


@wp.kernel
def _reset_refinement(world: int, count: wp.array[int]):
  count[world] = 0


@wp.kernel(module="unique", enable_backward=False)
def _refinement_state(world: int, advance: bool, nefc: wp.array[int], residual64: wp.array2d[wp.float64],
                      b: wp.array2d[wp.float64], info: wp.array2d[int], count: wp.array[int],
                      active: wp.array[int], overflow: wp.array[int]):
  _, tid = wp.tid()
  rr = wp.float64(0.0)
  bb = wp.float64(0.0)
  for i in range(tid, nefc[world], wp.block_dim()):
    r = residual64[world, i]
    rr += r * r
    bb += b[world, i] * b[world, i]
  rs = wp.tile_reduce(wp.add, wp.tile(rr, preserve_type=True))
  bs = wp.tile_reduce(wp.add, wp.tile(bb, preserve_type=True))
  if tid == 0:
    if advance:
      count[world] += 1
    failed = info[world, 0] != 0 or info[world, 1] != 0 or not wp.isfinite(rs[0])
    inaccurate = rs[0] > wp.float64(1.0e-24) * bs[0]
    active[world] = int(not failed and inaccurate and count[world] < 8)
    if failed or (inaccurate and count[world] >= 8):
      wp.atomic_or(overflow, world, wp.static(OverflowType.NEWTON_REFINEMENT))
      wp.printf("Newton cuSOLVER refinement failed world %d: info %d %d residual2 %.17e rhs2 %.17e\n",
                world, info[world, 0], info[world, 1], rs[0], bs[0])


class Backend:
  """cuSOLVER handle created before graph capture begins."""

  def __init__(self):
    self.lib = ct.CDLL("libcusolver.so.12")
    p, i = ct.c_void_p, ct.c_int
    self.lib.cusolverDnCreate.argtypes = [ct.POINTER(p)]
    self.lib.cusolverDnDestroy.argtypes = [p]
    self.lib.cusolverDnSetStream.argtypes = [p, p]
    self.lib.cusolverDnSpotrf_bufferSize.argtypes = [p, i, i, p, i, ct.POINTER(i)]
    self.lib.cusolverDnSpotrf.argtypes = [p, i, i, p, i, p, i, p]
    self.lib.cusolverDnSpotrs.argtypes = [p, i, i, i, p, i, p, i, p]
    if wp.get_stream().is_capturing:
      raise RuntimeError("cuSOLVER backend must be created before CUDA graph capture")
    self.stream = wp.Stream()
    self.handle = p()
    self._check_status(self.lib.cusolverDnCreate(ct.byref(self.handle)))
    self._check_status(self.lib.cusolverDnSetStream(self.handle, p(self.stream.cuda_stream)))
    # Create the cached event before capture begins.
    self.stream.cached_event

  def __del__(self):
    if getattr(self, "handle", None):
      self.lib.cusolverDnDestroy(self.handle)

  @staticmethod
  def _check_status(status):
    if status:
      raise RuntimeError(f"cuSOLVER failed with status {status}")



class Solver:
  """Device buffers and a cuSOLVER handle reused across captured solver calls."""

  def __init__(self, worlds, capacity, backend=None):
    self.backend = backend if backend is not None else Backend()
    self.lib = self.backend.lib
    self.handle = self.backend.handle
    self.worlds = worlds
    self.capacity = capacity
    self.buckets = sorted({
      min(capacity, n)
      for n in (256, 512, 640, 768, 832, 896, 960, 1024, 1152, 1280, 1536, 2048, 4096, capacity)
    })
    self.matrix = wp.empty((worlds * capacity * capacity,), dtype=wp.float32)
    self.rhs = wp.empty((worlds, capacity), dtype=wp.float32)
    self.original = wp.empty((worlds, capacity), dtype=wp.float64)
    self.residual64 = wp.empty((worlds, capacity), dtype=wp.float64)
    self.residual_partials = wp.empty((_RESIDUAL_SPLIT_K, capacity), dtype=wp.float64)
    self.info = wp.empty((worlds, 4), dtype=int)
    self.flags = [wp.empty((worlds,), dtype=int) for _ in self.buckets]
    self.refine_count = wp.empty((worlds,), dtype=int)
    self.refine_active = wp.empty((worlds,), dtype=int)
    p, i = ct.c_void_p, ct.c_int
    sizes = []
    for n in self.buckets:
      size = i()
      self._check_status(self.lib.cusolverDnSpotrf_bufferSize(self.handle, 0, n, p(self.matrix.ptr), n, ct.byref(size)))
      sizes.append(size.value)
    self.work = wp.empty(max(sizes), dtype=wp.float32)

  _check_status = staticmethod(Backend._check_status)

  def _call(self, function, *args):
    current = wp.get_stream()
    self.backend.stream.wait_stream(current)
    self._check_status(function(*args))
    current.wait_stream(self.backend.stream)

  def row_solve(self, nefc, done, h, x, overflow):
    lower = 0
    for size, flags in zip(self.buckets, self.flags):
      wp.launch(_select, dim=self.worlds, inputs=[nefc, done, self.capacity, lower, size], outputs=[flags])
      for world in range(self.worlds):
        def solve(world=world, size=size):
          wp.launch(_pack, dim=(size, size), inputs=[world, size, nefc, h, x], outputs=[self.matrix, self.rhs, self.original])
          mat = ct.c_void_p(self.matrix.ptr + world * self.capacity * self.capacity * 4)
          rhs = ct.c_void_p(self.rhs.ptr + world * self.capacity * 4)
          info = self.info.ptr + world * 16
          self._call(self.lib.cusolverDnSpotrf, self.handle, 0, size, mat, size, ct.c_void_p(self.work.ptr), self.work.size, ct.c_void_p(info))
          self._call(self.lib.cusolverDnSpotrs, self.handle, 0, size, 1, mat, size, rhs, size, ct.c_void_p(info + 4))
          wp.launch(_add, dim=size, inputs=[world, nefc, self.rhs], outputs=[x])
          wp.launch(_reset_refinement, dim=1, inputs=[world], outputs=[self.refine_count])
          def update_state(advance):
            wp.launch(_residual_split, dim=(_RESIDUAL_SPLIT_K, size), inputs=[world, nefc, h, x],
                      outputs=[self.residual_partials], block_dim=128)
            wp.launch(_residual_finish, dim=size, inputs=[world, nefc, self.original, self.residual_partials],
                      outputs=[self.rhs, self.residual64], block_dim=128)
            wp.launch_tiled(_refinement_state, dim=1,
                            inputs=[world, advance, nefc, self.residual64, self.original, self.info],
                            outputs=[self.refine_count, self.refine_active, overflow], block_dim=256)
          update_state(False)
          def refine():
            self._call(self.lib.cusolverDnSpotrs, self.handle, 0, size, 1, mat, size, rhs, size, ct.c_void_p(info + 4))
            wp.launch(_add, dim=size, inputs=[world, nefc, self.rhs], outputs=[x])
            update_state(True)
          wp.capture_while(self.refine_active[world:world + 1], while_body=refine)
        wp.capture_if(flags[world:world + 1], on_true=solve)
      lower = size


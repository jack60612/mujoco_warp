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

from mujoco_warp._src.types import OverflowType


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
    value = wp.float32(h[world, i, j])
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


@wp.func
def _residual_value(world: int, i: int, n: int, h: wp.array3d[wp.float64],
                    b: wp.array2d[wp.float64], x: wp.array2d[wp.float64]) -> wp.float64:
  value = b[world, i]
  for j in range(n):
    value -= h[world, i, j] * x[world, j]
  return value


@wp.kernel
def _residual(world: int, size: int, nefc: wp.array[int], h: wp.array3d[wp.float64],
              b: wp.array2d[wp.float64], x: wp.array2d[wp.float64], rhs: wp.array2d[wp.float32]):
  i = wp.tid()
  value = wp.float64(0.0)
  if i < nefc[world]:
    value = _residual_value(world, i, nefc[world], h, b, x)
  rhs[world, i] = wp.float32(value)


@wp.kernel
def _reset_refinement(world: int, count: wp.array[int]):
  count[world] = 0


@wp.kernel(module="unique", enable_backward=False)
def _refinement_state(world: int, advance: bool, nefc: wp.array[int], h: wp.array3d[wp.float64],
                      b: wp.array2d[wp.float64], x: wp.array2d[wp.float64], info: wp.array2d[int],
                      count: wp.array[int], active: wp.array[int]):
  _, tid = wp.tid()
  rr = wp.float64(0.0)
  bb = wp.float64(0.0)
  for i in range(tid, nefc[world], wp.block_dim()):
    r = _residual_value(world, i, nefc[world], h, b, x)
    rr += r * r
    bb += b[world, i] * b[world, i]
  rs = wp.tile_reduce(wp.add, wp.tile(rr, preserve_type=True))
  bs = wp.tile_reduce(wp.add, wp.tile(bb, preserve_type=True))
  if tid == 0:
    if advance:
      count[world] += 1
    active[world] = int(info[world, 0] == 0 and info[world, 1] == 0 and wp.isfinite(rs[0])
                        and rs[0] > wp.float64(1.0e-24) * bs[0] and count[world] < 8)


@wp.kernel(module="unique", enable_backward=False)
def _check(world: int, nefc: wp.array[int], h: wp.array3d[wp.float64], b: wp.array2d[wp.float64],
           x: wp.array2d[wp.float64], info: wp.array2d[int], overflow: wp.array[int]):
  _, tid = wp.tid()
  rr = wp.float64(0.0)
  bb = wp.float64(0.0)
  for i in range(tid, nefc[world], wp.block_dim()):
    r = _residual_value(world, i, nefc[world], h, b, x)
    rr += r * r
    bb += b[world, i] * b[world, i]
  rs = wp.tile_reduce(wp.add, wp.tile(rr, preserve_type=True))
  bs = wp.tile_reduce(wp.add, wp.tile(bb, preserve_type=True))
  if tid == 0:
    if info[world, 0] != 0 or info[world, 1] != 0 or not wp.isfinite(rs[0]) or rs[0] > wp.float64(1.0e-24) * bs[0]:
      wp.atomic_or(overflow, world, wp.static(OverflowType.NEWTON_REFINEMENT))
      wp.printf("Newton cuSOLVER refinement failed world %d: info %d %d residual2 %.17e rhs2 %.17e\n",
                world, info[world, 0], info[world, 1], rs[0], bs[0])


@wp.kernel
def _dof_rhs(world: int, grad: wp.array2d[float], x: wp.array2d[wp.float64]):
  i = wp.tid()
  x[world, i] = wp.float64(grad[world, i])


@wp.kernel
def _dof_check(world: int, info: wp.array2d[int], overflow: wp.array[int]):
  if info[world, 0] != 0 or info[world, 1] != 0:
    wp.atomic_or(overflow, world, wp.static(OverflowType.NEWTON_REFINEMENT))
    wp.printf("Newton cuSOLVER DOF factorization failed in world %d\n", world)


class Backend:
  """cuSOLVER handle created before graph capture begins."""

  def __init__(self):
    self.lib = ct.CDLL("libcusolver.so.12")
    p, i = ct.c_void_p, ct.c_int
    self.lib.cusolverDnCreate.argtypes = [ct.POINTER(p)]
    self.lib.cusolverDnDestroy.argtypes = [p]
    self.lib.cusolverDnSetStream.argtypes = [p, p]
    for typ in ("S", "D"):
      getattr(self.lib, f"cusolverDn{typ}potrf_bufferSize").argtypes = [p, i, i, p, i, ct.POINTER(i)]
      getattr(self.lib, f"cusolverDn{typ}potrf").argtypes = [p, i, i, p, i, p, i, p]
      getattr(self.lib, f"cusolverDn{typ}potrs").argtypes = [p, i, i, i, p, i, p, i, p]
    self.handles = {}
    self.prepare()

  def __del__(self):
    for _, handle in getattr(self, "handles", {}).values():
      self.lib.cusolverDnDestroy(handle)

  @staticmethod
  def _check_status(status):
    if status:
      raise RuntimeError(f"cuSOLVER failed with status {status}")

  def prepare(self):
    stream = wp.get_stream()
    key = stream.cuda_stream
    if key not in self.handles:
      if stream.is_capturing:
        raise RuntimeError(f"cuSOLVER handle not prepared for capture stream {key}; run an eager solve on this stream before capture")
      handle = ct.c_void_p()
      self._check_status(self.lib.cusolverDnCreate(ct.byref(handle)))
      self._check_status(self.lib.cusolverDnSetStream(handle, ct.c_void_p(key)))
      self.handles[key] = (stream, handle)
    return self.handles[key][1]


class Solver:
  """Device buffers and a cuSOLVER handle reused across captured solver calls."""

  def __init__(self, worlds, capacity, backend=None, need_dof=True):
    self.backend = backend if backend is not None else Backend()
    self.lib = self.backend.lib
    self.handle = self.backend.prepare()
    self.worlds = worlds
    self.capacity = capacity
    self.buckets = sorted({min(capacity, n) for n in (1024, 2048, 4096, capacity)})
    self.matrix = wp.empty((worlds * capacity * capacity,), dtype=wp.float32)
    self.rhs = wp.empty((worlds, capacity), dtype=wp.float32)
    self.original = wp.empty((worlds, capacity), dtype=wp.float64)
    self.info = wp.empty((worlds, 4), dtype=int)
    self.flags = [wp.empty((worlds,), dtype=int) for _ in self.buckets]
    self.refine_count = wp.empty((worlds,), dtype=int)
    self.refine_active = wp.empty((worlds,), dtype=int)
    self._stream()
    p, i = ct.c_void_p, ct.c_int
    sizes = []
    for n in self.buckets:
      size = i()
      self._check_status(self.lib.cusolverDnSpotrf_bufferSize(self.handle, 0, n, p(self.matrix.ptr), n, ct.byref(size)))
      sizes.append(size.value)
    self.work = wp.empty(max(sizes), dtype=wp.float32)
    if need_dof:
      size = i()
      self._check_status(self.lib.cusolverDnDpotrf_bufferSize(self.handle, 0, capacity, p(self.matrix.ptr), capacity, ct.byref(size)))
      self.dwork = wp.empty(size.value, dtype=wp.float64)

  _check_status = staticmethod(Backend._check_status)

  def _stream(self):
    self.handle = self.backend.prepare()

  def row_solve(self, nefc, done, h, x, overflow):
    self._stream()
    lower = 0
    for size, flags in zip(self.buckets, self.flags):
      wp.launch(_select, dim=self.worlds, inputs=[nefc, done, self.capacity, lower, size], outputs=[flags])
      for world in range(self.worlds):
        def solve(world=world, size=size):
          wp.launch(_pack, dim=(size, size), inputs=[world, size, nefc, h, x], outputs=[self.matrix, self.rhs, self.original])
          mat = ct.c_void_p(self.matrix.ptr + world * self.capacity * self.capacity * 4)
          rhs = ct.c_void_p(self.rhs.ptr + world * self.capacity * 4)
          info = self.info.ptr + world * 16
          self._check_status(self.lib.cusolverDnSpotrf(self.handle, 0, size, mat, size, ct.c_void_p(self.work.ptr), self.work.size, ct.c_void_p(info)))
          self._check_status(self.lib.cusolverDnSpotrs(self.handle, 0, size, 1, mat, size, rhs, size, ct.c_void_p(info + 4)))
          wp.launch(_add, dim=size, inputs=[world, nefc, self.rhs], outputs=[x])
          wp.launch(_reset_refinement, dim=1, inputs=[world], outputs=[self.refine_count])
          def update_state(advance):
            wp.launch_tiled(_refinement_state, dim=1,
                            inputs=[world, advance, nefc, h, self.original, x, self.info],
                            outputs=[self.refine_count, self.refine_active], block_dim=256)
          update_state(False)
          def refine():
            wp.launch(_residual, dim=size, inputs=[world, size, nefc, h, self.original, x], outputs=[self.rhs])
            self._check_status(self.lib.cusolverDnSpotrs(self.handle, 0, size, 1, mat, size, rhs, size, ct.c_void_p(info + 4)))
            wp.launch(_add, dim=size, inputs=[world, nefc, self.rhs], outputs=[x])
            update_state(True)
          wp.capture_while(self.refine_active[world:world + 1], while_body=refine)
          wp.launch_tiled(_check, dim=1, inputs=[world, nefc, h, self.original, x, self.info], outputs=[overflow], block_dim=256)
        wp.capture_if(flags[world:world + 1], on_true=solve)
      lower = size

  def dof_solve(self, nefc, done, h, grad, x, overflow):
    self._stream()
    # The enclosing conditional selects the DOF branch, but each world still needs a mask.
    flags = self.flags[0]
    wp.launch(_select_dof, dim=self.worlds, inputs=[nefc, done, self.capacity], outputs=[flags])
    for world in range(self.worlds):
      def solve(world=world):
        wp.launch(_dof_rhs, dim=self.capacity, inputs=[world, grad], outputs=[x])
        mat = ct.c_void_p(h.ptr + world * self.capacity * self.capacity * 8)
        rhs = ct.c_void_p(x.ptr + world * self.capacity * 8)
        info = self.info.ptr + world * 16
        self._check_status(self.lib.cusolverDnDpotrf(self.handle, 0, self.capacity, mat, self.capacity, ct.c_void_p(self.dwork.ptr), self.dwork.size, ct.c_void_p(info)))
        self._check_status(self.lib.cusolverDnDpotrs(self.handle, 0, self.capacity, 1, mat, self.capacity, rhs, self.capacity, ct.c_void_p(info + 4)))
        wp.launch(_dof_check, dim=1, inputs=[world, self.info], outputs=[overflow])
      wp.capture_if(flags[world:world + 1], on_true=solve)


@wp.kernel
def _select_dof(nefc: wp.array[int], done: wp.array[bool], capacity: int, flags: wp.array[int]):
  world = wp.tid()
  flags[world] = int(not done[world] and nefc[world] > capacity)

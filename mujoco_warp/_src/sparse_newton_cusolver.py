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


def supports_row_newton(m: types.Model, d: types.Data) -> bool:
  """Whether the discrete metric and Jacobian support exact row-space Newton."""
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
    and d.newton_row_capacity > 0
    and m.nv >= MIN_ROW_NEWTON_NV
  )


def use_row_newton(m: types.Model, d: types.Data) -> bool:
  """Whether this solver workspace runs the row-space solve directly."""
  return d.nworld == 1 and supports_row_newton(m, d)



@wp.kernel
def _classify_buckets(
  nefc: wp.array[int],
  done: wp.array[bool],
  capacity: int,
  thresholds: wp.array[int],
  num_buckets: int,
  flags: wp.array[int],
):
  world, slot = wp.tid()
  n = nefc[world]
  if slot == 0:
    flags[world * num_buckets] = int(not done[world] and n > 0 and n <= capacity)
  else:
    flags[world * num_buckets + slot] = int(n <= thresholds[slot - 1])


@wp.func_native(snippet="""
#if defined(__CUDA_ARCH__)
  __shared__ double L[32 * 32];
  __shared__ double b[32];
  __shared__ int fail;
  int lane = threadIdx.x;
  int n = wp::index(nefc, world);
  if (lane == 0) fail = 0;
  if (n <= 0 || n > 32) return;
  if (lane < n) {
    b[lane] = wp::index(x, world, lane);
  }
  for (int col = 0; col < n; ++col) {
    if (lane < n) {
      L[col * 32 + lane] = wp::index(h, world, col, lane);
    }
  }
  __syncwarp();
  for (int k = 0; k < n; ++k) {
    if (lane == 0) {
      double diag = L[k * 32 + k];
      if (!isfinite(diag) || diag <= 0.0) {
        fail = 1;
        L[k * 32 + k] = 1.0;
      } else {
        L[k * 32 + k] = sqrt(diag);
      }
    }
    __syncwarp();
    if (fail) break;
    double inv_d = 1.0 / L[k * 32 + k];
    if (lane > k && lane < n) {
      L[k * 32 + lane] *= inv_d;
    }
    __syncwarp();
    if (lane > k && lane < n) {
      double lik = L[k * 32 + lane];
      for (int j = k + 1; j <= lane; ++j) {
        L[j * 32 + lane] -= lik * L[k * 32 + j];
      }
    }
    __syncwarp();
  }
  if (fail) {
    if (lane == 0) {
      atomicOr(&wp::index(overflow, world), overflow_flag);
      printf("Newton warp FP64 Cholesky failed in world %d\\n", world);
    }
    return;
  }
  for (int k = 0; k < n; ++k) {
    if (lane == 0) {
      b[k] /= L[k * 32 + k];
    }
    __syncwarp();
    double yk = b[k];
    if (lane > k && lane < n) {
      b[lane] -= L[k * 32 + lane] * yk;
    }
    __syncwarp();
  }
  for (int k = n - 1; k >= 0; --k) {
    double sum = 0.0;
    if (lane > k && lane < n) {
      sum = L[k * 32 + lane] * b[lane];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) {
      b[k] = (b[k] - sum) / L[k * 32 + k];
    }
    __syncwarp();
  }
  if (lane < n) {
    wp::index(x, world, lane) = b[lane];
  }
#endif
""")
def _solve_small_f64_native(
  world: int,
  nefc: wp.array[int],
  h: wp.array3d[wp.float64],
  x: wp.array2d[wp.float64],
  overflow: wp.array[int],
  overflow_flag: int,
):
  ...


@wp.kernel(module="unique", enable_backward=False)
def _solve_small_f64(
  world: int,
  nefc: wp.array[int],
  h: wp.array3d[wp.float64],
  x: wp.array2d[wp.float64],
  overflow: wp.array[int],
):
  _lane = wp.tid()
  _solve_small_f64_native(world, nefc, h, x, overflow, wp.static(int(OverflowType.NEWTON_REFINEMENT)))


@wp.kernel
def _pack(
  world: int,
  size: int,
  nefc: wp.array[int],
  h: wp.array3d[wp.float64],
  x: wp.array2d[wp.float64],
  packed: wp.array[wp.float32],
  rhs: wp.array2d[wp.float32],
  original: wp.array2d[wp.float64],
  count: wp.array[int],
):
  col, row = wp.tid()
  n = nefc[world]
  base = world * h.shape[1] * h.shape[1]
  value = wp.float32(0.0)
  if row >= col:
    if row < n:
      value = wp.float32(h[world, col, row])
    elif col == row:
      value = wp.float32(1.0)
  packed[base + col * size + row] = value
  if col == 0:
    v = wp.float64(0.0)
    if row < n:
      v = x[world, row]
      original[world, row] = v
    rhs[world, row] = wp.float32(v)
    if row == 0:
      count[world] = 0


@wp.kernel
def _set_x(world: int, nefc: wp.array[int], rhs: wp.array2d[wp.float32], x: wp.array2d[wp.float64]):
  i = wp.tid()
  if i < nefc[world]:
    x[world, i] = wp.float64(rhs[world, i])


@wp.kernel
def _add(world: int, nefc: wp.array[int], rhs: wp.array2d[wp.float32], x: wp.array2d[wp.float64]):
  i = wp.tid()
  if i < nefc[world]:
    x[world, i] += wp.float64(rhs[world, i])


_RESIDUAL_SPLIT_K = 32


@wp.kernel
def _residual_split(
  world: int,
  nefc: wp.array[int],
  h: wp.array3d[wp.float64],
  x: wp.array2d[wp.float64],
  partials: wp.array2d[wp.float64],
):
  chunk, row = wp.tid()
  n = nefc[world]
  acc = wp.float64(0.0)
  if row < n:
    start = (chunk * n) // _RESIDUAL_SPLIT_K
    end = ((chunk + 1) * n) // _RESIDUAL_SPLIT_K
    for col in range(start, end):
      acc += h[world, col, row] * x[world, col]
  partials[chunk, row] = acc


@wp.kernel(module="unique", enable_backward=False)
def _residual_finish_and_state(
  world: int,
  advance: bool,
  size: int,
  nefc: wp.array[int],
  b: wp.array2d[wp.float64],
  partials: wp.array2d[wp.float64],
  info: wp.array2d[int],
  count: wp.array[int],
  rhs: wp.array2d[wp.float32],
  active: wp.array[int],
  overflow: wp.array[int],
):
  _, tid = wp.tid()
  n = nefc[world]
  rr = wp.float64(0.0)
  bb = wp.float64(0.0)
  for row in range(tid, size, wp.block_dim()):
    if row < n:
      acc = wp.float64(0.0)
      for chunk in range(_RESIDUAL_SPLIT_K):
        acc += partials[chunk, row]
      bval = b[world, row]
      r = bval - acc
      rhs[world, row] = wp.float32(r)
      rr += r * r
      bb += bval * bval
    else:
      rhs[world, row] = wp.float32(0.0)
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
      wp.printf(
        "Newton cuSOLVER refinement failed world %d: info %d %d residual2 %.17e rhs2 %.17e\n",
        world,
        info[world, 0],
        info[world, 1],
        rs[0],
        bs[0],
      )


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
    # Keep large row solves close to their actual size without constraining capacity.
    bucket_sizes = (32, 64, 128, 256, 320, 384, 448, 512, 640, 768, 832, 896, 960, 1024, 1152, 1280, 1536, 2048)
    self.buckets = sorted({
      min(capacity, n)
      for n in (*bucket_sizes, *range(2304, capacity, 256), capacity)
      if min(capacity, n) > 0
    })
    max_cusolver = max((n for n in self.buckets if n > 32), default=0)
    self.matrix = wp.empty((worlds * capacity * capacity if max_cusolver else 1,), dtype=wp.float32)
    self.rhs = wp.empty((worlds, capacity), dtype=wp.float32)
    self.original = wp.empty((worlds, capacity), dtype=wp.float64)
    self.residual_partials = wp.empty((_RESIDUAL_SPLIT_K, capacity), dtype=wp.float64)
    self.info = wp.empty((worlds, 4), dtype=int)
    self.flags = wp.empty((worlds * len(self.buckets),), dtype=int)
    self.thresholds = wp.array(self.buckets[:-1], dtype=int) if len(self.buckets) > 1 else wp.empty(1, dtype=int)
    self.refine_count = wp.empty((worlds,), dtype=int)
    self.refine_active = wp.empty((worlds,), dtype=int)
    p, i = ct.c_void_p, ct.c_int
    sizes = []
    for n in self.buckets:
      if n <= 32:
        continue
      size = i()
      self._check_status(self.lib.cusolverDnSpotrf_bufferSize(self.handle, 0, n, p(self.matrix.ptr), n, ct.byref(size)))
      sizes.append(size.value)
    self.work = wp.empty(max(sizes, default=1), dtype=wp.float32)

  _check_status = staticmethod(Backend._check_status)

  def _call(self, function, *args):
    current = wp.get_stream()
    self.backend.stream.wait_stream(current)
    self._check_status(function(*args))
    current.wait_stream(self.backend.stream)

  def _solve_bucket(self, world, size, nefc, h, x, overflow):
    if size <= 32:
      wp.launch(_solve_small_f64, dim=32, inputs=[world, nefc, h], outputs=[x, overflow], block_dim=32)
      return
    wp.launch(
      _pack,
      dim=(size, size),
      inputs=[world, size, nefc, h, x],
      outputs=[self.matrix, self.rhs, self.original, self.refine_count],
    )
    mat = ct.c_void_p(self.matrix.ptr + world * self.capacity * self.capacity * 4)
    rhs = ct.c_void_p(self.rhs.ptr + world * self.capacity * 4)
    info = self.info.ptr + world * 16
    self._call(
      self.lib.cusolverDnSpotrf,
      self.handle,
      0,
      size,
      mat,
      size,
      ct.c_void_p(self.work.ptr),
      self.work.size,
      ct.c_void_p(info),
    )
    self._call(self.lib.cusolverDnSpotrs, self.handle, 0, size, 1, mat, size, rhs, size, ct.c_void_p(info + 4))
    wp.launch(_set_x, dim=size, inputs=[world, nefc, self.rhs], outputs=[x])

    def update_state(advance):
      wp.launch(
        _residual_split,
        dim=(_RESIDUAL_SPLIT_K, size),
        inputs=[world, nefc, h, x],
        outputs=[self.residual_partials],
        block_dim=128,
      )
      wp.launch_tiled(
        _residual_finish_and_state,
        dim=1,
        inputs=[world, advance, size, nefc, self.original, self.residual_partials, self.info],
        outputs=[self.refine_count, self.rhs, self.refine_active, overflow],
        block_dim=256,
      )

    update_state(False)

    def refine():
      self._call(self.lib.cusolverDnSpotrs, self.handle, 0, size, 1, mat, size, rhs, size, ct.c_void_p(info + 4))
      wp.launch(_add, dim=size, inputs=[world, nefc, self.rhs], outputs=[x])
      update_state(True)

    wp.capture_while(self.refine_active[world : world + 1], while_body=refine)

  def row_solve(self, nefc, done, h, x, overflow):
    num_buckets = len(self.buckets)
    wp.launch(
      _classify_buckets,
      dim=(self.worlds, num_buckets),
      inputs=[nefc, done, self.capacity, self.thresholds, num_buckets],
      outputs=[self.flags],
    )
    for world in range(self.worlds):
      base = world * num_buckets

      def emit_tree(lo, hi, world=world, base=base):
        if hi - lo == 1:
          self._solve_bucket(world, self.buckets[lo], nefc, h, x, overflow)
          return
        mid = 1 if (lo == 0 and self.buckets[0] <= 32) else (lo + hi) // 2
        wp.capture_if(
          self.flags[base + mid : base + mid + 1],
          on_true=lambda lo=lo, mid=mid: emit_tree(lo, mid),
          on_false=lambda mid=mid, hi=hi: emit_tree(mid, hi),
        )

      wp.capture_if(
        self.flags[base : base + 1],
        on_true=lambda lo=0, hi=num_buckets: emit_tree(lo, hi),
      )


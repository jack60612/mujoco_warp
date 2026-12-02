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
"""FP32 Schur Cholesky with two FP64 residual corrections."""
import warp as wp

from mujoco_warp._src import newton_cholesky32
from mujoco_warp._src.types import OverflowType


@wp.kernel
def _copy_matrix(nefc: wp.array[int], done: wp.array[bool], h: wp.array3d[wp.float64], out: wp.array3d[wp.float32]):
  world, i, j = wp.tid()
  n = nefc[world]
  if not done[world] and n <= h.shape[1] and i < n and j < n:
    out[world, i, j] = wp.float32(h[world, i, j])


@wp.kernel
def _copy_rhs(nefc: wp.array[int], done: wp.array[bool], x: wp.array2d[wp.float64],
              b: wp.array2d[wp.float64], work: wp.array2d[wp.float32]):
  world, i = wp.tid()
  n = nefc[world]
  if not done[world] and n <= x.shape[1] and i < n:
    b[world, i] = x[world, i]
    work[world, i] = wp.float32(x[world, i])
    x[world, i] = wp.float64(0.0)


@wp.kernel
def _accumulate(nefc: wp.array[int], done: wp.array[bool], correction: wp.array2d[wp.float32], x: wp.array2d[wp.float64]):
  world, i = wp.tid()
  n = nefc[world]
  if not done[world] and n <= x.shape[1] and i < n:
    x[world, i] += wp.float64(correction[world, i])


@wp.func
def _row_residual(world: int, i: int, n: int, h: wp.array3d[wp.float64],
                  b: wp.array2d[wp.float64], x: wp.array2d[wp.float64]) -> wp.float64:
  value = b[world, i]
  for j in range(n):
    value -= h[world, wp.min(i, j), wp.max(i, j)] * x[world, j]
  return value


@wp.kernel
def _residual(nefc: wp.array[int], done: wp.array[bool], h: wp.array3d[wp.float64],
              b: wp.array2d[wp.float64], x: wp.array2d[wp.float64], out: wp.array2d[wp.float32]):
  world, i = wp.tid()
  n = nefc[world]
  if not done[world] and n <= h.shape[1] and i < n:
    out[world, i] = wp.float32(_row_residual(world, i, n, h, b, x))


@wp.kernel(module='unique', enable_backward=False)
def _check(nefc: wp.array[int], done: wp.array[bool], h: wp.array3d[wp.float64],
           b: wp.array2d[wp.float64], x: wp.array2d[wp.float64], overflow: wp.array[int]):
  world, tid = wp.tid()
  n = nefc[world]
  if done[world] or n > h.shape[1]:
    return
  rr = wp.float64(0.0)
  bb = wp.float64(0.0)
  for i in range(tid, n, wp.block_dim()):
    r = _row_residual(world, i, n, h, b, x)
    rr += r * r
    bb += b[world, i] * b[world, i]
  rsum = wp.tile_reduce(wp.add, wp.tile(rr, preserve_type=True))
  bsum = wp.tile_reduce(wp.add, wp.tile(bb, preserve_type=True))
  if tid == 0:
    if not wp.isfinite(rsum[0]) or rsum[0] > wp.float64(1.0e-24) * bsum[0]:
      wp.atomic_or(overflow, world, wp.static(OverflowType.NEWTON_REFINEMENT))
      wp.printf('Newton Schur refinement failed in world %d: squared residual %.6e, squared RHS %.6e\n', world, rsum[0], bsum[0])


def solve(nefc, done, h, x, h32, work32, b, pos, active, overflow):
  """Solve an active row-space system; latch overflow on failed refinement."""
  worlds, capacity, _ = h.shape
  wp.launch(_copy_matrix, dim=(worlds, capacity, capacity), inputs=[nefc, done, h], outputs=[h32])
  wp.launch(_copy_rhs, dim=(worlds, capacity), inputs=[nefc, done], outputs=[x, b, work32])
  newton_cholesky32.factor_solve(nefc, done, h32, work32, pos, active, dof=False)
  wp.launch(_accumulate, dim=(worlds, capacity), inputs=[nefc, done, work32], outputs=[x])
  for _ in range(2):
    wp.launch(_residual, dim=(worlds, capacity), inputs=[nefc, done, h, b, x], outputs=[work32])
    newton_cholesky32.factor_solve(nefc, done, h32, work32, pos, active, dof=False, factorize=False)
    wp.launch(_accumulate, dim=(worlds, capacity), inputs=[nefc, done, work32], outputs=[x])
  wp.launch_tiled(_check, dim=worlds, inputs=[nefc, done, h, b, x], outputs=[overflow], block_dim=256)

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
"""In-place tiled single-precision Newton factorization and solve."""
from functools import lru_cache
import warp as wp


@wp.func
def _size(nefc: int, capacity: int, done: bool, dof: bool) -> int:
  if done:
    return 0
  if dof:
    if nefc > capacity:
      return capacity
  elif nefc <= capacity:
    return nefc
  return 0


@wp.kernel
def _pad(nefc: wp.array[int], done: wp.array[bool], dof: bool,
         h: wp.array3d[wp.float32], rhs: wp.array2d[wp.float32]):
  world, i, j = wp.tid()
  n = _size(nefc[world], h.shape[1], done[world], dof)
  if n == 0 or n % 64 == 0:
    return
  start = (n // 64) * 64
  row, col = i, start + j
  if row < start + 64 and col < h.shape[1] and (row >= n or col >= n):
    h[world, row, col] = wp.float32(1.0) if row == col else wp.float32(0.0)
  if j == 0 and row >= n and row < start + 64:
    rhs[world, row] = wp.float32(0.0)


@wp.kernel
def _loop_state(reset: bool, backward: bool, capacity: int, nefc: wp.array[int], done: wp.array[bool],
                dof: bool, pos: wp.array[int], active: wp.array[int]):
  maximum = int(0)
  for w in range(nefc.shape[0]):
    maximum = wp.max(maximum, _size(nefc[w], capacity, done[w], dof))
  k = int(0)
  if reset:
    if backward:
      k = ((maximum - 1) // 64) * 64
  elif backward:
    k = pos[0] - 64
  else:
    k = pos[0] + 64
  pos[0] = k
  active[0] = int(maximum > 0 and k >= 0 and k < maximum)


@lru_cache(maxsize=None)
def _diagonal(block: int, tail: bool):
  @wp.kernel(module='unique', enable_backward=False)
  def kernel(pos: wp.array[int], nefc: wp.array[int], done: wp.array[bool], dof: bool, h: wp.array3d[wp.float32]):
    world = wp.tid()
    k = pos[0]
    is_tail = k + 64 > h.shape[1]
    if k < 0 or k >= _size(nefc[world], h.shape[1], done[world], dof) or is_tail != wp.static(tail):
      return
    a = wp.tile_load(h[world], shape=(block, block), offset=(k, k), storage='shared')
    wp.tile_cholesky_inplace(a, fill_mode='upper')
    wp.tile_store(h[world], a, offset=(k, k))
  return kernel


@wp.kernel(module='unique', enable_backward=False, module_options={'enable_mathdx_gemm': False})
def _panel(pos: wp.array[int], nefc: wp.array[int], done: wp.array[bool], dof: bool, h: wp.array3d[wp.float32]):
  world, slot = wp.tid()
  k = pos[0]
  n = _size(nefc[world], h.shape[1], done[world], dof)
  count = wp.max(0, (n - k - 1) // 64)
  for col in range(slot, count, 128):
    j = k + 64 * (col + 1)
    diag = wp.tile_load(h[world], shape=(64, 64), offset=(k, k), storage='shared')
    panel = wp.tile_load(h[world], shape=(64, 64), offset=(k, j), storage='shared')
    wp.tile_lower_solve_inplace(wp.tile_transpose(diag), panel)
    wp.tile_store(h[world], panel, offset=(k, j))


@wp.kernel(module='unique', enable_backward=False, module_options={'enable_mathdx_gemm': False})
def _trailing(pos: wp.array[int], nefc: wp.array[int], done: wp.array[bool], dof: bool, h: wp.array3d[wp.float32]):
  world, slot = wp.tid()
  k = pos[0]
  n = _size(nefc[world], h.shape[1], done[world], dof)
  count = wp.max(0, (n - k - 1) // 64)
  for index in range(slot, count * count, 256):
    row, col = index // count, index % count
    if row <= col:
      i, j = k + 64 * (row + 1), k + 64 * (col + 1)
      left = wp.tile_load(h[world], shape=(64, 64), offset=(k, i), storage='shared')
      right = wp.tile_load(h[world], shape=(64, 64), offset=(k, j), storage='shared')
      out = wp.tile_load(h[world], shape=(64, 64), offset=(i, j), storage='shared')
      wp.tile_matmul(wp.tile_transpose(left), right, out, alpha=-1.0)
      wp.tile_store(h[world], out, offset=(i, j))


@lru_cache(maxsize=None)
def _diagonal_solve(block: int, tail: bool, backward: bool):
  @wp.kernel(module='unique', enable_backward=False)
  def kernel(pos: wp.array[int], nefc: wp.array[int], done: wp.array[bool], dof: bool,
             h: wp.array3d[wp.float32], rhs: wp.array2d[wp.float32]):
    world = wp.tid()
    k = pos[0]
    is_tail = k + 64 > h.shape[1]
    if k < 0 or k >= _size(nefc[world], h.shape[1], done[world], dof) or is_tail != wp.static(tail):
      return
    diag = wp.tile_load(h[world], shape=(block, block), offset=(k, k), storage='shared')
    vec = wp.tile_reshape(wp.tile_load(rhs[world], shape=(block,), offset=(k,), storage='shared'), (block, 1))
    if wp.static(backward):
      wp.tile_upper_solve_inplace(diag, vec)
    else:
      wp.tile_lower_solve_inplace(wp.tile_transpose(diag), vec)
    wp.tile_store(rhs[world], wp.tile_reshape(vec, (block,)), offset=(k,))
  return kernel


@lru_cache(maxsize=None)
def _rhs_update(block: int, tail: bool, backward: bool):
  @wp.kernel(module='unique', enable_backward=False, module_options={'enable_mathdx_gemm': False})
  def kernel(pos: wp.array[int], nefc: wp.array[int], done: wp.array[bool], dof: bool,
             h: wp.array3d[wp.float32], rhs: wp.array2d[wp.float32]):
    world, slot = wp.tid()
    k = pos[0]
    n = _size(nefc[world], h.shape[1], done[world], dof)
    is_tail = k + 64 > h.shape[1]
    if k < 0 or k >= n or is_tail != wp.static(tail):
      return
    count = k // 64 if wp.static(backward) else wp.max(0, (n - k - 1) // 64)
    for col in range(slot, count, 128):
      j = col * 64 if wp.static(backward) else k + (col + 1) * 64
      x = wp.tile_reshape(wp.tile_load(rhs[world], shape=(block,), offset=(k,), storage='shared'), (block, 1))
      y = wp.tile_reshape(wp.tile_load(rhs[world], shape=(64,), offset=(j,), storage='shared'), (64, 1))
      if wp.static(backward):
        a = wp.tile_load(h[world], shape=(64, block), offset=(j, k), storage='shared')
        wp.tile_matmul(a, x, y, alpha=-1.0)
      else:
        a = wp.tile_load(h[world], shape=(block, 64), offset=(k, j), storage='shared')
        wp.tile_matmul(wp.tile_transpose(a), x, y, alpha=-1.0)
      wp.tile_store(rhs[world], wp.tile_reshape(y, (64,)), offset=(j,))
  return kernel


def factor_solve(nefc, done, h, rhs, pos, active, *, dof, factorize=True):
  """Factor H when requested and solve in place with a device-selected size."""
  worlds, n, _ = h.shape
  common = [pos, nefc, done, dof, h]
  tail = n % 64
  wp.launch(_pad, dim=(worlds, n, 64), inputs=[nefc, done, dof, h, rhs])

  def begin(backward):
    wp.launch(_loop_state, dim=1, inputs=[True, backward, n, nefc, done, dof, pos, active])

  def advance(backward):
    wp.launch(_loop_state, dim=1, inputs=[False, backward, n, nefc, done, dof, pos, active])

  def factor():
    wp.launch_tiled(_diagonal(64, False), dim=worlds, inputs=common, block_dim=256)
    if tail:
      wp.launch_tiled(_diagonal(tail, True), dim=worlds, inputs=common, block_dim=256)
    wp.launch_tiled(_panel, dim=(worlds, 128), inputs=common, block_dim=256)
    wp.launch_tiled(_trailing, dim=(worlds, 256), inputs=common, block_dim=256)
    advance(False)

  def triangular(backward):
    wp.launch_tiled(_diagonal_solve(64, False, backward), dim=worlds, inputs=[*common, rhs], block_dim=256)
    if tail:
      wp.launch_tiled(_diagonal_solve(tail, True, backward), dim=worlds, inputs=[*common, rhs], block_dim=256)
    wp.launch_tiled(_rhs_update(64, False, backward), dim=(worlds, 128), inputs=[*common, rhs], block_dim=256)
    if tail and backward:
      wp.launch_tiled(_rhs_update(tail, True, backward), dim=(worlds, 128), inputs=[*common, rhs], block_dim=256)
    advance(backward)

  def run(body, backward):
    begin(backward)
    if wp.get_device().is_cuda:
      wp.capture_while(active, while_body=body)
    else:
      for _ in range((n + 63) // 64):
        body()

  if factorize:
    run(factor, False)
  run(lambda: triangular(False), False)
  run(lambda: triangular(True), True)

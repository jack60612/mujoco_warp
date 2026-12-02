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
"""Deterministic double-precision DOF-space Newton fallback.

The Schur workspace is reused in-place for H and its upper Cholesky factor.
Only worlds whose constraint count exceeds the workspace dimension are touched.
"""

from functools import lru_cache

import warp as wp

from mujoco_warp._src.types import OverflowType

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _init_metric(
  nefc: wp.array[int], done: wp.array[bool],
  m_adr: wp.array[int], m_nnz: wp.array[int], m_col: wp.array[int], mass: wp.array2d[wp.float64],
  h: wp.array3d[wp.float64],
):
  world, i, j = wp.tid()
  if done[world] or nefc[world] <= h.shape[1]:
    return
  row = wp.max(i, j)
  col = wp.min(i, j)
  value = wp.float64(0.0)
  for p in range(m_adr[row], m_adr[row] + m_nnz[row]):
    if m_col[p] == col:
      value = mass[world, p]
  h[world, i, j] = value


@wp.kernel
def _batch_state(
  n: int, reset: bool, nefc: wp.array[int], done: wp.array[bool],
  batch: wp.array[int], active: wp.array[int],
):
  if wp.tid() != 0:
    return
  first = 0
  if not reset:
    first = batch[0] + 128
  batch[0] = first
  remaining = int(0)
  for world in range(nefc.shape[0]):
    if not done[world] and nefc[world] > n and nefc[world] > first:
      remaining = 1
  active[0] = remaining


@wp.kernel
def _curvature_jacobian(
  first: wp.array[int], nefc: wp.array[int], done: wp.array[bool],
  j_adr: wp.array2d[int], j_nnz: wp.array2d[int], j_col: wp.array3d[int], jac: wp.array3d[float],
  indices: wp.array3d[int], weights: wp.array3d[float], cj: wp.array3d[wp.float64],
):
  world, local_row, dof = wp.tid()
  if done[world] or nefc[world] <= cj.shape[2]:
    return
  row = first[0] + local_row
  value = wp.float64(0.0)
  if row < nefc[world]:
    for slot in range(6):
      r = indices[world, row, slot]
      if r >= 0:
        w = wp.float64(weights[world, row, slot])
        adr = j_adr[world, r]
        for p in range(adr, adr + j_nnz[world, r]):
          if j_col[world, 0, p] == dof:
            value += w * wp.float64(jac[world, 0, p])
  cj[world, local_row, dof] = value


@wp.kernel(module="unique", enable_backward=False, module_options={"enable_mathdx_gemm": False})
def _accumulate(nefc: wp.array[int], done: wp.array[bool], cj: wp.array3d[wp.float64], h: wp.array3d[wp.float64]):
  world, row, col = wp.tid()
  if done[world] or nefc[world] <= h.shape[1] or row > col:
    return
  i = 32 * row
  j = 32 * col
  out = wp.tile_load(h[world], shape=(32, 32), offset=(i, j), storage="shared")
  for r in range(0, 128, 32):
    left = wp.tile_load(cj[world], shape=(32, 32), offset=(r, i), storage="shared")
    right = wp.tile_load(cj[world], shape=(32, 32), offset=(r, j), storage="shared")
    wp.tile_matmul(wp.tile_transpose(left), right, out)
  wp.tile_store(h[world], out, offset=(i, j))


@lru_cache(maxsize=None)
def _diagonal(block: int):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(k: int, nefc: wp.array[int], done: wp.array[bool], h: wp.array3d[wp.float64]):
    world = wp.tid()
    if done[world] or nefc[world] <= h.shape[1]:
      return
    a = wp.tile_load(h[world], shape=(block, block), offset=(k, k), storage="shared")
    wp.tile_cholesky_inplace(a, fill_mode="upper")
    wp.tile_store(h[world], a, offset=(k, k))
  return kernel


@wp.kernel(module="unique", enable_backward=False, module_options={"enable_mathdx_gemm": False})
def _panel(k: int, nefc: wp.array[int], done: wp.array[bool], h: wp.array3d[wp.float64]):
  world, col = wp.tid()
  if done[world] or nefc[world] <= h.shape[1]:
    return
  j = k + 32 * (col + 1)
  diag = wp.tile_load(h[world], shape=(32, 32), offset=(k, k), storage="shared")
  panel = wp.tile_load(h[world], shape=(32, 32), offset=(k, j), storage="shared")
  wp.tile_lower_solve_inplace(wp.tile_transpose(diag), panel)
  wp.tile_store(h[world], panel, offset=(k, j))


@wp.kernel(module="unique", enable_backward=False, module_options={"enable_mathdx_gemm": False})
def _trailing(k: int, nefc: wp.array[int], done: wp.array[bool], h: wp.array3d[wp.float64]):
  world, row, col = wp.tid()
  if done[world] or nefc[world] <= h.shape[1] or row > col:
    return
  i = k + 32 * (row + 1)
  j = k + 32 * (col + 1)
  left = wp.tile_load(h[world], shape=(32, 32), offset=(k, i), storage="shared")
  right = wp.tile_load(h[world], shape=(32, 32), offset=(k, j), storage="shared")
  out = wp.tile_load(h[world], shape=(32, 32), offset=(i, j), storage="shared")
  wp.tile_matmul(wp.tile_transpose(left), right, out, alpha=-1.0)
  wp.tile_store(h[world], out, offset=(i, j))


@wp.kernel
def _solve(
  nefc: wp.array[int], done: wp.array[bool], h: wp.array3d[wp.float64],
  grad: wp.array2d[float], x: wp.array2d[wp.float64], overflow: wp.array[int],
):
  world = wp.tid()
  n = h.shape[1]
  if done[world] or nefc[world] <= n:
    return
  for i in range(n):
    if not wp.isfinite(h[world, i, i]) or h[world, i, i] <= wp.float64(0.0):
      wp.atomic_or(overflow, world, wp.static(OverflowType.NEWTON_REFINEMENT))
      wp.printf("Newton CPU DOF Cholesky failed in world %d at diagonal %d\n", world, i)
      return
    v = wp.float64(grad[world, i])
    for j in range(i):
      v -= h[world, j, i] * x[world, j]
    x[world, i] = v / h[world, i, i]
  for ii in range(n):
    i = n - ii - 1
    v = x[world, i]
    for j in range(i + 1, n):
      v -= h[world, i, j] * x[world, j]
    x[world, i] = v / h[world, i, i]


@wp.kernel
def _direction(
  nefc: wp.array[int], done: wp.array[bool], x: wp.array2d[wp.float64], grad: wp.array2d[float],
  search: wp.array2d[float], search_dot: wp.array[float], decrement: wp.array[float],
):
  world, tid = wp.tid()
  n = x.shape[1]
  if done[world] or nefc[world] <= n:
    return
  norm = float(0.0)
  dec = float(0.0)
  for i in range(tid, n, wp.block_dim()):
    v = float(x[world, i])
    search[world, i] = -v
    norm += v * v
    dec += v * grad[world, i]
  totals = wp.tile_reduce(wp.add, wp.tile(wp.vec2(norm, dec), preserve_type=True))
  if tid == 0:
    search_dot[world] = totals[0][0]
    decrement[world] = totals[0][1]


def update(m, d, ctx):
  """Solve the active DOF-space systems; all operations are graph-capturable."""
  n = ctx.sparse_schur.shape[1]
  if n != m.nv:
    return  # nefc cannot exceed njmax when the workspace is smaller than nv
  args = [d.nefc, ctx.done, ctx.sparse_schur]
  wp.launch(
    _init_metric, dim=(d.nworld, n, n),
    inputs=[d.nefc, ctx.done, m.efm_qH_rowadr, m.efm_qH_rownnz, m.efm_qH_colind, d.efm_qH64],
    outputs=[ctx.sparse_schur],
  )
  tiles = (n + 31) // 32
  wp.launch(_batch_state, dim=1, inputs=[n, True, d.nefc, ctx.done, ctx.dof_batch, ctx.dof_batch_active])

  def accumulate_batch():
    wp.launch(
      _curvature_jacobian, dim=(d.nworld, 128, n),
      inputs=[ctx.dof_batch, d.nefc, ctx.done, d.efc.J_rowadr, d.efc.J_rownnz, d.efc.J_colind, d.efc.J,
              ctx.sparse_indices, ctx.sparse_weights], outputs=[ctx.dof_cj],
    )
    wp.launch_tiled(
      _accumulate, dim=(d.nworld, tiles, tiles),
      inputs=[d.nefc, ctx.done, ctx.dof_cj, ctx.sparse_schur], block_dim=128,
    )
    wp.launch(_batch_state, dim=1, inputs=[n, False, d.nefc, ctx.done, ctx.dof_batch, ctx.dof_batch_active])

  if wp.get_device().is_cuda:
    wp.capture_while(ctx.dof_batch_active, while_body=accumulate_batch)
  else:
    for _ in range(0, d.njmax, 128):
      accumulate_batch()
  if ctx.sparse_schur.device.is_cuda:
    ctx.cusolver.dof_solve(d.nefc, ctx.done, ctx.sparse_schur, ctx.grad, ctx.sparse_coeff, d.overflow)
  else:
    for k in range(0, n, 32):
      block = min(32, n - k)
      wp.launch_tiled(_diagonal(block), dim=d.nworld, inputs=[k, *args], block_dim=128)
      panels = (n - k - 1) // 32
      if panels:
        wp.launch_tiled(_panel, dim=(d.nworld, panels), inputs=[k, *args], block_dim=128)
        wp.launch_tiled(_trailing, dim=(d.nworld, panels, panels), inputs=[k, *args], block_dim=128)
    wp.launch(_solve, dim=d.nworld, inputs=[d.nefc, ctx.done, ctx.sparse_schur, ctx.grad, ctx.sparse_coeff, d.overflow])
  wp.launch_tiled(
    _direction, dim=d.nworld,
    inputs=[d.nefc, ctx.done, ctx.sparse_coeff, ctx.grad],
    outputs=[ctx.search, ctx.search_dot, ctx.newton_decrement], block_dim=m.block_dim.update_gradient_grad,
  )

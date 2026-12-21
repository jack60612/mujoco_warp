# Copyright 2026 The Newton Developers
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

"""Contact-space diagonals of the rigid discrete effective metric."""

import warp as wp

from mujoco_warp._src import types
from mujoco_warp._src.warp_util import cache_kernel


# Bound the per-contact elimination scratch while leaving one complete world as
# the minimum, just as the inverse-mass workspace does.
_CONTACT_METRIC_BUDGET_BYTES = 256 * 1024 * 1024


@wp.func
def _find_column(columns: wp.array3d[int], world: int, row: int, count: int, dof: int) -> int:
  lo = int(0)
  hi = count
  while lo < hi:
    mid = (lo + hi) // 2
    if columns[world, row, mid] < dof:
      lo = mid + 1
    else:
      hi = mid
  return lo


@cache_kernel
def _normal_metric(sparse: bool, inverse: bool, sleep: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    nv: int, nefc: wp.array[int], etype: wp.array2d[int], eid: wp.array2d[int],
    Jnnz: wp.array2d[int], Jadr: wp.array2d[int], Jcol: wp.array3d[int], J: wp.array3d[float],
    address: wp.array2d[int], treeid: wp.array[int], awake: wp.array2d[int],
    fnnz: wp.array[int], fadr: wp.array[int], fcol: wp.array[int],
    factor: wp.array2d[wp.float64], diag: wp.array2d[wp.float64],
    columns: wp.array3d[int], values: wp.array3d[wp.float64],
    transformed: wp.array3d[wp.float64], metric: wp.array2d[wp.float64], overflow: wp.array[int],
  ):
    world, row = wp.tid()
    if row >= nefc[world]:
      return
    kind = etype[world, row]
    if kind < types.ConstraintType.CONTACT_FRICTIONLESS or kind > types.ConstraintType.CONTACT_ELLIPTIC:
      return
    cid = eid[world, row]
    if row != address[cid, 0]:
      return
    metric[world, row] = wp.float64(0.0)
    nedges = 2 if kind == types.ConstraintType.CONTACT_PYRAMIDAL else 1
    count = int(0)
    # Build the elimination closure of the normal Jacobian. Pyramid edges
    # average to the normal; each edge can have its own sparse row.
    for edge in range(nedges):
      r = address[cid, edge]
      nnz = Jnnz[world, r] if wp.static(sparse) else nv
      adr = Jadr[world, r] if wp.static(sparse) else int(0)
      for j in range(nnz):
        dof = Jcol[world, 0, adr + j] if wp.static(sparse) else j
        value = J[world, 0, adr + j] if wp.static(sparse) else J[world, r, j]
        if value == 0.0:
          continue
        if wp.static(sleep):
          if awake[world, treeid[dof]] == 0:
            continue
        while dof >= 0:
          pos = _find_column(columns, world, row, count, dof)
          if pos < count and columns[world, row, pos] == dof:
            break
          if count >= columns.shape[2]:
            wp.atomic_or(overflow, world, wp.static(int(types.OverflowType.NJMAX_NNZ)))
            return
          for k in range(count, pos, -1):
            columns[world, row, k] = columns[world, row, k - 1]
          columns[world, row, pos] = dof
          count += 1
          n = fnnz[dof]
          dof = fcol[fadr[dof] + n - 2] if n > 1 else -1
    for i in range(count):
      values[world, row, i] = wp.float64(0.0)
      if wp.static(inverse):
        transformed[world, row, i] = wp.float64(0.0)
    for edge in range(nedges):
      r = address[cid, edge]
      nnz = Jnnz[world, r] if wp.static(sparse) else nv
      adr = Jadr[world, r] if wp.static(sparse) else int(0)
      for j in range(nnz):
        dof = Jcol[world, 0, adr + j] if wp.static(sparse) else j
        value = J[world, 0, adr + j] if wp.static(sparse) else J[world, r, j]
        if value == 0.0:
          continue
        if wp.static(sleep):
          if awake[world, treeid[dof]] == 0:
            continue
        pos = _find_column(columns, world, row, count, dof)
        scale = wp.float64(0.5) if nedges == 2 else wp.float64(1.0)
        values[world, row, pos] += scale * wp.float64(value)
    if wp.static(inverse):
      for i in range(count):
        dof = columns[world, row, i]
        factor_value = values[world, row, i]
        if factor_value != wp.float64(0.0):
          for k in range(fnnz[dof]):
            p = fadr[dof] + k
            pos = _find_column(columns, world, row, count, fcol[p])
            transformed[world, row, pos] += factor_value * factor[world, p]
    else:
      for step in range(count):
        i = count - 1 - step
        dof = columns[world, row, i]
        factor_value = values[world, row, i]
        for k in range(fnnz[dof] - 1):
          p = fadr[dof] + k
          pos = _find_column(columns, world, row, count, fcol[p])
          values[world, row, pos] -= factor_value * factor[world, p]
    total = wp.float64(0.0)
    for i in range(count):
      factor_value = transformed[world, row, i] if wp.static(inverse) else values[world, row, i]
      total += factor_value * factor_value * diag[world, columns[world, row, i]]
    metric[world, row] = total

  return kernel


@wp.kernel(enable_backward=False)
def _transformed_metric(
  nefc: wp.array[int], etype: wp.array2d[int], eid: wp.array2d[int], address: wp.array2d[int],
  columns: wp.array3d[int], values: wp.array3d[wp.float64], counts: wp.array2d[int],
  diag: wp.array2d[wp.float64], metric: wp.array2d[wp.float64],
):
  world, row = wp.tid()
  if row >= nefc[world] or nefc[world] > metric.shape[1]:
    return
  kind = etype[world, row]
  if kind < types.ConstraintType.CONTACT_FRICTIONLESS or kind > types.ConstraintType.CONTACT_ELLIPTIC:
    return
  cid = eid[world, row]
  if row != address[cid, 0]:
    return
  total = wp.float64(0.0)
  for i in range(counts[world, row]):
    value = values[world, row, i]
    total += value * value * diag[world, columns[world, row, i]]
  metric[world, row] = total


@cache_kernel
def _apply_metric(sparse: bool, adhesion_enabled: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    nv: int, nefc: wp.array[int], etype: wp.array2d[int], eid: wp.array2d[int],
    Jnnz: wp.array2d[int], Jadr: wp.array2d[int], Jcol: wp.array3d[int], J: wp.array3d[float],
    Mnnz: wp.array[int], Madr: wp.array[int], M: wp.array2d[float], qH: wp.array2d[float],
    address: wp.array2d[int], geom: wp.array[wp.vec2i], dim: wp.array[int], adhesion: wp.array[float],
    geom_body: wp.array[int], invweight: wp.array2d[wp.vec2], metric: wp.array2d[wp.float64],
    D: wp.array2d[float], aref: wp.array2d[float],
  ):
    world, row = wp.tid()
    if row >= nefc[world] or nefc[world] > metric.shape[1]:
      return
    kind = etype[world, row]
    if kind < types.ConstraintType.CONTACT_FRICTIONLESS or kind > types.ConstraintType.CONTACT_ELLIPTIC:
      return
    cid = eid[world, row]
    base = address[cid, 0]
    actual = float(metric[world, base])
    if actual <= types.MJ_MINVAL:
      return
    pair = geom[cid]
    weight = invweight[world % invweight.shape[0], geom_body[pair[0]]][0]
    weight += invweight[world % invweight.shape[0], geom_body[pair[1]]][0]
    # Undo the preceding diagonal-backbone scaling before substituting the
    # exact effective diagonal. Friction rows retain their authored ratios.
    num = float(0.0)
    den = float(0.0)
    nnz = Jnnz[world, base] if wp.static(sparse) else nv
    adr = Jadr[world, base] if wp.static(sparse) else int(0)
    for j in range(nnz):
      dof = Jcol[world, 0, adr + j] if wp.static(sparse) else j
      value = J[world, 0, adr + j] if wp.static(sparse) else J[world, base, j]
      p = Madr[dof] + Mnnz[dof] - 1
      num += value * value / qH[world, p]
      den += value * value / M[world, p]
    if den <= types.MJ_MINVAL:
      return
    old = D[world, row]
    new = wp.min(old * (num / den) * weight / actual, 1.0 / types.MJ_MINVAL)
    D[world, row] = new
    if wp.static(adhesion_enabled):
      if adhesion[cid] != 0.0 and old > types.MJ_MINVAL and new > types.MJ_MINVAL:
        correction = (1.0 / new - 1.0 / old) * adhesion[cid]
        if kind == types.ConstraintType.CONTACT_FRICTIONLESS or (kind == types.ConstraintType.CONTACT_ELLIPTIC and row == base):
          aref[world, row] += correction
        elif kind == types.ConstraintType.CONTACT_PYRAMIDAL and dim[cid] > 1:
          aref[world, row] += correction / float(2 * (dim[cid] - 1))

  return kernel


def init_workspace(d: types.Data, maxrow: int):
  """Allocate contact scratch before simulation or CUDA graph capture."""
  device = d.qacc.device
  inverse = bool(d.nworld == 1 and d.efm_inverse64.device.is_cuda and d.efm_inverse64.shape[1])
  bytes_per_row = maxrow * (4 + 8 + (8 if inverse else 0)) + (4 if inverse else 0)
  bytes_per_world = max(1, d.njmax * bytes_per_row)
  metric_bytes = d.nworld * d.njmax * 8
  scratch_budget = max(0, _CONTACT_METRIC_BUDGET_BYTES - metric_bytes)
  scratch_worlds = min(d.nworld, max(1, scratch_budget // bytes_per_world))
  shape = (scratch_worlds, d.njmax, maxrow)
  d._contact_metric_workspace = (
    wp.empty(shape, dtype=int, device=device),
    wp.empty(shape, dtype=wp.float64, device=device),
    wp.empty((scratch_worlds, d.njmax) if inverse else (0, 0), dtype=int, device=device),
    wp.empty(shape if inverse else (0, 0, 0), dtype=wp.float64, device=device),
    wp.empty((d.nworld, d.njmax), dtype=wp.float64, device=device),
  )


def _world_view(value: wp.array, worlds: slice) -> wp.array:
  """Keep optional empty arrays intact when slicing a consecutive world batch."""
  return value[worlds] if value.size else value


def regularize(m: types.Model, d: types.Data):
  """Replace rigid contact diagonals with J M_eff^-1 J^T, preserving friction ratios."""
  if not m.efm_qH_coupled or not m.efm_qH_maxrow or not d.njmax or not d.naconmax:
    return
  inverse = bool(d.nworld == 1 and d.efm_inverse64.device.is_cuda and d.efm_inverse64.shape[1])
  fast = inverse and m.is_sparse and m.opt.cone == types.ConeType.ELLIPTIC and m.efm_qH_maxrow <= 2048
  capacity = d.njmax
  sleeping = bool(m.opt.enableflags & types.EnableBit.SLEEP)
  columns, values, counts, transformed, metric = d._contact_metric_workspace

  def _active():
    if fast:
      # Reuse the row-Newton inverse-factor transform, but only for contact
      # normals. The pyramid cone uses the general path (no inverse factor).
      from mujoco_warp._src import solver

      smem_cols = 32
      while smem_cols < m.efm_qH_maxrow:
        smem_cols *= 2
      nwarps = min(capacity, 512)
      wp.launch(
        solver._sparse_newton_inverse_mul(smem_cols, True, sleeping),
        dim=(d.nworld, nwarps, 32),
        inputs=[d.nefc, d.efc.J_rownnz, d.efc.J_rowadr, d.efc.J_colind, d.efc.J,
                d.efc.type, d.efc.id, d.contact.efc_address, m.dof_treeid, d.tree_awake,
                m.efm_qH_rownnz, m.efm_qH_rowadr, m.efm_qH_colind, d.efm_inverse64, nwarps],
        outputs=[columns, values, counts, d.overflow], block_dim=32,
      )
      wp.launch(
        _transformed_metric, dim=(d.nworld, capacity),
        inputs=[d.nefc, d.efc.type, d.efc.id, d.contact.efc_address, columns, values, counts, d.efm_qHDiagInv64],
        outputs=[metric],
      )
    else:
      factor = d.efm_inverse64 if inverse else d.efm_qHLD64
      # Contact addresses are global, while constraint rows, factors, and
      # overflow flags are world-local. Reuse the same preallocated scratch for
      # successive world views; capture records the launches and their views.
      for start in range(0, d.nworld, columns.shape[0]):
        stop = min(start + columns.shape[0], d.nworld)
        worlds = slice(start, stop)
        wp.launch(
          _normal_metric(m.is_sparse, inverse, sleeping), dim=(stop - start, capacity),
          inputs=[m.nv, _world_view(d.nefc, worlds), _world_view(d.efc.type, worlds), _world_view(d.efc.id, worlds),
                  _world_view(d.efc.J_rownnz, worlds), _world_view(d.efc.J_rowadr, worlds),
                  _world_view(d.efc.J_colind, worlds), _world_view(d.efc.J, worlds), d.contact.efc_address,
                  m.dof_treeid, _world_view(d.tree_awake, worlds), m.efm_qH_rownnz, m.efm_qH_rowadr,
                  m.efm_qH_colind, _world_view(factor, worlds), _world_view(d.efm_qHDiagInv64, worlds)],
          outputs=[columns, values, transformed, _world_view(metric, worlds), _world_view(d.overflow, worlds)],
        )
    wp.launch(
      _apply_metric(m.is_sparse, m.flg_adhesion), dim=(d.nworld, d.njmax),
      inputs=[m.nv, d.nefc, d.efc.type, d.efc.id, d.efc.J_rownnz, d.efc.J_rowadr, d.efc.J_colind,
              d.efc.J, m.M_rownnz, m.M_rowadr, d.M, d.qH, d.contact.efc_address, d.contact.geom,
              d.contact.dim, d.contact.adhesion, m.geom_bodyid, m.body_invweight0, metric],
      outputs=[d.efc.D, d.efc.aref],
    )

  if sleeping and d.nworld == 1 and m.opt.graph_conditional:
    wp.capture_if(d.ntree_awake, on_true=_active)
  else:
    _active()

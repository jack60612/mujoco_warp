# Copyright 2026 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exact block elimination for a coupled metric with pendant free bodies.

Actuator and tendon Jacobians are rounded per DOF before entering the FP64
metric. A projected spatial inertia need not reproduce those stored rows.
Instead eliminate each pendant 6-by-6 block in the metric's own coordinates:
keep its triangular factor and cross panel, and subtract B.T A^-1 B from
its host chain (where C is already assembled). The remaining chain-closed
factor uses the same block LDL operation. Both factors and their inverses
stay in the original CSR order, including the entries for leaf contacts.

Trees joined by coupling terms form one component. A component whose trees
all sleep has no reader and is skipped; one with any awake tree is factored
whole. Components with pendants, which own nearly all levels, sit behind one
graph conditional.
"""

import dataclasses

import numpy as np
import warp as wp

from mujoco_warp._src.types import EnableBit
from mujoco_warp._src.types import JointType
from mujoco_warp._src.types import TrnType
from mujoco_warp._src.types import WrapType
from mujoco_warp._src.warp_util import cache_kernel


@dataclasses.dataclass
class Workspace:
  leaf_count: int
  levels: tuple[tuple[int, int, int, int], ...]
  pendant_levels: tuple[tuple[int, int, int, int], ...]
  panels: wp.array
  destinations: wp.array
  offsets: wp.array
  contributions: wp.array
  tree_component: wp.array
  component_pendant: wp.array
  component_awake: wp.array2d
  pendant_awake: wp.array


def _leaf_starts(mjm, layout):
  """Return free-joint starts with all cross-tree terms to just one body."""
  child = set(mjm.body_parentid[1:])
  leaves: dict[int, set[int]] = {
    int(body): set() for body in mjm.jnt_bodyid[mjm.jnt_type == JointType.FREE] if body not in child
  }
  if not leaves:
    return []

  from mujoco_warp._src import io

  site_body = mjm.site_bodyid
  unsupported = set()

  def record(dofs, bodies):
    owners = set(mjm.dof_bodyid[dofs])
    for leaf in owners & leaves.keys():
      if owners == {leaf}:
        continue
      if len(bodies) == 2 and leaf in bodies:
        leaves[leaf].update(bodies - {leaf})
      else:
        unsupported.add(leaf)

  tendon_bodies = []
  tendon_dofs = []
  for tendon, (start, count) in enumerate(zip(mjm.tendon_adr, mjm.tendon_num, strict=True)):
    wraps = slice(start, start + count)
    bodies = set(site_body[mjm.wrap_objid[wraps]]) if count == 2 and np.all(mjm.wrap_type[wraps] == WrapType.SITE) else set()
    adr, nnz = mjm.ten_J_rowadr[tendon], mjm.ten_J_rownnz[tendon]
    dofs = mjm.ten_J_colind[adr : adr + nnz]
    record(dofs, bodies if mjm.tendon_armature[tendon] == 0 else set())
    tendon_bodies.append(bodies)
    tendon_dofs.append(dofs)

  for act, (trn, (a, b)) in enumerate(zip(mjm.actuator_trntype, mjm.actuator_trnid, strict=True)):
    if trn in (TrnType.JOINT, TrnType.JOINTINPARENT):
      continue  # joint-local, including a six-DOF free joint
    if trn == TrnType.TENDON:
      record(tendon_dofs[a], tendon_bodies[a] if mjm.actuator_armature[act] == 0 else set())
    elif trn == TrnType.SITE:
      if b >= 0:
        first, second = site_body[a], site_body[b]
        record(io._body_dof_chain(mjm, first) + io._body_dof_chain(mjm, second), {first, second})
    elif trn == TrnType.SLIDERCRANK:
      record(io._body_dof_chain(mjm, site_body[a]) + io._body_dof_chain(mjm, site_body[b]), set())
    else:
      return []  # e.g. contact-dependent body transmission

  rows = np.repeat(np.arange(mjm.nv), layout["rownnz"])
  columns = layout["colind"]
  last_row = np.zeros(mjm.nv, dtype=int)
  np.maximum.at(last_row, columns, rows)
  result = []
  for leaf, hosts in leaves.items():
    if leaf in unsupported or len(hosts) != 1:
      continue
    start = int(mjm.body_dofadr[leaf])
    adr, nnz = layout["rowadr"][start], layout["rownnz"][start]
    host_chain = io._body_dof_chain(mjm, next(iter(hosts)))
    # The existing CSR and row solvers use reverse DOF order. A pendant panel
    # can be eliminated first only when all its external entries precede it.
    if (
      host_chain
      and np.all(last_row[start : start + 6] < start + 6)
      and np.array_equal(columns[adr : adr + nnz - 1], np.sort(host_chain))
    ):
      result.append(start)
  return sorted(result)


def create(mjm, d, layout):
  if d.nvmax < mjm.nv or not layout["size"] or mjm.nflex or not (mjm.ntendon or mjm.nactuator):
    return None
  leaves = _leaf_starts(mjm, layout)
  if not leaves:
    return None

  from mujoco_warp._src import io

  parents = io._efm_inverse_parents(layout)
  if parents is None:
    return None
  rowadr, rownnz, cols = (layout[k] for k in ("rowadr", "rownnz", "colind"))
  if any(not np.array_equal(parents[s + 1 : s + 6], np.arange(s, s + 5)) for s in leaves):
    return None

  # A supernode is a run of nested CSR rows. Split at the leaf panels so
  # they all finish before any backbone panel, regardless of authored order.
  panels = []
  owner = np.empty(mjm.nv, dtype=int)
  leaf_set = set(leaves)
  i = 0
  while i < mjm.nv:
    start = i
    i += 1
    if start in leaf_set:
      i = start + 6
    else:
      while i < min(start + 16, mjm.nv) and i not in leaf_set and parents[i] == i - 1:
        i += 1
    owner[start:i] = len(panels)
    panels.append((start, i, int(rownnz[start] - 1)))

  # Elimination roots label the coupled components. Every DOF chain of a tree
  # starts at its root DOF, so a tree never spans two.
  component = np.arange(mjm.nv)
  for i in range(mjm.nv):
    if parents[i] >= 0:
      component[i] = component[parents[i]]
  _, component = np.unique(component, return_inverse=True)
  tree_component = np.empty(mjm.ntree, dtype=int)
  tree_component[mjm.dof_treeid] = component
  pendant = np.zeros(int(component.max()) + 1, dtype=bool)
  pendant[component[leaves]] = True

  height = np.ones(len(panels), dtype=int)
  for p in range(len(panels) - 1, -1, -1):
    start = panels[p][0]
    if start in leaf_set:
      height[p] = 0
    if parents[start] >= 0:
      dest = owner[parents[start]]
      height[dest] = max(height[dest], height[p] + 1)

  panel_component = component[[p[0] for p in panels]]
  row_component = np.repeat(component, rownnz)
  panel_order, destinations, offsets, contributions = [], [], [0], []

  def schedule(members):
    levels = []
    for level in range(int(height.max()) + 1):
      begin, update_begin = len(panel_order), len(destinations)
      keys, terms = [], []
      for p in np.flatnonzero((height == level) & members):
        start, end, prefix = panels[p]
        panel_order.append((start, end, prefix, panel_component[p]))
        if prefix == 0:
          continue
        # Every pair in the prefix already exists in the chain-closed CSR.
        # Its position is the column's position in the common prefix.
        i, j = np.tril_indices(prefix)
        chain = cols[rowadr[start] : rowadr[start] + prefix]
        keys.append(rowadr[chain[i]] + j)
        terms.append(np.column_stack((np.full(len(i), start), np.full(len(i), end), i, j)))
      if keys:
        keys = np.concatenate(keys)
        order = np.argsort(keys, kind="stable")
        keys = keys[order]
        unique, counts = np.unique(keys, return_counts=True)
        destinations.extend(zip(unique.tolist(), row_component[unique].tolist()))
        offsets.extend((offsets[-1] + counts.cumsum()).tolist())
        contributions.append(np.concatenate(terms)[order])
      if begin < len(panel_order):
        levels.append((begin, len(panel_order) - begin, update_begin, len(destinations) - update_begin))
    return tuple(levels)

  levels = schedule(~pendant[panel_component])
  pendant_levels = schedule(pendant[panel_component])

  device = d.qacc.device
  return Workspace(
    len(leaves),
    levels,
    pendant_levels,
    wp.array(np.asarray(panel_order, dtype=np.int32), dtype=wp.vec4i, device=device),
    wp.array(np.asarray(destinations, dtype=np.int32).reshape(-1, 2), dtype=wp.vec2i, device=device),
    wp.array(np.asarray(offsets, dtype=np.int32), dtype=int, device=device),
    wp.array(
      np.concatenate(contributions).astype(np.int32, copy=False) if contributions else np.empty((0, 4), np.int32),
      dtype=wp.vec4i,
      device=device,
    ),
    wp.array(tree_component.astype(np.int32), dtype=int, device=device),
    wp.array(pendant.astype(np.int32), dtype=int, device=device),
    wp.ones((d.nworld, pendant.size), dtype=int, device=device),
    wp.ones(1, dtype=int, device=device),
  )


@wp.func_native(snippet="#if defined(__CUDA_ARCH__)\n__syncthreads();\n#endif\n")
def _barrier(): ...


@wp.kernel(enable_backward=False)
def _mark_awake(
  tree_component: wp.array[int],
  component_pendant: wp.array[int],
  tree_awake: wp.array2d[int],
  component_awake: wp.array2d[int],
  pendant_awake: wp.array[int],
):
  tree = wp.tid()
  component = tree_component[tree]
  if tree_awake[0, tree] != 0:
    component_awake[0, component] = 1
    if component_pendant[component] != 0:
      pendant_awake[0] = 1


@cache_kernel
def _factor_panels(width: int):
  @wp.kernel(module="unique", enable_backward=False, grid_stride=False)
  def kernel(
    base: int,
    panels: wp.array[wp.vec4i],
    component_awake: wp.array2d[int],
    rowadr: wp.array[int],
    factor: wp.array2d[wp.float64],
    diagonal: wp.array2d[wp.float64],
  ):
    w, panel, lane = wp.tid()
    start, end, prefix = panels[base + panel][0], panels[base + panel][1], panels[base + panel][2]
    if component_awake[w, panels[base + panel][3]] == 0:
      return
    for r in range(end - start - 1, -1, -1):
      k = start + r
      adr = rowadr[k]
      n = prefix + r
      pivot = factor[w, adr + n]
      inv = wp.float64(1.0) / pivot
      if lane == 0:
        diagonal[w, k] = inv
      for j in range(lane, n, wp.static(width)):
        factor[w, adr + j] *= inv
      _barrier()
      for q in range(lane, r * n, wp.static(width)):
        i, j = q // n, q % n
        if j <= prefix + i:
          factor[w, rowadr[start + i] + j] -= factor[w, adr + prefix + i] * factor[w, adr + j] * pivot
      _barrier()

  return kernel


@wp.kernel(enable_backward=False)
def _subtract_schur(
  base: int,
  destinations: wp.array[wp.vec2i],
  component_awake: wp.array2d[int],
  offsets: wp.array[int],
  contributions: wp.array[wp.vec4i],
  rowadr: wp.array[int],
  rownnz: wp.array[int],
  factor: wp.array2d[wp.float64],
):
  w, slot = wp.tid()
  slot += base
  address = destinations[slot][0]
  if component_awake[w, destinations[slot][1]] == 0:
    return
  value = factor[w, address]
  for t in range(offsets[slot], offsets[slot + 1]):
    term = contributions[t]
    for k in range(term[0], term[1]):
      adr = rowadr[k]
      value -= factor[w, adr + term[2]] * factor[w, adr + term[3]] * factor[w, adr + rownnz[k] - 1]
  factor[w, address] = value


def factor(m, d, matrix, factor, diagonal):
  work = d._leaf_mass_workspace
  width = 128 if matrix.device.is_cuda else 1
  wp.copy(factor, matrix)

  def eliminate(levels):
    for panel, n_panel, update, n_update in levels:
      wp.launch(
        _factor_panels(width),
        dim=(d.nworld, n_panel, width),
        inputs=[panel, work.panels, work.component_awake, m.efm_qH_rowadr],
        outputs=[factor, diagonal],
        block_dim=width,
      )
      if n_update:
        wp.launch(
          _subtract_schur,
          dim=(d.nworld, n_update),
          inputs=[
            update,
            work.destinations,
            work.component_awake,
            work.offsets,
            work.contributions,
            m.efm_qH_rowadr,
            m.efm_qH_rownnz,
          ],
          outputs=[factor],
        )

  # Only the single-world CUDA inverse leaves sleeping rows unread. The
  # general triangular solve also visits them.
  if (
    m.opt.enableflags & EnableBit.SLEEP
    and m.opt.graph_conditional
    and d.nworld == 1
    and matrix.device.is_cuda
    and d.efm_inverse64.shape[1]
  ):
    work.component_awake.zero_()
    work.pendant_awake.zero_()
    wp.launch(
      _mark_awake,
      dim=m.ntree,
      inputs=[work.tree_component, work.component_pendant, d.tree_awake],
      outputs=[work.component_awake, work.pendant_awake],
    )
    eliminate(work.levels)
    wp.capture_if(work.pendant_awake, on_true=eliminate, levels=work.pendant_levels)
  else:
    eliminate(work.levels)
    eliminate(work.pendant_levels)

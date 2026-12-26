# Copyright 2026 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

"""Articulated-body construction of a chain-closed effective metric factor.

The numeric body reduction is exact in double precision. Tendon and actuator
couplings are retained as a low-rank update and folded into the ordinary sparse
factor and inverse, so the existing Newton preparation and solve consume them.
"""

import dataclasses

import numpy as np
import warp as wp

from mujoco_warp._src import mass64
from mujoco_warp._src import mass_f64
from mujoco_warp._src.types import EnableBit
from mujoco_warp._src.types import ObjType
from mujoco_warp._src.types import OverflowType
from mujoco_warp._src.types import vec10
from mujoco_warp._src.warp_util import cache_kernel

wp.set_module_options({"enable_backward": False})


@dataclasses.dataclass
class Workspace:
  """Graph-safe storage for the exact articulated factor and rank updates."""

  levels: tuple
  root_tree: wp.array
  root_level_offsets: wp.array
  root_group_offsets: wp.array
  root_groups: wp.array
  few_awake: wp.array
  log_depth: int
  rank: int
  active_count: int
  correction_count: int
  transform_count: int
  child_ptr: wp.array
  child: wp.array
  group_ptr: wp.array
  group_body: wp.array
  depth: wp.array
  up: wp.array
  actuator_ptr: wp.array
  actuator_id: wp.array
  local_mass_pairs: wp.array
  m_colptr: wp.array
  m_colrow: wp.array
  m_perm: wp.array
  m_row: wp.array
  efm_row: wp.array
  active: wp.array
  active_index: wp.array
  inverse_map: wp.array
  selected: wp.array
  selected_ptr: wp.array
  jac_map: wp.array
  source_kind: wp.array
  source_id: wp.array
  source_scale: wp.array
  joint_armature: wp.array
  tendon_armature: wp.array
  tendon_has_armature: wp.array
  bar: wp.array
  gain: wp.array
  transition: wp.array
  local_inverse: wp.array
  projected: wp.array
  diagonal: wp.array
  bad_body: wp.array
  prefix: wp.array
  base_inverse: wp.array
  jac: wp.array
  scale: wp.array
  transformed: wp.array
  sums0: wp.array
  sums1: wp.array
  coefficients: wp.array
  bad_rank: wp.array
  row_sums: wp.array
  transform_i: wp.array
  transform_t: wp.array
  transform_ptr: wp.array
  transform_inv: wp.array
  transform_dof: wp.array
  rank_cols_ptr: wp.array
  rank_cols: wp.array


def _rank_sources(mjm, actuator_dofs, mass_parent):
  """Return exact rank terms, including the ancestor-masked tendon armature."""
  import mujoco

  tendon_has_armature = [float(mjm.tendon_armature[t]) != 0.0 for t in range(mjm.ntendon)]
  for a in range(mjm.nactuator):
    if int(mjm.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_TENDON):
      tid = int(mjm.actuator_trnid[a, 0])
      if 0 <= tid < mjm.ntendon:
        tendon_has_armature[tid] = True

  sources = []
  for t in range(mjm.ntendon):
    start = int(mjm.ten_J_rowadr[t])
    count = int(mjm.ten_J_rownnz[t])
    jac = {int(j): start + k for k, j in enumerate(mjm.ten_J_colind[start : start + count])}
    if not jac:
      continue
    sources.append((0, t, 1, jac))  # effective tendon damping and stiffness

    if not tendon_has_armature[t]:
      continue

    # M stores tendon armature only at ancestor-related pairs. For a tree,
    # the sum of root-to-leaf outer products minus (children-1) outer products
    # at each branch has exactly that ancestor mask, including its diagonal.
    closure = set()
    for node in jac:
      while node >= 0 and node not in closure:
        closure.add(node)
        node = int(mass_parent[node])
    children = {node: 0 for node in closure}
    for node in closure:
      parent = int(mass_parent[node])
      if parent in children:
        children[parent] += 1
    for node, count in sorted(children.items()):
      weight = 1 if count == 0 else 1 - count if count > 1 else 0
      if not weight:
        continue
      path = {}
      while node >= 0:
        if node in jac:
          path[node] = jac[node]
        node = int(mass_parent[node])
      if path:
        sources.append((1, t, weight, path))

  for actuator, dofs in enumerate(actuator_dofs):
    if len(dofs) > 1:
      # -2 marks an actuator moment, whose sparse row addresses are dynamic.
      sources.append((2, actuator, 1, {dof: -2 for dof in dofs}))
  return sources, tendon_has_armature


def _actuator_dofs(mjm, actuator):
  """Return the possible moment support, or None for state-dependent support."""
  import mujoco

  from mujoco_warp._src import io

  trn = int(mjm.actuator_trntype[actuator])
  id0, id1 = mjm.actuator_trnid[actuator]
  if trn in (int(mujoco.mjtTrn.mjTRN_JOINT), int(mujoco.mjtTrn.mjTRN_JOINTINPARENT)):
    count = {int(mujoco.mjtJoint.mjJNT_FREE): 6, int(mujoco.mjtJoint.mjJNT_BALL): 3}.get(int(mjm.jnt_type[id0]), 1)
    return list(range(mjm.jnt_dofadr[id0], mjm.jnt_dofadr[id0] + count))
  if trn == int(mujoco.mjtTrn.mjTRN_TENDON):
    adr, count = int(mjm.ten_J_rowadr[id0]), int(mjm.ten_J_rownnz[id0])
    return list(mjm.ten_J_colind[adr:adr + count])
  if trn in (int(mujoco.mjtTrn.mjTRN_SITE), int(mujoco.mjtTrn.mjTRN_SLIDERCRANK)):
    dofs = io._body_dof_chain(mjm, int(mjm.site_bodyid[id0]))
    if id1 >= 0:
      dofs += io._body_dof_chain(mjm, int(mjm.site_bodyid[id1]))
    return dofs
  return None


def create(mjm, d):
  """Allocate a model-specific, graph-safe workspace for the eligible sparse path."""
  from mujoco_warp._src import io

  if (
    not d.qacc.device.is_cuda
    or not io._efm_inverse_eligible(mjm, d.nworld)
    or not d.efm_inverse64.shape[1]
    or d.newton_row_capacity == 0
    or d.nvmax < mjm.nv
  ):
    return None
  if mjm.nflex or np.max(mjm.body_dofnum) > 6:
    return None
  if mjm.opt.wind.any() or mjm.opt.density > 0 or mjm.opt.viscosity > 0:
    return None
  layout = io._efm_layout(mjm)
  if not layout["active"] or io._efm_inverse_parents(layout) is None:
    return None

  # v4 may omit simple-DOF ancestors from M; use its actual indexed rows,
  # not dof_parentid, when decomposing tendon armature and building the inverse.
  mrn, mra = np.asarray(mjm.M_rownnz), np.asarray(mjm.M_rowadr)
  mci = np.asarray(mjm.M_colind[:int(mrn.sum())], dtype=np.int32)
  mass_parent = np.full(mjm.nv, -1, dtype=np.int32)
  for i in range(mjm.nv):
    row = mci[mra[i]:mra[i] + mrn[i]]
    if not len(row) or row[-1] != i:
      return None
    if len(row) > 1:
      parent = int(row[-2])
      if not np.array_equal(mci[mra[parent]:mra[parent] + mrn[parent]], row[:-1]):
        return None
      mass_parent[i] = parent

  # A compressed same-body block can be evaluated as its indexed diagonal
  # only if no ancestor or descendant DOFs induce an omitted Schur coupling.
  subtree_dofs = np.asarray(mjm.body_dofnum, dtype=np.int32).copy()
  for b in range(mjm.nbody - 1, 0, -1):
    subtree_dofs[mjm.body_parentid[b]] += subtree_dofs[b]
  local_mass_pairs = np.zeros(mjm.nbody, dtype=np.int32)
  for b in range(1, mjm.nbody):
    start, count = int(mjm.body_dofadr[b]), int(mjm.body_dofnum[b])
    if count < 2:
      continue
    # Pack the strictly lower triangle of the same-body DOFs (at most six).
    # The numeric body kernel need not search the full ancestor CSR row.
    mask = 0
    for hi in range(1, count):
      i = start + hi
      for dof in mci[mra[i]:mra[i] + mrn[i] - 1]:
        if dof >= start:
          mask |= 1 << (hi * (hi - 1) // 2 + int(dof) - start)
    local_mass_pairs[b] = mask
    compressed = mask != (1 << (count * (count - 1) // 2)) - 1
    if compressed and (mjm.dof_parentid[start] >= 0 or subtree_dofs[b] != count):
      return None

  actuator_dofs = []
  for a in range(mjm.nactuator):
    dofs = _actuator_dofs(mjm, a)
    if dofs is None:
      return None
    actuator_dofs.append(sorted(set(int(j) for j in dofs)))
  sources, tendon_has_armature = _rank_sources(mjm, actuator_dofs, mass_parent)
  rank = len(sources)
  # A warp's dense suffix solve uses this much shared memory. CUDA devices
  # provide at least 48 KiB per block; larger ranks use the standard factor.
  if rank and 8 * (rank * rank + 3 * rank) + 4 * rank + 4 > 48 * 1024:
    return None

  n, nb = mjm.nv, mjm.nbody
  child_ptr, child, group_ptr, group_body, offsets = io._unary_chain_levels(mjm.body_parentid, max_group=16)
  depth = np.zeros(nb, dtype=np.int32)
  world_root = np.zeros(nb, dtype=np.int32)
  for b in range(1, nb):
    parent = int(mjm.body_parentid[b])
    depth[b] = depth[parent] + 1
    world_root[b] = world_root[parent] if parent else b

  # A body's factor only depends on descendants below the same world child.
  # Keep topological levels within each root but omit levels from other roots.
  root_levels: dict[int, dict[int, list[int]]] = {}
  group_head = group_body[group_ptr[:-1]]
  for level, (start, count) in enumerate(offsets):
    for group in range(start, start + count):
      root = int(world_root[group_head[group]])
      root_levels.setdefault(root, {}).setdefault(level, []).append(group)
  root_tree, root_level_offsets, root_group_offsets, root_groups = [], [0], [0], []
  for levels in root_levels.values():
    tree_ids = set()
    for groups in levels.values():
      tree_ids.update(mjm.body_treeid[group_head[groups]])
      root_groups.extend(groups)
      root_group_offsets.append(len(root_groups))
    root_level_offsets.append(len(root_group_offsets) - 1)
    root_tree.append(tree_ids.pop() if len(tree_ids) == 1 else -1)

  log_depth = max(1, int(np.ceil(np.log2(int(depth.max()) + 1))))
  up = np.full((log_depth, nb), -1, dtype=np.int32)
  up[0, 1:] = mjm.body_parentid[1:]
  up[0, up[0] == 0] = -1
  for k in range(1, log_depth):
    valid = up[k - 1] >= 0
    up[k, valid] = up[k - 1, up[k - 1, valid]]

  act_for_dof = [[] for _ in range(n)]
  for a, dofs in enumerate(actuator_dofs):
    if len(dofs) == 1:
      act_for_dof[dofs[0]].append(a)
  act_ptr = np.r_[0, np.cumsum([len(a) for a in act_for_dof])]
  act_id = [a for group in act_for_dof for a in group]
  mrow = np.repeat(np.arange(n, dtype=np.int32), mrn)
  perm = np.argsort(mci, kind="stable").astype(np.int32)
  colptr = np.r_[0, np.cumsum(np.bincount(mci, minlength=n))]

  jac_map = np.full((n, rank), -1, dtype=np.int32)
  active_set = set()
  for t, (_, _, _, jac) in enumerate(sources):
    for dof, index in jac.items():
      jac_map[dof, t] = index
      active_set.update(mci[mra[dof] : mra[dof] + mrn[dof]])
  active = np.array(sorted(active_set), dtype=np.int32)
  active_index = np.full(n, -1, dtype=np.int32)
  active_index[active] = np.arange(len(active))
  erow = np.asarray(layout["rownnz"], dtype=np.int32)
  eadr = np.asarray(layout["rowadr"], dtype=np.int32)
  ecols = np.asarray(layout["colind"], dtype=np.int32)
  inv_map = np.full(len(ecols), -1, dtype=np.int32)
  selected, selected_ptr = [], [0]
  for i in range(n):
    start = int(mra[i])
    base = mci[start : start + mrn[i]]
    first = int(eadr[i])
    columns = ecols[first : first + erow[i]]
    p = np.searchsorted(base, columns)
    valid = p < len(base)
    valid[valid] &= base[p[valid]] == columns[valid]
    inv_map[np.arange(first, first + len(columns))[valid]] = start + p[valid]
    selected.extend((np.flatnonzero((active_index[columns] >= 0) & (columns < i)) + first).tolist())
    selected_ptr.append(len(selected))

  device = d.qacc.device
  def ints(value):
    return wp.array(np.asarray(value, dtype=np.int32), dtype=int, device=device)
  def doubles(shape):
    return wp.zeros(shape, dtype=wp.float64, device=device)
  efm_row = np.repeat(np.arange(n, dtype=np.int32), erow)
  pair_entries: dict[tuple[int, int], list[tuple[int, int]]] = {}
  for t in range(rank):
    for k in np.flatnonzero(jac_map[:, t] != -1):
      k_int = int(k)
      for p_adr in range(int(mra[k_int]), int(mra[k_int] + mrn[k_int])):
        i_int = int(mci[p_adr])
        pair_entries.setdefault((i_int, t), []).append((k_int, p_adr))
  transform_i, transform_t, transform_ptr = [], [], [0]
  transform_inv, transform_dof = [], []
  nz_mask = np.zeros((len(active), rank), dtype=bool)
  for (i_int, t), entries in sorted(pair_entries.items()):
    entries.sort(key=lambda pair: pair[0])
    transform_i.append(i_int)
    transform_t.append(t)
    for k_int, p_adr in entries:
      transform_inv.append(p_adr)
      transform_dof.append(k_int)
    transform_ptr.append(len(transform_inv))
    nz_mask[int(active_index[i_int]), t] = True

  rank_cols_ptr = [0]
  rank_cols = []
  if rank > 0 and len(active) > 0:
    parent_uf = list(range(rank))
    def _find_uf(u: int) -> int:
      while parent_uf[u] != u:
        parent_uf[u] = parent_uf[parent_uf[u]]
        u = parent_uf[u]
      return u
    row_blocks: list[list[int]] = [[] for _ in range(len(active))]
    for row in reversed(range(len(active))):
      init_cols = np.flatnonzero(nz_mask[row])
      roots = {_find_uf(int(c)) for c in init_cols}
      row_blocks[row] = [c for c in range(rank) if _find_uf(c) in roots]
      if len(init_cols) > 1:
        r0 = _find_uf(int(init_cols[0]))
        for c in init_cols[1:]:
          rc = _find_uf(int(c))
          if rc != r0:
            parent_uf[rc] = r0
    for block in row_blocks:
      rank_cols.extend(block)
      rank_cols_ptr.append(len(rank_cols))

  nr, ns, nnz, nt = len(active), len(selected), len(mci), len(transform_i)
  return Workspace(
    tuple(offsets), ints(root_tree), ints(root_level_offsets), ints(root_group_offsets), ints(root_groups),
    wp.zeros(1, dtype=int, device=device), log_depth, rank, nr, ns, nt,
    ints(child_ptr), ints(child), ints(group_ptr), ints(group_body), ints(depth), ints(up.ravel()),
    ints(act_ptr), ints(act_id), ints(local_mass_pairs), ints(colptr), ints(mrow[perm]), ints(perm), ints(mrow), ints(efm_row),
    ints(active), ints(active_index), ints(inv_map), ints(selected), ints(selected_ptr), ints(jac_map.ravel()),
    ints([s[0] for s in sources]), ints([s[1] for s in sources]), ints([s[2] for s in sources]),
    doubles(n), doubles(mjm.ntendon), ints([int(x) for x in tendon_has_armature]),
    doubles(nb * 36), doubles(nb * 36), doubles(nb * 36), doubles(nb * 36), doubles(nb * 36),
    doubles((1, n)), wp.zeros(nb, dtype=int, device=device),
    doubles(log_depth * nb * 36), doubles((1, nnz)),
    doubles((n, rank)), doubles(rank), doubles((n, rank)), doubles((nr, rank, rank)),
    doubles((nr, rank, rank)), doubles((nr, rank)), wp.zeros(nr, dtype=int, device=device), doubles((ns, rank)),
    ints(transform_i), ints(transform_t), ints(transform_ptr), ints(transform_inv), ints(transform_dof),
    ints(rank_cols_ptr), ints(rank_cols),
  )


@wp.kernel
def _armatures(
  jnt_actuatorid: wp.array[int], dof_jntid: wp.array[int], dof_armature: wp.array2d[float],
  tendon_actuatorid: wp.array[int], tendon_armature: wp.array2d[float],
  trntype: wp.array[int], trnid: wp.array[wp.vec2i], actuator_armature: wp.array2d[float],
  actuator_gear: wp.array2d[wp.spatial_vector], tendon_has_armature: wp.array[int],
  joint_out: wp.array[wp.float64], tendon_out: wp.array[wp.float64], bad_body: wp.array[int],
):
  i = wp.tid()
  if i == 0:
    bad_body[0] = 0
  if i < dof_jntid.shape[0]:
    j = dof_jntid[i]
    joint_out[i] = wp.float64(dof_armature[0, i]) + mass_f64._actuator_armature(
      trntype, trnid, actuator_armature, actuator_gear, 0, int(ObjType.JOINT), j, jnt_actuatorid[j],
    )
  if i < tendon_actuatorid.shape[0]:
    arm = wp.float64(tendon_armature[0, i]) + mass_f64._actuator_armature(
      trntype, trnid, actuator_armature, actuator_gear, 0, int(ObjType.TENDON), i, tendon_actuatorid[i],
    )
    tendon_out[i] = arm
    if arm != wp.float64(0.0) and tendon_has_armature[i] == 0:
      wp.atomic_or(bad_body, 0, 1)


_BODY_GROUP_CODE = '''
#if defined(__CUDA_ARCH__)
 BODY_SHARED_STORAGE
 const int lane=BODY_LANE;
 const int* gb=(const int*)gbody.data;
 const int* count=(const int*)dcnt.data; const int* start=(const int*)dadr.data;
 const int* ptr=(const int*)cptr.data; const int* child=(const int*)cidx.data;
 const int* ap=(const int*)actptr.data; const int* ai=(const int*)actid.data;
 const float* sv=(const float*)s.data; const float* in=(const float*)cin.data;
 const float* dg=(const float*)diag.data; const double* ar=(const double*)arm.data;
 const float* as=(const float*)acts.data; const float* am=(const float*)moment.data;
 const int* mn=(const int*)moment_nnz.data; const int* ma=(const int*)moment_adr.data;
 const int* local_pairs=(const int*)mass_pairs.data;
 double* outbar=(double*)bar.data; double* outK=(double*)outk.data; double* outF=(double*)outf.data;
 double* outI=(double*)il.data; double* outSP=(double*)sp.data;
 double* outD=(double*)dinv.data; int* err=(int*)bad.data;
 for(int x=gstart;x<gend;++x) {
   const int node=gb[x];
   const int d=count[node], first=start[node];
   for(int z=lane;z<36;z+=32) {
     int r=z/6,c=z%6; const float* q=in+node*10; double v=0.0;
     if(r==0){if(c==0)v=q[0];else if(c==1)v=q[3];else if(c==2)v=q[4];else if(c==4)v=-q[8];else if(c==5)v=q[7];}
     else if(r==1){if(c==0)v=q[3];else if(c==1)v=q[1];else if(c==2)v=q[5];else if(c==3)v=q[8];else if(c==5)v=-q[6];}
     else if(r==2){if(c==0)v=q[4];else if(c==1)v=q[5];else if(c==2)v=q[2];else if(c==3)v=-q[7];else if(c==4)v=q[6];}
     else if(r==3){if(c==1)v=q[8];else if(c==2)v=-q[7];else if(c==3)v=q[9];}
     else if(r==4){if(c==0)v=-q[8];else if(c==2)v=q[6];else if(c==4)v=q[9];}
     else {if(c==0)v=q[7];else if(c==1)v=-q[6];else if(c==5)v=q[9];}
     if(x==gstart){for(int t=ptr[node];t<ptr[node+1];++t)v+=outbar[child[t]*36+z];}
     else{v+=BAR[z];}
     if(d==0) {
       // A welded body passes up its accumulated inertia without elimination.
       BAR[z]=v;
       if(x==gend-1) outbar[node*36+z]=v;
       outF[node*36+z]=r==c?1.0:0.0;
       outK[node*36+z]=0.0;
       outI[node*36+z]=r==c?1.0:0.0;
       outSP[node*36+z]=0.0;
     } else {
       A[z]=v; S[z]=c<d ? (double)sv[(first+c)*6+r] : 0.0;
       LL[z]=r==c?1.0:0.0; IL[z]=r==c?1.0:0.0;
     }
   }
   if(lane==0)err[node]=0;
   __syncwarp();
   if(d==0) continue;
   const int mask=local_pairs[node];
   for(int z=lane;z<36;z+=32) {
     int r=z/6,c=z%6; double v=0.0;
     if(c<d)for(int j=0;j<6;++j)v+=A[r*6+j]*S[j*6+c];
     P[z]=v;
   }
   __syncwarp();
   for(int z=lane;z<36;z+=32) {
     int r=z/6,c=z%6; double v=0.0;
     if(r<d && c<d) {
       for(int j=0;j<6;++j)v+=S[j*6+r]*P[j*6+c];
       if(r!=c) {
         int hi=r>c?r:c,lo=r<c?r:c;
         if(!(mask & (1 << (hi*(hi-1)/2+lo)))) v=0.0;
       }
       if(r==c) {int dof=first+r; v+=(double)dg[dof]+(double)ar[dof];
         for(int t=ap[dof];t<ap[dof+1];++t){int a=ai[t];if(mn[a]){double xval=(double)am[ma[a]];v+=(double)as[a]*xval*xval;}}}
     } else if(r==c) v=1.0;
     D[z]=v;
   }
   __syncwarp();
   for(int k=d-1;k>=0;--k) {
     if(lane==0) {
       double p=D[k*6+k];
       double inv=(p>0.0 && isfinite(p)) ? (1.0/p) : 0.0;
       if(!(inv>0.0) || !isfinite(inv)) {err[node]=1; inv=1.0;}
       D[k*6+k]=inv; outD[first+k]=inv;
     }
     __syncwarp();
     if(lane<k) LL[k*6+lane]=D[k*6+lane]*D[k*6+k];
     __syncwarp();
     for(int z=lane;z<36;z+=32) {int r=z/6,c=z%6;if(r<k && c<k)D[z]-=LL[k*6+r]*D[k*6+c];}
     __syncwarp();
   }
   for(int r=1;r<d;++r) {
     if(lane<r) {double v=0.0;for(int q=lane;q<r;++q)v+=LL[r*6+q]*IL[q*6+lane]; IL[r*6+lane]=-v;}
     __syncwarp();
   }
   for(int z=lane;z<36;z+=32) {
     int r=z/6,c=z%6; double v=0.0;
     if(r<d && c<d)for(int q=0;q<d;++q)v+=IL[r*6+q]*D[q*6+q]*IL[c*6+q];
     DI[z]=v;
   }
   __syncwarp();
   for(int z=lane;z<36;z+=32) {
     int r=z/6,c=z%6; double v=0.0;
     if(r<d)for(int j=0;j<d;++j)v+=DI[r*6+j]*P[c*6+j];
     K[z]=v;
   }
   __syncwarp();
   for(int z=lane;z<36;z+=32) {
     int r=z/6,c=z%6;double f=r==c?1.0:0.0, ib=A[z],spr=0.0;
     for(int j=0;j<d;++j){f-=S[r*6+j]*K[j*6+c];spr+=S[r*6+j]*IL[j*6+c];ib-=P[r*6+j]*K[j*6+c];}
     BAR[z]=ib;
     if(x==gend-1) outbar[node*36+z]=ib;
     outF[node*36+z]=f;outK[node*36+z]=K[z];
     outI[node*36+z]=IL[z];outSP[node*36+z]=spr;
   }
   __syncwarp();
 }
#endif
'''

_BODY_SHARED = "__shared__ double A[36], S[36], P[36], D[36], DI[36], LL[36], IL[36], K[36], BAR[36];"
_BODY_SHARED_MULTI = """
 __shared__ double A_s[8][36], S_s[8][36], P_s[8][36], D_s[8][36], DI_s[8][36];
 __shared__ double LL_s[8][36], IL_s[8][36], K_s[8][36], BAR_s[8][36];
 const int warp=threadIdx.x/32;
 double *A=A_s[warp], *S=S_s[warp], *P=P_s[warp], *D=D_s[warp], *DI=DI_s[warp];
 double *LL=LL_s[warp], *IL=IL_s[warp], *K=K_s[warp], *BAR=BAR_s[warp];
"""


@wp.func_native(snippet=_BODY_GROUP_CODE.replace("BODY_SHARED_STORAGE", _BODY_SHARED).replace("BODY_LANE", "threadIdx.x"))
def _body_group(gstart: int, gend: int, gbody: wp.array[int], dcnt: wp.array[int], dadr: wp.array[int],
                cptr: wp.array[int], cidx: wp.array[int], actptr: wp.array[int], actid: wp.array[int],
                s: wp.array2d[wp.spatial_vector], cin: wp.array2d[vec10], diag: wp.array2d[float],
                arm: wp.array[wp.float64], acts: wp.array2d[float], moment: wp.array2d[float],
                moment_nnz: wp.array2d[int], moment_adr: wp.array2d[int], mass_pairs: wp.array[int],
                bar: wp.array[wp.float64],
                outk: wp.array[wp.float64], outf: wp.array[wp.float64], il: wp.array[wp.float64],
                sp: wp.array[wp.float64], dinv: wp.array2d[wp.float64], bad: wp.array[int]):
  ...


@wp.func_native(
  snippet=_BODY_GROUP_CODE.replace("BODY_SHARED_STORAGE", _BODY_SHARED_MULTI).replace("BODY_LANE", "threadIdx.x % 32")
)
def _body_group_fused(gstart: int, gend: int, gbody: wp.array[int], dcnt: wp.array[int], dadr: wp.array[int],
                      cptr: wp.array[int], cidx: wp.array[int], actptr: wp.array[int], actid: wp.array[int],
                      s: wp.array2d[wp.spatial_vector], cin: wp.array2d[vec10], diag: wp.array2d[float],
                      arm: wp.array[wp.float64], acts: wp.array2d[float], moment: wp.array2d[float],
                      moment_nnz: wp.array2d[int], moment_adr: wp.array2d[int], mass_pairs: wp.array[int],
                      bar: wp.array[wp.float64],
                      outk: wp.array[wp.float64], outf: wp.array[wp.float64], il: wp.array[wp.float64],
                      sp: wp.array[wp.float64], dinv: wp.array2d[wp.float64], bad: wp.array[int]):
  ...


@wp.func_native(snippet="#if defined(__CUDA_ARCH__)\n__syncthreads();\n#endif\n")
def _body_level_barrier():
  ...


@wp.kernel
def _select_fused_body_levels(nbody_awake: wp.array[int], few_awake: wp.array[int]):
  few_awake[0] = int(nbody_awake[0] <= 64)


@wp.kernel(enable_backward=False)
def _body_levels_fused(root_tree: wp.array[int], level_offsets: wp.array[int],
                       group_offsets: wp.array[int], groups: wp.array[int],
                       gptr: wp.array[int], body: wp.array[int], body_treeid: wp.array[int],
                       tree_awake: wp.array2d[int], dcnt: wp.array[int], dadr: wp.array[int],
                       cptr: wp.array[int], cidx: wp.array[int], actptr: wp.array[int], actid: wp.array[int],
                       s: wp.array2d[wp.spatial_vector], cin: wp.array2d[vec10], diag: wp.array2d[float],
                       arm: wp.array[wp.float64], acts: wp.array2d[float], moment: wp.array2d[float],
                       moment_nnz: wp.array2d[int], moment_adr: wp.array2d[int], mass_pairs: wp.array[int],
                       bar: wp.array[wp.float64], outk: wp.array[wp.float64],
                       outf: wp.array[wp.float64], il: wp.array[wp.float64], sp: wp.array[wp.float64],
                       dinv: wp.array2d[wp.float64], bad: wp.array[int]):
  root, warp, lane = wp.tid()
  root_treeid = root_tree[root]
  if root_treeid >= 0 and tree_awake[0, root_treeid] == 0:
    return
  for level in range(level_offsets[root], level_offsets[root + 1]):
    for slot in range(group_offsets[level] + warp, group_offsets[level + 1], 8):
      g = groups[slot]
      gs = gptr[g]
      ge = gptr[g + 1]
      tree = body_treeid[body[gs]]
      if tree < 0 or tree_awake[0, tree] != 0:
        _body_group_fused(gs, ge, body, dcnt, dadr, cptr, cidx, actptr, actid, s, cin, diag, arm, acts, moment,
                          moment_nnz, moment_adr, mass_pairs, bar, outk, outf, il, sp, dinv, bad)
    _body_level_barrier()


@cache_kernel
def _body_level(enable_sleep: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(offset: int, gptr: wp.array[int], body: wp.array[int], body_treeid: wp.array[int],
             tree_awake: wp.array2d[int], dcnt: wp.array[int], dadr: wp.array[int],
             cptr: wp.array[int], cidx: wp.array[int], actptr: wp.array[int], actid: wp.array[int],
             s: wp.array2d[wp.spatial_vector], cin: wp.array2d[vec10], diag: wp.array2d[float],
             arm: wp.array[wp.float64], acts: wp.array2d[float], moment: wp.array2d[float],
             moment_nnz: wp.array2d[int], moment_adr: wp.array2d[int], mass_pairs: wp.array[int],
             bar: wp.array[wp.float64], outk: wp.array[wp.float64],
             outf: wp.array[wp.float64], il: wp.array[wp.float64], sp: wp.array[wp.float64],
             dinv: wp.array2d[wp.float64], bad: wp.array[int]):
    group, lane = wp.tid()
    g = offset + group
    gs = gptr[g]
    ge = gptr[g + 1]
    if wp.static(enable_sleep):
      tree = body_treeid[body[gs]]
      if tree >= 0 and tree_awake[0, tree] == 0:
        return
    _body_group(gs, ge, body, dcnt, dadr, cptr, cidx, actptr, actid, s, cin, diag, arm, acts, moment, moment_nnz,
                moment_adr, mass_pairs, bar, outk, outf, il, sp, dinv, bad)
  return kernel


@cache_kernel
def _initial_prefix(enable_sleep: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(body_treeid: wp.array[int], tree_awake: wp.array2d[int],
             f: wp.array[wp.float64], p: wp.array[wp.float64]):
    b, r, c = wp.tid()
    if wp.static(enable_sleep):
      tree = body_treeid[b]
      if tree >= 0 and tree_awake[0, tree] == 0:
        return
    p[(b * 6 + r) * 6 + c] = f[(b * 6 + r) * 6 + c]
  return kernel


@cache_kernel
def _jump(enable_sleep: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(level: int, nb: int, body_treeid: wp.array[int], tree_awake: wp.array2d[int],
             up: wp.array[int], p: wp.array[wp.float64]):
    b, r, c = wp.tid()
    if wp.static(enable_sleep):
      tree = body_treeid[b]
      if tree >= 0 and tree_awake[0, tree] == 0:
        return
    a = up[(level - 1) * nb + b]
    v = wp.float64(0.0)
    if a < 0:
      v = p[((level - 1) * nb * 6 + b * 6 + r) * 6 + c]
    else:
      for j in range(6):
        v += p[((level - 1) * nb * 6 + b * 6 + r) * 6 + j] * p[((level - 1) * nb * 6 + a * 6 + j) * 6 + c]
    p[((level * nb + b) * 6 + r) * 6 + c] = v
  return kernel


_vec6d = wp.types.vector(length=6, dtype=wp.float64)
_vec32i = wp.types.vector(length=32, dtype=wp.int32)


@cache_kernel
def _base_inverse(enable_sleep: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(nb: int, logn: int, dof_treeid: wp.array[int], tree_awake: wp.array2d[int],
             rows: wp.array[int], cols: wp.array[int], body: wp.array[int],
             adr: wp.array[int], parents: wp.array[int], depth: wp.array[int], up: wp.array[int],
             prefix: wp.array[wp.float64], kmat: wp.array[wp.float64], linv: wp.array[wp.float64],
             sp: wp.array[wp.float64], inverse: wp.array2d[wp.float64]):
    a = wp.tid()
    i, j = rows[a], cols[a]
    if wp.static(enable_sleep):
      if tree_awake[0, dof_treeid[i]] == 0:
        return
    bi, bj = body[i], body[j]
    li, lj = i - adr[bi], j - adr[bj]
    if bi == bj:
      inverse[0, a] = linv[(bi * 6 + li) * 6 + lj]
    else:
      v = _vec6d()
      for r in range(6):
        v[r] = sp[(bj * 6 + r) * 6 + lj]
      pos = _vec32i()
      current = parents[bi]
      distance = depth[current] - depth[bj]
      for bit in range(logn):
        if (distance & (1 << bit)) != 0:
          pos[bit] = current
          current = up[bit * nb + current]
      for z in range(logn):
        bit = logn - 1 - z
        if (distance & (1 << bit)) != 0:
          q = _vec6d()
          for r in range(6):
            for c in range(6):
              q[r] += prefix[((bit * nb + pos[bit]) * 6 + r) * 6 + c] * v[c]
          v = q
      value = wp.float64(0.0)
      for r in range(6):
        value -= kmat[(bi * 6 + li) * 6 + r] * v[r]
      inverse[0, a] = value
  return kernel


@wp.kernel
def _jacobian(rank: int, enable_sleep: bool, dof_treeid: wp.array[int], tree_awake: wp.array2d[int],
              mapping: wp.array[int], kind: wp.array[int], source: wp.array[int],
              multiplier: wp.array[int], ten_j: wp.array2d[float], ts: wp.array2d[float], arm: wp.array[wp.float64],
              acts: wp.array2d[float], moment: wp.array2d[float], moment_nnz: wp.array2d[int],
              moment_adr: wp.array2d[int], moment_col: wp.array2d[int], jac: wp.array2d[wp.float64],
              scale: wp.array[wp.float64]):
  i, t = wp.tid()
  p = mapping[i * rank + t]
  value = wp.float64(0.0)
  a = source[t]
  if not (enable_sleep and tree_awake[0, dof_treeid[i]] == 0):
    if p >= 0:
      value = wp.float64(ten_j[0, p])
    elif p == -2:
      for k in range(moment_adr[0, a], moment_adr[0, a] + moment_nnz[0, a]):
        if moment_col[0, k] == i:
          value = wp.float64(moment[0, k])
  jac[i, t] = value
  if i == 0:
    if kind[t] == 0:
      scale[t] = wp.float64(ts[0, a])
    elif kind[t] == 1:
      scale[t] = wp.float64(multiplier[t]) * arm[a]
    else:
      scale[t] = wp.float64(acts[0, a])


@wp.kernel
def _transform(transform_i: wp.array[int], transform_t: wp.array[int], transform_ptr: wp.array[int],
               transform_inv: wp.array[int], transform_dof: wp.array[int],
               inverse: wp.array2d[wp.float64], jac: wp.array2d[wp.float64], out: wp.array2d[wp.float64]):
  idx = wp.tid()
  i = transform_i[idx]
  t = transform_t[idx]
  v = wp.float64(0.0)
  for q in range(transform_ptr[idx], transform_ptr[idx + 1]):
    v += inverse[0, transform_inv[q]] * jac[transform_dof[q], t]
  out[i, t] = v


@wp.kernel
def _suffix_init(active: wp.array[int], z: wp.array2d[wp.float64], dinv: wp.array2d[wp.float64],
                 out: wp.array3d[wp.float64]):
  i, r, c = wp.tid()
  k = active[i]
  out[i, r, c] = dinv[0, k] * z[k, r] * z[k, c]


@wp.kernel
def _suffix_scan(stride: int, count: int, src: wp.array3d[wp.float64], dst: wp.array3d[wp.float64]):
  i, r, c = wp.tid()
  v = src[i, r, c]
  if i + stride < count:
    v += src[i + stride, r, c]
  dst[i, r, c] = v


@wp.kernel(enable_backward=False)
def _select_rank_updates(
  active: wp.array[int], dof_treeid: wp.array[int], tree_awake: wp.array2d[int], needed: wp.array[int],
):
  _, lane = wp.tid()
  any_awake = int(0)
  for row in range(lane, active.shape[0], wp.block_dim()):
    if tree_awake[0, dof_treeid[active[row]]] != 0:
      any_awake = 1
      break
  count = wp.tile_max(wp.tile(any_awake))[0]
  if lane == 0:
    needed[0] = count


@wp.func
def _copy_sleeping_rank_diagonal(
  row: int, index: int, base: wp.array2d[wp.float64], diag: wp.array2d[wp.float64], bad: wp.array[int],
):
  value = base[0, index]
  valid = value > wp.float64(0.0) and wp.isfinite(value)
  diag[0, index] = value if valid else wp.float64(1.0)
  bad[row] = int(not valid)


@wp.kernel(enable_backward=False)
def _finish_sleeping_rank_diagonals(
  active: wp.array[int], base: wp.array2d[wp.float64], diag: wp.array2d[wp.float64], bad: wp.array[int],
):
  row = wp.tid()
  _copy_sleeping_rank_diagonal(row, active[row], base, diag, bad)


@cache_kernel
def _rank_solve(rank: int, enable_sleep: bool):
  # The shared array's size is specialized to the model's actual rank; each active
  # row only solves its exact connected component C(row) in the suffix coupling graph.
  snippet = f'''
#if defined(__CUDA_ARCH__)
 constexpr int R={rank};
 __shared__ double M[R*R], rhs[R], fac[R], answer[R];
 __shared__ int cols[R];
 __shared__ int failure;
 int lane=threadIdx.x;
 int index=((const int*)active.data)[row];
 const int* rptr=(const int*)rank_ptr.data;
 const int* rcol=(const int*)rank_cols.data;
 const double *z=(const double*)Z.data, *s=(const double*)sums.data, *d=(const double*)base.data;
 const double *sc=(const double*)scale.data;
 double *co=(double*)coeff.data, *dd=(double*)outdiag.data; int* errors=(int*)bad.data;
 int bstart=rptr[row], bend=rptr[row+1], K=bend-bstart;
 if(K==1) {{
   if(lane==0) {{
     int c0=rcol[bstart];
     double q=(row+1<na) ? s[((row+1)*R+c0)*R+c0] : 0.0;
     double m00=1.0+sc[c0]*q;
     double rhs0=sc[c0]*z[index*R+c0];
     int fail=0;
     if(!(fabs(m00)>0.0) || !isfinite(m00)) {{fail=1; m00=1.0;}}
     double a0=rhs0/m00;
     if(!isfinite(a0)) {{fail=1; a0=0.0;}}
     double v=z[index*R+c0]*a0;
     double denom=1.0+d[index]*v;
     double inv_d=(denom>0.0 && isfinite(denom)) ? (d[index]/denom) : 0.0;
     if(!(inv_d>0.0) || !isfinite(inv_d)) {{fail=1; inv_d=(d[index]>0.0 && isfinite(d[index])) ? d[index] : 1.0;}}
     dd[index]=inv_d; errors[row]=fail; co[row*R+c0]=a0;
   }}
   return;
 }}
 for(int r=lane;r<K;r+=32) cols[r]=rcol[bstart+r];
 __syncwarp();
 for(int a=lane;a<K*K;a+=32) {{
   int r=a/K,c=a%K; int cr=cols[r], cc=cols[c];
   double q=(row+1<na) ? s[((row+1)*R+cr)*R+cc] : 0.0;
   M[a]=(r==c?1.0:0.0)+sc[cr]*q;
 }}
 for(int r=lane;r<K;r+=32) rhs[r]=sc[cols[r]]*z[index*R+cols[r]];
 if(lane==0)failure=0;
 __syncwarp();
 for(int k=0;k<K;++k) {{
   if(lane==0) {{
     int pivot=k;double best=fabs(M[k*K+k]);
     for(int r=k+1;r<K;++r){{double v=fabs(M[r*K+k]);if(v>best){{best=v;pivot=r;}}}}
     if(pivot!=k) {{for(int c=k;c<K;++c){{double x=M[k*K+c];M[k*K+c]=M[pivot*K+c];M[pivot*K+c]=x;}}
       double x=rhs[k];rhs[k]=rhs[pivot];rhs[pivot]=x;}}
     if(!(best>0.0) || !isfinite(best)) {{failure=1; M[k*K+k]=1.0;}}
   }}
   __syncwarp();
   for(int r=lane;r<K;r+=32)if(r>k)fac[r]=M[r*K+k]/M[k*K+k];
   __syncwarp();
   for(int a=lane;a<K*K;a+=32){{int r=a/K,c=a%K;if(r>k && c>k)M[a]-=fac[r]*M[k*K+c];}}
   for(int r=lane;r<K;r+=32)if(r>k)rhs[r]-=fac[r]*rhs[k];
   __syncwarp();
 }}
 if(lane==0){{
   for(int r=K-1;r>=0;--r){{
     double v=rhs[r];for(int c=r+1;c<K;++c)v-=M[r*K+c]*answer[c];
     double piv=M[r*K+r];
     if(!(fabs(piv)>0.0) || !isfinite(piv)){{failure=1;answer[r]=0.0;}}
     else {{double a_r=v/piv; if(!isfinite(a_r)){{failure=1;a_r=0.0;}} answer[r]=a_r;}}
   }}
   double v=0.0;for(int r=0;r<K;++r)v+=z[index*R+cols[r]]*answer[r];
   double denom=1.0+d[index]*v;
   double inv_d=(denom>0.0 && isfinite(denom)) ? (d[index]/denom) : 0.0;
   if(!(inv_d>0.0) || !isfinite(inv_d)){{failure=1;inv_d=(d[index]>0.0 && isfinite(d[index])) ? d[index] : 1.0;}}
   dd[index]=inv_d;errors[row]=failure;
 }}
 __syncwarp();
 for(int r=lane;r<K;r+=32)co[row*R+cols[r]]=answer[r];
 __syncwarp();
#endif
'''
  @wp.func_native(snippet=snippet)
  def solve(row: int, na: int, active: wp.array[int], rank_ptr: wp.array[int], rank_cols: wp.array[int],
            Z: wp.array2d[wp.float64], sums: wp.array3d[wp.float64],
            base: wp.array2d[wp.float64], scale: wp.array[wp.float64], coeff: wp.array2d[wp.float64],
            outdiag: wp.array2d[wp.float64], bad: wp.array[int]):
    ...

  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    na: int,
    active: wp.array[int],
    rank_ptr: wp.array[int],
    rank_cols: wp.array[int],
    Z: wp.array2d[wp.float64],
    sums: wp.array3d[wp.float64],
    base: wp.array2d[wp.float64],
    scale: wp.array[wp.float64],
    dof_treeid: wp.array[int],
    tree_awake: wp.array2d[int],
    coeff: wp.array2d[wp.float64],
    outdiag: wp.array2d[wp.float64],
    bad: wp.array[int],
  ):
    row, lane = wp.tid()
    if wp.static(enable_sleep):
      index = active[row]
      tree = dof_treeid[index]
      if tree >= 0 and tree_awake[0, tree] == 0:
        # _jacobian zeroes sleeping rows.  Their transformed vector and all
        # rank coefficients are therefore zero, even across tendon couplings.
        # Clear old coefficients so an awake->sleep transition cannot reuse them.
        for col in range(lane, rank, 32):
          coeff[row, col] = wp.float64(0.0)
        if lane == 0:
          _copy_sleeping_rank_diagonal(row, index, base, outdiag, bad)
        return
    solve(row, na, active, rank_ptr, rank_cols, Z, sums, base, scale, coeff, outdiag, bad)

  return kernel


@wp.kernel
def _row_prefix(enable_sleep: bool, dof_treeid: wp.array[int], tree_awake: wp.array2d[int],
                rowadr: wp.array[int], rownnz: wp.array[int], cols: wp.array[int], base: wp.array2d[wp.float64],
                dinv: wp.array2d[wp.float64], z: wp.array2d[wp.float64], ptr: wp.array[int],
                selected: wp.array[int], ecols: wp.array[int], out: wp.array2d[wp.float64]):
  row, t = wp.tid()
  if enable_sleep and tree_awake[0, dof_treeid[row]] == 0:
    return
  p = rowadr[row] + rownnz[row] - 1
  lo = rowadr[row]
  v = wp.float64(0.0)
  for q in range(ptr[row + 1] - 1, ptr[row] - 1, -1):
    j = ecols[selected[q]]
    while p >= lo and cols[p] > j:
      k = cols[p]
      v += base[0, p] * dinv[0, k] * z[k, t]
      p -= 1
    out[q, t] = v


@cache_kernel
def _copy_diagonal(enable_sleep: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(dof_treeid: wp.array[int], tree_awake: wp.array2d[int],
             src: wp.array2d[wp.float64], dst: wp.array2d[wp.float64]):
    i = wp.tid()
    if wp.static(enable_sleep):
      if tree_awake[0, dof_treeid[i]] == 0:
        return
    dst[0, i] = src[0, i]
  return kernel


@cache_kernel
def _inverse_init(enable_sleep: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(dof_treeid: wp.array[int], tree_awake: wp.array2d[int], efm_row: wp.array[int],
             mapping: wp.array[int], base: wp.array2d[wp.float64], out: wp.array2d[wp.float64]):
    i = wp.tid()
    if wp.static(enable_sleep):
      if tree_awake[0, dof_treeid[efm_row[i]]] == 0:
        return
    j = mapping[i]
    out[0, i] = base[0, j] if j >= 0 else wp.float64(0.0)
  return kernel


@wp.kernel
def _inverse_correct(rank: int, enable_sleep: bool, dof_treeid: wp.array[int], tree_awake: wp.array2d[int],
                     efm_row: wp.array[int], selected: wp.array[int], ecols: wp.array[int],
                     active_index: wp.array[int], sums: wp.array2d[wp.float64], coeff: wp.array2d[wp.float64],
                     out: wp.array2d[wp.float64]):
  q = wp.tid()
  a = selected[q]
  if enable_sleep and tree_awake[0, dof_treeid[efm_row[a]]] == 0:
    return
  j = active_index[ecols[a]]
  v = wp.float64(0.0)
  for t in range(rank):
    v += sums[q, t] * coeff[j, t]
  out[0, a] -= v


@cache_kernel
def _factor_diagonal(enable_sleep: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(dof_treeid: wp.array[int], tree_awake: wp.array2d[int],
             rowadr: wp.array[int], rownnz: wp.array[int], diag: wp.array2d[wp.float64],
             factor: wp.array2d[wp.float64]):
    i = wp.tid()
    if wp.static(enable_sleep):
      if tree_awake[0, dof_treeid[i]] == 0:
        return
    factor[0, rowadr[i] + rownnz[i] - 1] = wp.float64(1.0) / diag[0, i]
  return kernel


@cache_kernel
def _report_pivot_errors(warn_overflow: int):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    nbody: int,
    active_count: int,
    bad_body: wp.array[int],
    bad_rank: wp.array[int],
    overflow: wp.array[int],
  ):
    i = wp.tid()
    body_bad = 0
    if i < nbody:
      body_bad = int(bad_body[i] != 0)
    rank_bad = 0
    if i < active_count:
      rank_bad = int(bad_rank[i] != 0)
    if body_bad != 0 or rank_bad != 0:
      prev = wp.atomic_or(overflow, 0, wp.static(int(OverflowType.NEWTON_REFINEMENT)))
      if wp.static(bool(warn_overflow & OverflowType.NEWTON_REFINEMENT)):
        if (prev & wp.static(int(OverflowType.NEWTON_REFINEMENT))) == 0:
          wp.printf(
            "TreeMass factorization failed (bad_body=%d, bad_rank=%d at idx=%d). "
            "To disable the print warning: m.opt.warn_overflow &= ~mjw.OverflowType.NEWTON_REFINEMENT (or = 0 for all)\n",
            body_bad,
            rank_bad,
            i,
          )

  return kernel


def factor_from_inverse(m, d, factor, diag):
  """Reconstruct the sparse triangular factor from ``d.efm_inverse64`` and ``diag``."""
  enable_sleep = bool(m.opt.enableflags & EnableBit.SLEEP)
  offsets = m.efm_inverse_offsets_host
  inv_build_k = mass64._inverse_build(enable_sleep)
  for start, end in zip(offsets[:-1], offsets[1:]):
    wp.launch_tiled(inv_build_k, dim=end - start, inputs=[start, m.efm_inverse_groups, m.dof_treeid, d.tree_awake,
                    m.efm_qH_rowadr, m.efm_qH_rownnz, m.efm_qH_colind, d.efm_inverse64], outputs=[factor], block_dim=128)
  wp.launch(_factor_diagonal(enable_sleep), dim=m.nv,
            inputs=[m.dof_treeid, d.tree_awake, m.efm_qH_rowadr, m.efm_qH_rownnz, diag], outputs=[factor])


def factor(m, d, factor, diag, build_factor: bool = True):
  """Construct the coupled factor and its inverse in the production CSR order."""
  w = d._tree_mass_workspace
  enable_sleep = bool(m.opt.enableflags & EnableBit.SLEEP)

  def _factor_body():
    wp.launch(
      _armatures, dim=max(m.nv, m.ntendon),
      inputs=[m.jnt_actuatorid, m.dof_jntid, m.dof_armature, m.tendon_actuatorid, m.tendon_armature,
              m.actuator_trntype, m.actuator_trnid, m.actuator_armature, m.actuator_gear, w.tendon_has_armature],
      outputs=[w.joint_armature, w.tendon_armature, w.bad_body],
    )
    body_inputs = [
      w.group_ptr, w.group_body, m.body_treeid, d.tree_awake, m.body_dofnum, m.body_dofadr,
      w.child_ptr, w.child, w.actuator_ptr, w.actuator_id, d.cdof, d.cinert, d.efm_diag, w.joint_armature,
      d.efm_as, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, w.local_mass_pairs,
    ]
    body_outputs = [w.bar, w.gain, w.transition, w.local_inverse, w.projected, w.diagonal, w.bad_body]

    def _fused_levels():
      wp.launch(
        _body_levels_fused,
        dim=(w.root_tree.size, 8, 32),
        inputs=[w.root_tree, w.root_level_offsets, w.root_group_offsets, w.root_groups, *body_inputs],
        outputs=body_outputs,
        block_dim=256,
      )

    def _individual_levels():
      body_level_k = _body_level(enable_sleep)
      for start, count in w.levels:
        wp.launch(body_level_k, dim=(count, 32), inputs=[start, *body_inputs], outputs=body_outputs, block_dim=32)

    if enable_sleep and m.opt.graph_conditional:
      wp.launch(_select_fused_body_levels, dim=1, inputs=[d.nbody_awake], outputs=[w.few_awake])
      wp.capture_if(w.few_awake, on_true=_fused_levels, on_false=_individual_levels)
    else:
      _individual_levels()
    wp.launch(_initial_prefix(enable_sleep), dim=(m.nbody, 6, 6),
              inputs=[m.body_treeid, d.tree_awake, w.transition], outputs=[w.prefix])
    jump_k = _jump(enable_sleep)
    for level in range(1, w.log_depth):
      wp.launch(jump_k, dim=(m.nbody, 6, 6),
                inputs=[level, m.nbody, m.body_treeid, d.tree_awake, w.up], outputs=[w.prefix])
    wp.launch(_base_inverse(enable_sleep), dim=w.base_inverse.shape[1],
              inputs=[m.nbody, w.log_depth, m.dof_treeid, d.tree_awake, w.m_row, m.M_colind,
                      m.dof_bodyid, m.body_dofadr, m.body_parentid, w.depth, w.up, w.prefix, w.gain,
                      w.local_inverse, w.projected], outputs=[w.base_inverse])
    wp.launch(_copy_diagonal(enable_sleep), dim=m.nv,
              inputs=[m.dof_treeid, d.tree_awake, w.diagonal], outputs=[diag])
    wp.launch(_inverse_init(enable_sleep), dim=d.efm_inverse64.shape[1],
              inputs=[m.dof_treeid, d.tree_awake, w.efm_row, w.inverse_map, w.base_inverse], outputs=[d.efm_inverse64])

    def _apply_rank_updates():
      wp.launch(_jacobian, dim=(m.nv, w.rank), inputs=[w.rank, enable_sleep, m.dof_treeid, d.tree_awake,
                w.jac_map, w.source_kind, w.source_id, w.source_scale,
                d.ten_J, d.efm_ts, w.tendon_armature, d.efm_as, d.actuator_moment, d.moment_rownnz,
                d.moment_rowadr, d.moment_colind], outputs=[w.jac, w.scale])
      if w.transform_count > 0:
        wp.launch(_transform, dim=w.transform_count,
                  inputs=[w.transform_i, w.transform_t, w.transform_ptr, w.transform_inv, w.transform_dof,
                          w.base_inverse, w.jac],
                  outputs=[w.transformed])
      shape = (w.active_count, w.rank, w.rank)
      wp.launch(_suffix_init, dim=shape, inputs=[w.active, w.transformed, w.diagonal], outputs=[w.sums0])
      source, target, stride = w.sums0, w.sums1, 1
      while stride < w.active_count:
        wp.launch(_suffix_scan, dim=shape, inputs=[stride, w.active_count, source], outputs=[target])
        source, target = target, source
        stride *= 2
      wp.launch(
        _rank_solve(w.rank, enable_sleep),
        dim=(w.active_count, 32),
        inputs=[
          w.active_count,
          w.active,
          w.rank_cols_ptr,
          w.rank_cols,
          w.transformed,
          source,
          w.diagonal,
          w.scale,
          m.dof_treeid,
          d.tree_awake,
        ],
        outputs=[w.coefficients, diag, w.bad_rank],
        block_dim=32,
      )
      if w.correction_count > 0:
        wp.launch(_row_prefix, dim=(m.nv, w.rank), inputs=[enable_sleep, m.dof_treeid, d.tree_awake,
                  m.M_rowadr, m.M_rownnz, m.M_colind, w.base_inverse, w.diagonal,
                  w.transformed, w.selected_ptr, w.selected, m.efm_qH_colind], outputs=[w.row_sums])
        wp.launch(_inverse_correct, dim=w.correction_count, inputs=[w.rank, enable_sleep, m.dof_treeid, d.tree_awake,
                  w.efm_row, w.selected, m.efm_qH_colind, w.active_index,
                  w.row_sums, w.coefficients], outputs=[d.efm_inverse64])

    if w.active_count:
      if enable_sleep and m.opt.graph_conditional:
        # Every potential Jacobian source, and its ancestors in the base
        # factor, is in active. If all are asleep the entire rank update is zero.
        # Reuse the body-level predicate after its conditional has consumed it.
        wp.launch_tiled(
          _select_rank_updates, dim=1, inputs=[w.active, m.dof_treeid, d.tree_awake],
          outputs=[w.few_awake], block_dim=128,
        )

        def _check_sleeping_diagonals():
          wp.launch(
            _finish_sleeping_rank_diagonals, dim=w.active_count, inputs=[w.active, w.diagonal],
            outputs=[diag, w.bad_rank],
          )

        wp.capture_if(w.few_awake, on_true=_apply_rank_updates, on_false=_check_sleeping_diagonals)
      else:
        _apply_rank_updates()
    if build_factor:
      factor_from_inverse(m, d, factor, diag)
    wp.launch(
      _report_pivot_errors(int(m.opt.warn_overflow)),
      dim=max(m.nbody, w.active_count),
      inputs=[m.nbody, w.active_count, w.bad_body, w.bad_rank],
      outputs=[d.overflow],
    )

  if enable_sleep and m.opt.graph_conditional:
    wp.capture_if(d.ntree_awake, on_true=_factor_body)
  else:
    _factor_body()

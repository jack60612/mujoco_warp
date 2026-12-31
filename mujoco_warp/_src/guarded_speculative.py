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
# ==============================================================================

"""Guard discrete recontact; only elliptic previews can carry speculative friction."""

import dataclasses

import warp as wp

from mujoco_warp._src import free_tree
from mujoco_warp._src.collision_core import CollisionContext
from mujoco_warp._src.collision_core import speculative_enabled
from mujoco_warp._src.collision_speculative import pair_min_size
from mujoco_warp._src.types import ConeType
from mujoco_warp._src.types import ConstraintState
from mujoco_warp._src.types import ConstraintType
from mujoco_warp._src.types import ContactType
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DisableBit
from mujoco_warp._src.types import EnableBit
from mujoco_warp._src.types import IntegratorType
from mujoco_warp._src.types import Model


def enabled(m: Model) -> bool:
  return (
    m.ngeom > 0
    and m.opt.integrator == IntegratorType.DISCRETE
    and speculative_enabled(m)
    and not m.opt.disableflags & (DisableBit.CONTACT | DisableBit.CONSTRAINT)
  )


@wp.func
def _gravity_travel(world: int, timestep: wp.array[float], gravity: wp.array[wp.vec3]) -> float:
  h = timestep[world % timestep.shape[0]]
  return h * h * wp.length(gravity[world % gravity.shape[0]])


@wp.kernel(enable_backward=False)
def _pad_detection_gap(
  timestep: wp.array[float],
  gravity: wp.array[wp.vec3],
  gap: wp.array2d[float],
  geom_type: wp.array[int],
  geom_aabb: wp.array3d[wp.vec3],
  sweep: wp.array2d[float],
  first_geom: wp.array[int],
  second_geom: wp.array[int],
  is_pair: bool,
  expanded: wp.array2d[float],
):
  w, i = wp.tid()
  aabb_id = w % geom_aabb.shape[0]
  gravity_travel = _gravity_travel(w, timestep, gravity)
  if is_pair:
    g1, g2 = first_geom[i], second_geom[i]
    limit = pair_min_size(geom_type[g1], geom_type[g2], geom_aabb[aabb_id, g1, 1], geom_aabb[aabb_id, g2, 1])
    s1, s2 = sweep[w, g1], sweep[w, g2]
    pad = gravity_travel
    if s1 < limit and s2 < limit:
      pad = wp.max(pad, s1 + s2)
  else:
    size = geom_aabb[aabb_id, i, 1]
    limit = pair_min_size(geom_type[i], geom_type[i], size, size)
    s = sweep[w, i]
    pad = 0.5 * gravity_travel
    if s < limit:
      pad = wp.max(pad, s)
  expanded[w, i] = gap[w % gap.shape[0], i] + pad


def allocate_detection_gaps(m: Model, d: Data, ctx: CollisionContext):
  ctx.spec_geom_gap = wp.empty((d.nworld, m.ngeom), dtype=float, device=d.qpos.device)
  if m.npair:
    ctx.spec_pair_gap = wp.empty((d.nworld, m.npair), dtype=float, device=d.qpos.device)


def detection_model(m: Model, d: Data, ctx: CollisionContext, incremental: bool) -> Model:
  """Override only rigid-collision detection gaps; keep authored material arrays intact."""
  if ctx.spec_geom_gap is None:
    allocate_detection_gaps(m, d, ctx)
  if not incremental:
    # Bound the backwards displacement of any witness in addition to the
    # gravity allowance. Only the narrowphase normal can admit a guard row.
    wp.launch(
      _pad_detection_gap,
      dim=ctx.spec_geom_gap.shape,
      inputs=[
        m.opt.timestep,
        m.opt.gravity,
        m.geom_gap,
        m.geom_type,
        m.geom_aabb,
        ctx.geom_sweep,
        m.pair_geom1,
        m.pair_geom2,
        False,
      ],
      outputs=[ctx.spec_geom_gap],
    )
    if m.npair:
      wp.launch(
        _pad_detection_gap,
        dim=ctx.spec_pair_gap.shape,
        inputs=[
          m.opt.timestep,
          m.opt.gravity,
          m.pair_gap,
          m.geom_type,
          m.geom_aabb,
          ctx.geom_sweep,
          m.pair_geom1,
          m.pair_geom2,
          True,
        ],
        outputs=[ctx.spec_pair_gap],
      )
  return dataclasses.replace(m, geom_gap=ctx.spec_geom_gap, pair_gap=ctx.spec_pair_gap if m.npair else m.pair_gap)


@wp.kernel(enable_backward=False)
def _promote_guarded_rows(
  nacon: wp.array[int],
  timestep: wp.array[float],
  gravity: wp.array[wp.vec3],
  worldid: wp.array[int],
  geom: wp.array[wp.vec2i],
  distance: wp.array[float],
  margin: wp.array[float],
  adhesion: wp.array[float],
  pos: wp.array[wp.vec3],
  frame: wp.array[wp.mat33],
  geom_xpos: wp.array2d[wp.vec3],
  displacement: wp.array2d[wp.vec3],
  rotation: wp.array2d[wp.vec3],
  sweep: wp.array2d[float],
  geom_type: wp.array[int],
  geom_aabb: wp.array3d[wp.vec3],
  has_motion: bool,
  elliptic_friction: bool,
  contact_type: wp.array[int],
  dim: wp.array[int],
):
  c = wp.tid()
  if c >= nacon[0]:
    return
  typ = contact_type[c]
  if not (typ & ContactType.CONSTRAINT) or typ & ContactType.SPECULATIVE or adhesion[c] != 0.0:
    return
  pair = geom[c]
  if pair[0] < 0 or pair[1] < 0:
    return
  gap = distance[c] - margin[c]
  if gap < 0.0:
    return
  # The stock forward sweep has priority. For a separating pair, the
  # end-of-step velocity can also identify a just-opened contact by tracing
  # the witness one step backwards. The normal reference is capped later;
  # keep the material's friction dimensions for load-bearing contacts.
  w = worldid[c]
  if gap > _gravity_travel(w, timestep, gravity):
    if not has_motion:
      return
    g1, g2 = pair[0], pair[1]
    aabb_id = w % geom_aabb.shape[0]
    limit = pair_min_size(geom_type[g1], geom_type[g2], geom_aabb[aabb_id, g1, 1], geom_aabb[aabb_id, g2, 1])
    if sweep[w, g1] >= limit or sweep[w, g2] >= limit:
      return
    point = pos[c]
    u1 = displacement[w, g1] + wp.cross(rotation[w, g1], point - geom_xpos[w, g1])
    u2 = displacement[w, g2] + wp.cross(rotation[w, g2], point - geom_xpos[w, g2])
    if gap > wp.dot(frame[c][0], u2 - u1):
      return
  contact_type[c] = typ | ContactType.SPECULATIVE | ContactType.ACCELERATION_PREVIEW
  if not elliptic_friction:
    dim[c] = 1


@wp.kernel(enable_backward=False)
def _cap_reference(
  nacon: wp.array[int],
  timestep: wp.array[float],
  worldid: wp.array[int],
  dist: wp.array[float],
  margin: wp.array[float],
  ctype: wp.array[int],
  address: wp.array2d[int],
  Jqvel: wp.array2d[float],
  geom: wp.array[wp.vec2i],
  frame: wp.array[wp.mat33],
  geom_bodyid: wp.array[int],
  body_rootid: wp.array[int],
  body_treeid: wp.array[int],
  gravity: wp.array[wp.vec3],
  roots: wp.array[wp.vec4i],
  rigid: wp.array[wp.vec4i],
  attachments: wp.array[int],
  tree_awake: wp.array2d[int],
  eq_active: wp.array2d[bool],
  leader: wp.array2d[int],
  enable_sleep: bool,
  enable_attachments: bool,
  enable_components: bool,
  dim: wp.array[int],
  aref: wp.array2d[float],
  closing_limit: wp.array[float],
  needs_free_acceleration: wp.array[int],
):
  c = wp.tid()
  if c >= nacon[0] or not (ctype[c] & ContactType.ACCELERATION_PREVIEW):
    return
  row = address[c, 0]
  if row < 0:
    return
  world = worldid[c]
  h = timestep[world % timestep.shape[0]]
  gap = dist[c] - margin[c]
  # Only the cold, still-separated row is guarded. At signed gap zero the
  # next state uses the regular solver and its authored tangential rows.
  if gap >= 0.0:
    end_gap_limit = -(gap + h * Jqvel[world, row]) / (h * h)
    if gravity.shape[0] and (roots.shape[0] or enable_components):
      pair = geom[c]
      root1 = body_rootid[geom_bodyid[pair[0]]]
      root2 = body_rootid[geom_bodyid[pair[1]]]
      if root1 != root2:
        a = free_tree.has_projected_drift(
          world,
          root1,
          roots,
          rigid,
          attachments,
          body_treeid,
          tree_awake,
          eq_active,
          leader,
          enable_sleep,
          enable_attachments,
          enable_components,
        )
        b = free_tree.has_projected_drift(
          world,
          root2,
          roots,
          rigid,
          attachments,
          body_treeid,
          tree_awake,
          eq_active,
          leader,
          enable_sleep,
          enable_attachments,
          enable_components,
        )
        if a != b:
          # The position projection subtracts h²*g/2 from each projected
          # component's drift. Apply the relative correction at this witness.
          g = gravity[world % gravity.shape[0]]
          end_gap_limit += 0.5 * float(int(b) - int(a)) * wp.dot(g, frame[c][0])
    aref[world, row] = wp.min(aref[world, row], end_gap_limit)
    if dim[c] > 1:
      closing_limit[c] = end_gap_limit
      wp.atomic_max(needs_free_acceleration, world, 1)


@wp.kernel(enable_backward=False)
def _mask_unused_worlds(needs_free_acceleration: wp.array[int], skip: wp.array[bool]):
  w = wp.tid()
  skip[w] = needs_free_acceleration[w] == 0


@wp.kernel(enable_backward=False)
def _gate_friction(
  nacon: wp.array[int],
  kind: wp.array[int],
  worldid: wp.array[int],
  closing_limit: wp.array[float],
  acceleration: wp.array2d[float],
  sparse: bool,
  dim: wp.array[int],
  address: wp.array2d[int],
  rownnz: wp.array2d[int],
  rowadr: wp.array2d[int],
  colind: wp.array3d[int],
  jac: wp.array3d[float],
  jvel: wp.array2d[float],
  vel: wp.array2d[float],
  aref: wp.array2d[float],
  rowtype: wp.array2d[int],
  state: wp.array2d[int],
  force: wp.array2d[float],
):
  c = wp.tid()
  if c >= nacon[0] or not (kind[c] & ContactType.ACCELERATION_PREVIEW) or dim[c] <= 1:
    return
  normal = address[c, 0]
  if normal < 0:
    return
  w = worldid[c]
  normal_acceleration = float(0.0)
  if sparse:
    start = rowadr[w, normal]
    for element in range(start, start + rownnz[w, normal]):
      normal_acceleration += jac[w, 0, element] * acceleration[w, colind[w, 0, element]]
  else:
    for dof in range(acceleration.shape[1]):
      normal_acceleration += jac[w, normal, dof] * acceleration[w, dof]
  if normal_acceleration <= closing_limit[c]:
    return

  # A separating preview must not buy a normal force to obtain friction.
  # Leave the allocated slots inert; the original normal row keeps its law.
  rowtype[w, normal] = int(ConstraintType.CONTACT_FRICTIONLESS)
  for j in range(1, dim[c]):
    row = address[c, j]
    if row >= 0:
      if sparse:
        rownnz[w, row] = 0
      else:
        for dof in range(jac.shape[2]):
          jac[w, row, dof] = 0.0
      jvel[w, row] = 0.0
      vel[w, row] = 0.0
      aref[w, row] = 0.0
      rowtype[w, row] = int(ConstraintType.CONTACT_FRICTIONLESS)
      state[w, row] = int(ConstraintState.SATISFIED)
      force[w, row] = 0.0
      address[c, j] = -1
  dim[c] = 1


@dataclasses.dataclass
class _FrictionWorkspace:
  limit: wp.array
  needed: wp.array
  skip: wp.array


def _friction_workspace(d: Data) -> _FrictionWorkspace:
  ws = getattr(d, "_guard_friction", None)
  if ws is None:
    device = d.qpos.device
    ws = _FrictionWorkspace(
      wp.empty(d.naconmax, dtype=float, device=device),
      wp.empty(d.nworld, dtype=int, device=device),
      wp.empty(d.nworld, dtype=bool, device=device),
    )
    d._guard_friction = ws
  return ws


def skip_free_acceleration(m: Model, d: Data) -> wp.array | None:
  if not (enabled(m) and d.naconmax and m.opt.cone == ConeType.ELLIPTIC and m.nmaxcondim > 1):
    return None
  ws = _friction_workspace(d)
  wp.launch(_mask_unused_worlds, dim=d.nworld, inputs=[ws.needed], outputs=[ws.skip])
  return ws.skip


def gate_friction(m: Model, d: Data):
  if not (enabled(m) and d.naconmax and m.opt.cone == ConeType.ELLIPTIC and m.nmaxcondim > 1):
    return
  wp.launch(
    _gate_friction,
    dim=d.naconmax,
    inputs=[
      d.nacon,
      d.contact.type,
      d.contact.worldid,
      _friction_workspace(d).limit,
      d.qacc_smooth,
      m.is_sparse,
    ],
    outputs=[
      d.contact.dim,
      d.contact.efc_address,
      d.efc.J_rownnz,
      d.efc.J_rowadr,
      d.efc.J_colind,
      d.efc.J,
      d.efc.Jqvel,
      d.efc.vel,
      d.efc.aref,
      d.efc.type,
      d.efc.state,
      d.efc.force,
    ],
  )


def promote(m: Model, d: Data, ctx: CollisionContext | None, elliptic_friction: bool):
  has_motion = ctx is not None and ctx.geom_dx is not None
  wp.launch(
    _promote_guarded_rows,
    dim=d.naconmax,
    inputs=[
      d.nacon,
      m.opt.timestep,
      m.opt.gravity,
      d.contact.worldid,
      d.contact.geom,
      d.contact.dist,
      d.contact.includemargin,
      d.contact.adhesion,
      d.contact.pos,
      d.contact.frame,
      d.geom_xpos,
      ctx.geom_dx if has_motion else d.geom_xpos,
      ctx.geom_dw if has_motion else d.geom_xpos,
      ctx.geom_sweep if has_motion else m.geom_gap,
      m.geom_type,
      m.geom_aabb,
      has_motion,
      elliptic_friction and m.opt.cone == ConeType.ELLIPTIC,
    ],
    outputs=[d.contact.type, d.contact.dim],
  )


def cap(m: Model, d: Data):
  ws = d._free_tree_workspace
  friction = _friction_workspace(d)
  friction.needed.zero_()
  enable_equalities = not (m.opt.disableflags & DisableBit.EQUALITY)
  enable_gravity = not (m.opt.disableflags & DisableBit.GRAVITY)
  enable_components = bool(enable_gravity and m.free_component_edges.size and enable_equalities)
  if enable_components:
    free_tree.classify_components(m, d)
  wp.launch(
    _cap_reference,
    dim=d.naconmax,
    inputs=[
      d.nacon,
      m.opt.timestep,
      d.contact.worldid,
      d.contact.dist,
      d.contact.includemargin,
      d.contact.type,
      d.contact.efc_address,
      d.efc.Jqvel,
      d.contact.geom,
      d.contact.frame,
      m.geom_bodyid,
      m.body_rootid,
      m.body_treeid,
      m.opt.gravity if enable_gravity else None,
      m.free_articulated_roots,
      m.free_connected_rigid_roots,
      m.free_articulated_attachments,
      d.tree_awake,
      d.eq_active,
      ws.leader if enable_components else None,
      bool(m.opt.enableflags & EnableBit.SLEEP),
      bool(m.free_articulated_attachments.size and enable_equalities),
      enable_components,
      d.contact.dim,
    ],
    outputs=[d.efc.aref, friction.limit, friction.needed],
  )

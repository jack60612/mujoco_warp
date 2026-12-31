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

import mujoco
import warp as wp

from mujoco_warp._src import math
from mujoco_warp._src.collision_core import CollisionContext
from mujoco_warp._src.collision_core import speculative_enabled
from mujoco_warp._src.collision_speculative import pair_min_size
from mujoco_warp._src.types import ConeType
from mujoco_warp._src.types import ConstraintState
from mujoco_warp._src.types import ConstraintType
from mujoco_warp._src.types import ContactType
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DisableBit
from mujoco_warp._src.types import IntegratorType
from mujoco_warp._src.types import Model


def enabled(m: Model) -> bool:
  return (
    m.ngeom > 0
    and m.opt.run_collision_detection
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
  saved_dim: wp.array[int],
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
  if saved_dim:
    saved_dim[c] = 0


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
  aref: wp.array2d[float],
  reference: wp.array[wp.vec2],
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
    reference[c] = wp.vec2(aref[world, row], gap)
    wp.atomic_max(needs_free_acceleration, world, 1)
    end_gap_limit = -(gap + h * Jqvel[world, row]) / (h * h)
    aref[world, row] = wp.min(aref[world, row], end_gap_limit)


@wp.kernel(enable_backward=False)
def _mask_unused_worlds(needs_free_acceleration: wp.array[int], skip: wp.array[bool]):
  w = wp.tid()
  skip[w] = needs_free_acceleration[w] == 0


@wp.struct
class WitnessMotion:
  timestep: wp.array[float]
  geom: wp.array[wp.vec2i]
  point: wp.array[wp.vec3]
  frame: wp.array[wp.mat33]
  geom_bodyid: wp.array[int]
  xpos: wp.array2d[wp.vec3d]
  xquat: wp.array2d[wp.quat]
  next_xpos: wp.array2d[wp.vec3d]
  next_xquat: wp.array2d[wp.quat]


@wp.func
def _end_gap(p: WitnessMotion, c: int, w: int, gap: float) -> float:
  point = wp.vec3d(p.point[c])
  normal = wp.vec3d(p.frame[c][0])
  result = wp.float64(gap)
  for side in range(2):
    body = p.geom_bodyid[p.geom[c][side]]
    if body == 0:
      continue
    # Exact discrete FK includes the full exponential at every joint, so there
    # is no second-order chain truncation term. This transports the existing
    # witnesses on their old contact normal; it is not another collision query.
    delta = p.next_xpos[w, body] - p.xpos[w, body]
    old_rotation = p.xquat[w, body]
    new_rotation = p.next_xquat[w, body]
    if (
      old_rotation[0] != new_rotation[0]
      or old_rotation[1] != new_rotation[1]
      or old_rotation[2] != new_rotation[2]
      or old_rotation[3] != new_rotation[3]
    ):
      relative = math.mul_quat(new_rotation, math.quat_inv(old_rotation))
      lever = wp.vec3(point - p.xpos[w, body])
      delta += wp.vec3d(math.rot_vec_quat(lever, relative)) - wp.vec3d(lever)
    result += wp.float64(2 * side - 1) * wp.dot(delta, normal)
  return float(result)


@wp.struct
class SavedTangents:
  dim: wp.array[int]
  rows: wp.array2d[wp.vec2i]
  motion: wp.array2d[wp.vec4]
  dense_jac: wp.array3d[float]


@wp.kernel(enable_backward=False)
def _gate_friction(
  nacon: wp.array[int],
  kind: wp.array[int],
  worldid: wp.array[int],
  reference: wp.array[wp.vec2],
  acceleration: wp.array2d[float],
  sparse: bool,
  motion: WitnessMotion,
  saved: SavedTangents,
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
  if c >= nacon[0] or not (kind[c] & ContactType.ACCELERATION_PREVIEW):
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
  h = motion.timestep[w % motion.timestep.shape[0]]
  gap = _end_gap(motion, c, w, reference[c][1])
  aref[w, normal] = wp.min(reference[c][0], normal_acceleration - gap / (h * h))
  if gap < 0.0:
    if not saved.dim or saved.dim[c] <= 1:
      return
    # Acceleration may be evaluated again with a different applied load.
    rowtype[w, normal] = int(ConstraintType.CONTACT_ELLIPTIC)
    # The allocator reserves an entire contiguous cone, and sorting preserves its component order.
    for j in range(1, saved.dim[c]):
      row = normal + j
      address[c, j] = row
      entry = saved.rows[w, row]
      if sparse:
        rownnz[w, row] = entry[0]
      else:
        for dof in range(jac.shape[2]):
          jac[w, row, dof] = saved.dense_jac[w, row, dof]
      value = saved.motion[w, row]
      jvel[w, row] = value[0]
      vel[w, row] = value[1]
      aref[w, row] = value[2]
      force[w, row] = value[3]
      state[w, row] = entry[1]
      rowtype[w, row] = int(ConstraintType.CONTACT_ELLIPTIC)
    dim[c] = saved.dim[c]
    saved.dim[c] = 0
  elif dim[c] > 1:
    # A separating preview must not buy a normal force to obtain friction.
    # Save only demoted rows; the sparse Jacobian data itself is not erased.
    rowtype[w, normal] = int(ConstraintType.CONTACT_FRICTIONLESS)
    saved.dim[c] = dim[c]
    for j in range(1, dim[c]):
      row = normal + j
      saved.rows[w, row] = wp.vec2i(rownnz[w, row] if sparse else 0, state[w, row])
      saved.motion[w, row] = wp.vec4(jvel[w, row], vel[w, row], aref[w, row], force[w, row])
      if sparse:
        rownnz[w, row] = 0
      else:
        for dof in range(jac.shape[2]):
          saved.dense_jac[w, row, dof] = jac[w, row, dof]
          jac[w, row, dof] = 0.0
      jvel[w, row] = 0.0
      vel[w, row] = 0.0
      aref[w, row] = 0.0
      rowtype[w, row] = int(ConstraintType.CONTACT_FRICTIONLESS)
      state[w, row] = int(ConstraintState.SATISFIED)
      force[w, row] = 0.0
      address[c, j] = -1
    dim[c] = 1


class Workspace:
  def __init__(self, d: Data, mjm: mujoco.MjModel):
    device = d.qpos.device
    self.reference = wp.empty(d.naconmax, dtype=wp.vec2, device=device)
    self.needed = wp.zeros(d.nworld, dtype=int, device=device)
    self.skip = wp.empty(d.nworld, dtype=bool, device=device)
    self.qpos = wp.empty_like(d.qpos)
    self.qvel = wp.empty_like(d.qvel)
    self.qacc = wp.empty_like(d.qacc) if mujoco.mjtJoint.mjJNT_FREE in mjm.jnt_type else None
    self.xpos = wp.empty_like(d.xpos64)
    self.xquat = wp.empty_like(d.xquat)
    self.tangents = SavedTangents()
    if d.contact.efc_address.shape[1] > 1 and d.njmax > 1:
      self.tangents.dim = wp.empty(d.naconmax, dtype=int, device=device)
      self.tangents.rows = wp.empty((d.nworld, d.njmax), dtype=wp.vec2i, device=device)
      self.tangents.motion = wp.empty((d.nworld, d.njmax), dtype=wp.vec4, device=device)
      if d.efc.J.shape[1] == d.njmax:
        self.tangents.dense_jac = wp.empty_like(d.efc.J)


def init_workspace(mjm: mujoco.MjModel, d: Data):
  # The runtime integrator can change after make_data or put_data.
  d._guard_friction = Workspace(d, mjm) if mjm.nv and mjm.ngeom and d.naconmax else None


def skip_free_acceleration(m: Model, d: Data) -> wp.array | None:
  ws = d._guard_friction
  if not enabled(m) or ws is None:
    return None
  wp.launch(_mask_unused_worlds, dim=d.nworld, inputs=[ws.needed], outputs=[ws.skip])
  return ws.skip


def gate_friction(m: Model, d: Data, acc: wp.array):
  ws = d._guard_friction
  p = WitnessMotion()
  p.timestep = m.opt.timestep
  p.geom = d.contact.geom
  p.point = d.contact.pos
  p.frame = d.contact.frame
  p.geom_bodyid = m.geom_bodyid
  p.xpos = d.xpos64
  p.xquat = d.xquat
  p.next_xpos = ws.xpos
  p.next_xquat = ws.xquat
  wp.launch(
    _gate_friction,
    dim=d.naconmax,
    inputs=[
      d.nacon,
      d.contact.type,
      d.contact.worldid,
      ws.reference,
      acc,
      m.is_sparse,
      p,
      ws.tangents,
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
    outputs=[d.contact.type, d.contact.dim, d._guard_friction.tangents.dim if d._guard_friction is not None else None],
  )


def cap(m: Model, d: Data):
  friction = d._guard_friction
  if friction is None:
    return
  friction.needed.zero_()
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
    ],
    outputs=[d.efc.aref, friction.reference, friction.needed],
  )

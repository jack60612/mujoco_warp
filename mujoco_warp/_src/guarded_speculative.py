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

"""Prepare discovery-only padding and guard discrete speculative normal rows."""

import dataclasses

import warp as wp

from mujoco_warp._src.collision_core import CollisionContext
from mujoco_warp._src.collision_core import speculative_enabled
from mujoco_warp._src.collision_speculative import pair_min_size
from mujoco_warp._src.types import ContactType
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DisableBit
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
        m.opt.timestep, m.opt.gravity, m.geom_gap, m.geom_type, m.geom_aabb, ctx.geom_sweep, m.pair_geom1,
        m.pair_geom2, False,
      ],
      outputs=[ctx.spec_geom_gap],
    )
    if m.npair:
      wp.launch(
        _pad_detection_gap,
        dim=ctx.spec_pair_gap.shape,
        inputs=[
          m.opt.timestep, m.opt.gravity, m.pair_gap, m.geom_type, m.geom_aabb, ctx.geom_sweep, m.pair_geom1,
          m.pair_geom2, True,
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
  # the witness one step backwards. Keep only the normal of that candidate:
  # the reference cap still lets it exert no force on a noncrossing path.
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
  aref: wp.array2d[float],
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
    aref[world, row] = wp.min(aref[world, row], end_gap_limit)


def promote(m: Model, d: Data, ctx: CollisionContext | None):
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
    ],
    outputs=[d.contact.type, d.contact.dim],
  )


def cap(m: Model, d: Data):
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
    outputs=[d.efc.aref],
  )

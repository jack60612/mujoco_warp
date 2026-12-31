# Copyright 2026 The MuJoCo Warp Authors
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

"""Centroidal momentum transport for free roots and free connected components."""

import warp as wp

from mujoco_warp._src import math
from mujoco_warp._src import support
from mujoco_warp._src.smooth import _to_vec3d
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DisableBit
from mujoco_warp._src.types import EnableBit
from mujoco_warp._src.types import EqType
from mujoco_warp._src.types import JointType
from mujoco_warp._src.types import Model
from mujoco_warp._src.warp_util import cache_kernel
from mujoco_warp._src.warp_util import event_scope


@wp.func
def _parallel_axis(r: wp.vec3d):
  return wp.identity(n=3, dtype=wp.float64) * wp.dot(r, r) - wp.outer(r, r)


@wp.func
def _inertia(q: wp.quat, i: wp.vec3):
  r = wp.mat33d(math.quat_to_mat(q))
  return r @ wp.diag(_to_vec3d(i)) @ wp.transpose(r)


@wp.func
def _entry(articulated: wp.array[wp.vec4i], rigid: wp.array[wp.vec4i], index: int):
  if index < articulated.shape[0]:
    return articulated[index]
  return rigid[index - articulated.shape[0]]


@wp.func
def _representative(parent: wp.array2d[int], world: int, index: int):
  r = index
  while parent[world, r] != r:
    p = parent[world, r]
    parent[world, r] = parent[world, p]
    r = p
  return r


@wp.kernel
def _classify_components(
  edges: wp.array[wp.vec3i],
  roots: wp.array[wp.vec4i],
  rigid: wp.array[wp.vec4i],
  eq_type: wp.array[int],
  eq_active: wp.array2d[bool],
  body_treeid: wp.array[int],
  tree_awake: wp.array2d[int],
  enable_sleep: bool,
  parent: wp.array2d[int],
  size: wp.array2d[int],
  leader: wp.array2d[int],
):
  world = wp.tid()
  count = leader.shape[1]
  for i in range(count):
    leader[world, i] = -1
    parent[world, i] = i
    size[world, i] = 1

  # Scalar joint equalities are translation invariant. Other equality kinds
  # can constrain translation through paths not described by the body edges.
  for e in range(eq_type.shape[0]):
    kind = eq_type[e]
    if eq_active[world, e] and kind != EqType.CONNECT and kind != EqType.WELD and kind != EqType.JOINT:
      return

  for e in range(edges.shape[0]):
    edge = edges[e]
    if edge[1] < 0 or not eq_active[world, edge[2]]:
      continue
    a = _representative(parent, world, edge[0])
    b = _representative(parent, world, edge[1])
    if a != b:
      lo, hi = wp.min(a, b), wp.max(a, b)
      parent[world, hi] = lo
      size[world, lo] += size[world, hi]

  # An active edge to a fixed or mocap tree anchors the whole component.
  for e in range(edges.shape[0]):
    edge = edges[e]
    if edge[1] < 0 and eq_active[world, edge[2]]:
      size[world, _representative(parent, world, edge[0])] = 0
  if enable_sleep:
    for i in range(count):
      body = _entry(roots, rigid, i)[0]
      if tree_awake[world, body_treeid[body]] == 0:
        size[world, _representative(parent, world, i)] = 0
  for i in range(count):
    r = _representative(parent, world, i)
    if size[world, r] > 1:
      leader[world, i] = r


@wp.func
def _projection_group(
  world: int,
  index: int,
  entry: wp.vec4i,
  articulated_count: int,
  attachments: wp.array[int],
  body_treeid: wp.array[int],
  tree_awake: wp.array2d[int],
  eq_active: wp.array2d[bool],
  leader: wp.array2d[int],
  enable_sleep: bool,
  enable_attachments: bool,
  enable_components: bool,
):
  # -2: no projection, -1: independent articulated tree, >=0: free component.
  group = int(-1)
  if enable_components:
    group = leader[world, index]
    if group < 0 and index >= articulated_count:
      return -2
  if enable_sleep and tree_awake[world, body_treeid[entry[0]]] == 0:
    return -2
  if enable_attachments and group < 0:
    for a in range(entry[2], entry[3]):
      if eq_active[world, attachments[a]]:
        return -2
  return group


@wp.func
def _root_index(roots: wp.array[wp.vec4i], body: int):
  # Model import orders these entries by body id.
  lo = int(0)
  hi = roots.shape[0]
  while lo < hi:
    mid = (lo + hi) // 2
    if roots[mid][0] < body:
      lo = mid + 1
    else:
      hi = mid
  if lo < roots.shape[0] and roots[lo][0] == body:
    return lo
  return -1


@wp.func
def projected_body_start(
  world: int,
  body: int,
  roots: wp.array[wp.vec4i],
  rigid: wp.array[wp.vec4i],
  attachments: wp.array[int],
  body_treeid: wp.array[int],
  tree_awake: wp.array2d[int],
  eq_active: wp.array2d[bool],
  leader: wp.array2d[int],
  enable_sleep: bool,
  enable_attachments: bool,
  enable_components: bool,
):
  index = _root_index(roots, body)
  if index < 0 and enable_components:
    member = _root_index(rigid, body)
    if member >= 0:
      index = roots.shape[0] + member
  if index < 0:
    return -1
  entry = _entry(roots, rigid, index)
  if (
    _projection_group(
      world,
      index,
      entry,
      roots.shape[0],
      attachments,
      body_treeid,
      tree_awake,
      eq_active,
      leader,
      enable_sleep,
      enable_attachments,
      enable_components,
    )
    == -2
  ):
    return -1
  return entry[1]


@cache_kernel
def _project_kernel(enable_sleep: bool, enable_attachments: bool, enable_components: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def _project(
    # Model:
    roots: wp.array[wp.vec4i],
    rigid: wp.array[wp.vec4i],
    attachments: wp.array[int],
    body_parentid: wp.array[int],
    body_treeid: wp.array[int],
    body_subtreenum: wp.array[int],
    body_jntadr: wp.array[int],
    body_jntnum: wp.array[int],
    body_pos: wp.array2d[wp.vec3],
    body_quat: wp.array2d[wp.quat],
    body_mass: wp.array2d[float],
    body_inertia: wp.array2d[wp.vec3],
    body_ipos: wp.array2d[wp.vec3],
    body_iquat: wp.array2d[wp.quat],
    jnt_type: wp.array[int],
    jnt_dofadr: wp.array[int],
    jnt_qposadr: wp.array[int],
    jnt_pos: wp.array2d[wp.vec3],
    jnt_axis: wp.array2d[wp.vec3],
    qpos0: wp.array2d[float],
    M_mulm_rowadr: wp.array[int],
    M_mulm_entry: wp.array[wp.uint64],
    timestep: wp.array[float],
    gravity: wp.array[wp.vec3],
    # Data before integrating:
    tree_awake: wp.array2d[int],
    eq_active: wp.array2d[bool],
    xpos: wp.array2d[wp.vec3d],
    xquat: wp.array2d[wp.quat],
    xipos: wp.array2d[wp.vec3d],
    xiquat: wp.array2d[wp.quat],
    subtree_com: wp.array2d[wp.vec3d],
    cvel: wp.array2d[wp.spatial_vector],
    M: wp.array2d[wp.float64],
    qfrc_bias: wp.array2d[float],
    qacc: wp.array2d[float],
    # Workspace and state after integrating:
    pos: wp.array2d[wp.vec3d],
    quat: wp.array2d[wp.quat],
    linear: wp.array2d[wp.vec3d],
    angular: wp.array2d[wp.vec3d],
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    leader: wp.array2d[int],
    component_mass: wp.array2d[wp.float64],
    component_dp: wp.array2d[wp.vec3d],
    component_dx: wp.array2d[wp.vec3d],
    skip: wp.array[bool],
  ):
    world, index = wp.tid()
    if skip and skip[world]:
      return
    entry = _entry(roots, rigid, index)
    group = _projection_group(
      world,
      index,
      entry,
      roots.shape[0],
      attachments,
      body_treeid,
      tree_awake,
      eq_active,
      leader,
      wp.static(enable_sleep),
      wp.static(enable_attachments),
      wp.static(enable_components),
    )
    if group == -2:
      return
    root = entry[0]

    offset = entry[1] - root
    joint = body_jntadr[root]
    qa = jnt_qposadr[joint]
    va = jnt_dofadr[joint]
    x0 = subtree_com[world, root]
    q1 = wp.normalize(wp.quat(qpos[world, qa + 3], qpos[world, qa + 4], qpos[world, qa + 5], qpos[world, qa + 6]))
    h = wp.float64(timestep[world % timestep.shape[0]])
    mass = wp.float64(0.0)
    first_moment = wp.vec3d(0.0)
    p0 = wp.vec3d(0.0)
    l0 = wp.vec3d(0.0)
    ps = wp.vec3d(0.0)
    ls = wp.vec3d(0.0)
    locked = wp.mat33d(0.0)

    for body in range(root, root + body_subtreenum[root]):
      # Recover old physical momentum from the velocity field about the old subtree COM.
      dm = wp.float64(body_mass[world % body_mass.shape[0], body])
      diag = body_inertia[world % body_inertia.shape[0], body]
      r0 = xipos[world, body] - x0
      cv = cvel[world, body]
      w0 = wp.vec3d(wp.float64(cv[0]), wp.float64(cv[1]), wp.float64(cv[2]))
      v0 = wp.vec3d(wp.float64(cv[3]), wp.float64(cv[4]), wp.float64(cv[5])) + wp.cross(w0, r0)
      dp = dm * v0
      p0 += dp
      if group < 0:
        l0 += _inertia(xiquat[world, body], diag) @ w0 + wp.cross(r0, dp)

      # New pose and shape velocity, expressed relative to the free origin, with the
      # free velocity set to zero. The linear twist component is also at that origin.
      r = wp.vec3d(0.0)
      q = q1
      v = wp.vec3d(0.0)
      w = wp.vec3d(0.0)
      if body != root:
        parent = body_parentid[body] + offset
        pq = quat[world, parent]
        r = pos[world, parent] + _to_vec3d(math.rot_vec_quat(body_pos[world % body_pos.shape[0], body], pq))
        q = math.mul_quat(pq, body_quat[world % body_quat.shape[0], body])
        v = linear[world, parent]
        w = angular[world, parent]
        j = body_jntadr[body]
        for _ in range(body_jntnum[body]):
          jp = jnt_qposadr[j]
          jv = jnt_dofadr[j]
          axis = jnt_axis[world % jnt_axis.shape[0], j]
          anchor = jnt_pos[world % jnt_pos.shape[0], j]
          xanchor = r + _to_vec3d(math.rot_vec_quat(anchor, q))
          delta_w = wp.vec3d(0.0)
          if jnt_type[j] == JointType.BALL:
            jq = wp.normalize(wp.quat(qpos[world, jp], qpos[world, jp + 1], qpos[world, jp + 2], qpos[world, jp + 3]))
            q = math.mul_quat(q, jq)
            r = xanchor - _to_vec3d(math.rot_vec_quat(anchor, q))
            joint_omega = wp.vec3(qvel[world, jv], qvel[world, jv + 1], qvel[world, jv + 2])
            delta_w = _to_vec3d(math.rot_vec_quat(joint_omega, q))
          else:
            xaxis = _to_vec3d(math.rot_vec_quat(axis, q))
            displacement = qpos[world, jp] - qpos0[world % qpos0.shape[0], jp]
            rate = wp.float64(qvel[world, jv])
            if jnt_type[j] == JointType.HINGE:
              q = math.mul_quat(q, math.axis_angle_to_quat(axis, displacement))
              r = xanchor - _to_vec3d(math.rot_vec_quat(anchor, q))
              delta_w = xaxis * rate
            else:  # slide
              r += xaxis * wp.float64(displacement)
              v += xaxis * rate
          w += delta_w
          v -= wp.cross(delta_w, xanchor)
          j += 1
        q = wp.normalize(q)

      pos[world, body + offset] = r
      quat[world, body + offset] = q
      linear[world, body + offset] = v
      angular[world, body + offset] = w
      ri = r + _to_vec3d(math.rot_vec_quat(body_ipos[world % body_ipos.shape[0], body], q))
      p = dm * (v + wp.cross(w, ri))
      ps += p
      if group < 0:
        ib = _inertia(math.mul_quat(q, body_iquat[world % body_iquat.shape[0], body]), diag)
        ls += ib @ w + wp.cross(ri, p)
        locked += ib + dm * _parallel_axis(ri)
      first_moment += dm * ri
      mass += dm

    # Take the six free rows of the unmodified discrete dynamic balance. M a + bias
    # is the post-solve generalized wrench other than gravity, including implicit
    # forces and constraint reactions, not an extrapolation of the old passive loads.
    f = wp.vec3d(0.0)
    n = wp.vec3d(0.0)
    for k in range(wp.where(group < 0, 6, 3)):
      row = va + k
      force = wp.float64(qfrc_bias[world, row])
      for element in range(M_mulm_rowadr[row], M_mulm_rowadr[row + 1]):
        col, madr = support.mul_m_indices(M_mulm_entry[element])
        force += M[world, madr] * wp.float64(qacc[world, col])
      if k < 3:
        f[k] = force
      else:
        n[k - 3] = force
    if group < 0:
      r0 = x0 - xpos[world, root]
      n = wp.mat33d(math.quat_to_mat(xquat[world, root])) @ n - wp.cross(r0, f)
    # External impulses are applied at the solved (old) geometry. Integrate gravity
    # along the COM drift instead, since a uniform field never torques the COM.
    pg = wp.vec3d(0.0)
    if gravity.shape[0] > 0:
      pg = (mass * h) * _to_vec3d(gravity[world % gravity.shape[0]])
    p1 = p0 + h * f + pg
    drift = (h / mass) * (p1 - wp.float64(0.5) * pg)
    rc = first_moment / mass
    if wp.static(enable_components):
      if group >= 0:
        # The new root's shape velocity excludes its free translation and spin.
        # Correct all member roots by the same rigid translation and velocity offset.
        origin = wp.vec3d(wp.float64(qpos[world, qa]), wp.float64(qpos[world, qa + 1]), wp.float64(qpos[world, qa + 2]))
        v = wp.vec3d(wp.float64(qvel[world, va]), wp.float64(qvel[world, va + 1]), wp.float64(qvel[world, va + 2]))
        local = wp.vec3d(wp.float64(qvel[world, va + 3]), wp.float64(qvel[world, va + 4]), wp.float64(qvel[world, va + 5]))
        spin = wp.mat33d(math.quat_to_mat(q1)) @ local
        component_mass[world, index] = mass
        component_dp[world, index] = p1 - (ps + mass * (v + wp.cross(spin, rc)))
        component_dx[world, index] = mass * ((x0 + drift) - (origin + rc))
        return

    l1 = l0 + h * n
    inertia = locked - mass * _parallel_axis(rc)
    omega = wp.inverse(inertia) @ (l1 - ls + wp.cross(rc, ps))
    vel = (p1 - ps) / mass - wp.cross(omega, rc)
    root_pos = x0 + drift - rc
    local_omega = wp.transpose(wp.mat33d(math.quat_to_mat(q1))) @ omega
    for k in range(3):
      qpos[world, qa + k] = float(root_pos[k])
      qvel[world, va + k] = float(vel[k])
      qvel[world, va + 3 + k] = float(local_omega[k])

  return _project


@wp.kernel
def _translate_components(
  roots: wp.array[wp.vec4i],
  rigid: wp.array[wp.vec4i],
  leader: wp.array2d[int],
  mass: wp.array2d[wp.float64],
  dp: wp.array2d[wp.vec3d],
  dx: wp.array2d[wp.vec3d],
  body_jntadr: wp.array[int],
  jnt_qposadr: wp.array[int],
  jnt_dofadr: wp.array[int],
  qpos: wp.array2d[float],
  qvel: wp.array2d[float],
  skip: wp.array[bool],
):
  world, index = wp.tid()
  if (skip and skip[world]) or leader[world, index] != index:
    return
  component_mass = wp.float64(0.0)
  impulse = wp.vec3d(0.0)
  shift = wp.vec3d(0.0)
  for i in range(index, leader.shape[1]):
    if leader[world, i] == index:
      impulse += dp[world, i]
      shift += dx[world, i]
      component_mass += mass[world, i]
  impulse /= component_mass
  shift /= component_mass
  for i in range(index, leader.shape[1]):
    if leader[world, i] == index:
      joint = body_jntadr[_entry(roots, rigid, i)[0]]
      qa, va = jnt_qposadr[joint], jnt_dofadr[joint]
      for k in range(3):
        qpos[world, qa + k] = float(wp.float64(qpos[world, qa + k]) + shift[k])
        qvel[world, va + k] = float(wp.float64(qvel[world, va + k]) + impulse[k])


class Workspace:
  def __init__(self, d: Data, body_count: int, component_roots: int):
    shape = (d.nworld, body_count)
    device = d.qpos.device
    self.pos = wp.empty(shape, dtype=wp.vec3d, device=device)
    self.quat = wp.empty(shape, dtype=wp.quat, device=device)
    self.linear = wp.empty(shape, dtype=wp.vec3d, device=device)
    self.angular = wp.empty(shape, dtype=wp.vec3d, device=device)
    self.no_gravity = wp.empty(0, dtype=wp.vec3, device=device)
    shape = (d.nworld, component_roots)
    self.parent = wp.empty(shape, dtype=int, device=device)
    self.size = wp.empty(shape, dtype=int, device=device)
    self.leader = wp.empty(shape, dtype=int, device=device)
    self.mass = wp.empty(shape, dtype=wp.float64, device=device)
    self.dp = wp.empty(shape, dtype=wp.vec3d, device=device)
    self.dx = wp.empty(shape, dtype=wp.vec3d, device=device)


def classify_components(m: Model, d: Data):
  ws = d._free_tree_workspace
  wp.launch(
    _classify_components,
    dim=d.nworld,
    inputs=[
      m.free_component_edges,
      m.free_articulated_roots,
      m.free_connected_rigid_roots,
      m.eq_type,
      d.eq_active,
      m.body_treeid,
      d.tree_awake,
      bool(m.opt.enableflags & EnableBit.SLEEP),
      ws.parent,
      ws.size,
      ws.leader,
    ],
    device=d.qpos.device,
  )


@event_scope
def project(m: Model, d: Data, *, qpos: wp.array = None, qvel: wp.array = None, qacc: wp.array = None, skip: wp.array = None):
  roots = m.free_articulated_roots
  rigid = m.free_connected_rigid_roots
  enable_equalities = not (m.opt.disableflags & DisableBit.EQUALITY)
  enable_components = bool(m.free_component_edges.size and enable_equalities)
  enable_sleep = bool(m.opt.enableflags & EnableBit.SLEEP)
  count = roots.size + (rigid.size if enable_components else 0)
  if not count:
    return
  ws = d._free_tree_workspace
  qpos = d.qpos if qpos is None else qpos
  qvel = d.qvel if qvel is None else qvel
  qacc = d.qacc if qacc is None else qacc
  if enable_components:
    classify_components(m, d)
  wp.launch(
    _project_kernel(
      enable_sleep,
      bool(m.free_articulated_attachments.size and enable_equalities),
      enable_components,
    ),
    dim=(d.nworld, count),
    inputs=[
      roots,
      rigid,
      m.free_articulated_attachments,
      m.body_parentid,
      m.body_treeid,
      m.body_subtreenum,
      m.body_jntadr,
      m.body_jntnum,
      m.body_pos,
      m.body_quat,
      m.body_mass,
      m.body_inertia,
      m.body_ipos,
      m.body_iquat,
      m.jnt_type,
      m.jnt_dofadr,
      m.jnt_qposadr,
      m.jnt_pos,
      m.jnt_axis,
      m.qpos0,
      m.M_mulm_rowadr,
      m.M_mulm_entry,
      m.opt.timestep,
      ws.no_gravity if m.opt.disableflags & DisableBit.GRAVITY else m.opt.gravity,
      d.tree_awake,
      d.eq_active,
      d.xpos64,
      d.xquat,
      d.xipos64,
      d.xiquat,
      d.subtree_com64,
      d.cvel,
      d.M64,
      d.qfrc_bias,
      qacc,
      ws.pos,
      ws.quat,
      ws.linear,
      ws.angular,
      qpos,
      qvel,
      ws.leader,
      ws.mass,
      ws.dp,
      ws.dx,
      skip,
    ],
    device=d.qpos.device,
  )
  if enable_components:
    wp.launch(
      _translate_components,
      dim=(d.nworld, count),
      inputs=[roots, rigid, ws.leader, ws.mass, ws.dp, ws.dx, m.body_jntadr, m.jnt_qposadr, m.jnt_dofadr, qpos, qvel, skip],
      device=d.qpos.device,
    )

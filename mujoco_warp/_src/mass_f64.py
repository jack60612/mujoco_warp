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

"""Double-precision mass assembly from the simulation's single-precision state."""

import warp as wp

from mujoco_warp._src import util_misc
from mujoco_warp._src.types import DeterminismType
from mujoco_warp._src.types import EnableBit
from mujoco_warp._src.types import ObjType
from mujoco_warp._src.types import vec10
from mujoco_warp._src.types import vec10d
from mujoco_warp._src.warp_util import cache_kernel


@cache_kernel
def _owned_crb(enable_sleep: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    body_treeid: wp.array[int],
    subtreenum: wp.array[int],
    cinert: wp.array2d[vec10],
    awake: wp.array2d[int],
    crb: wp.array2d[vec10d],
    crb32: wp.array2d[vec10],
  ):
    w, b = wp.tid()
    if wp.static(enable_sleep):
      tree = body_treeid[b]
      if tree >= 0 and awake[w, tree] == 0:
        return
    value = vec10d()
    end = b + subtreenum[b] if b != 0 else 1
    for body in range(b, end):
      source = cinert[w, body]
      for i in range(10):
        value[i] += wp.float64(source[i])
    out = vec10()
    for i in range(10):
      out[i] = float(value[i])
    crb[w, b] = value
    crb32[w, b] = out
  return kernel


@cache_kernel
def _init_crb(enable_sleep: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    body_treeid: wp.array[int], cinert: wp.array2d[vec10], awake: wp.array2d[int], crb: wp.array2d[vec10d],
  ):
    w, b = wp.tid()
    if wp.static(enable_sleep):
      tree = body_treeid[b]
      if tree >= 0 and awake[w, tree] == 0:
        return
    value = vec10d()
    source = cinert[w, b]
    for i in range(10):
      value[i] = wp.float64(source[i])
    crb[w, b] = value
  return kernel


@cache_kernel
def _accumulate_crb(enable_sleep: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    body_treeid: wp.array[int], parent: wp.array[int], level: wp.array[int],
    awake: wp.array2d[int], crb: wp.array2d[vec10d],
  ):
    w, node = wp.tid()
    body = level[node]
    if wp.static(enable_sleep):
      tree = body_treeid[body]
      if tree >= 0 and awake[w, tree] == 0:
        return
    p = parent[body]
    if p != 0:
      wp.atomic_add(crb, w, p, crb[w, body])
  return kernel


@cache_kernel
def _export_crb(enable_sleep: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    body_treeid: wp.array[int], crb: wp.array2d[vec10d], awake: wp.array2d[int], out: wp.array2d[vec10],
  ):
    w, b = wp.tid()
    if wp.static(enable_sleep):
      tree = body_treeid[b]
      if tree >= 0 and awake[w, tree] == 0:
        return
    value = vec10()
    for i in range(10):
      value[i] = float(crb[w, b][i])
    out[w, b] = value
  return kernel


@wp.func
def _actuator_armature(
  trntype: wp.array[int], trnid: wp.array[wp.vec2i], armature: wp.array2d[float],
  gear: wp.array2d[wp.spatial_vector], world: int, objtype: int, objid: int, actuatorid: int,
) -> wp.float64:
  value = wp.float64(0.0)
  if actuatorid >= 0:
    g = wp.float64(gear[world % gear.shape[0], actuatorid][0])
    value = wp.float64(armature[world % armature.shape[0], actuatorid]) * g * g
  elif actuatorid < -1:
    for a in range(trntype.shape[0]):
      if util_misc._actuator_target(trntype, trnid, objtype, objid, a):
        g = wp.float64(gear[world % gear.shape[0], a][0])
        value += wp.float64(armature[world % armature.shape[0], a]) * g * g
  return value


@cache_kernel
def _mass(enable_sleep: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    jnt_actuatorid: wp.array[int],
    dof_bodyid: wp.array[int],
    dof_jntid: wp.array[int],
    dof_parentid: wp.array[int],
    dof_treeid: wp.array[int],
    armature: wp.array2d[float],
    actuator_trntype: wp.array[int],
    actuator_trnid: wp.array[wp.vec2i],
    actuator_armature: wp.array2d[float],
    actuator_gear: wp.array2d[wp.spatial_vector],
    rownnz: wp.array[int],
    rowadr: wp.array[int],
    cdof: wp.array2d[wp.spatial_vector],
    crb: wp.array2d[vec10d],
    awake: wp.array2d[int],
    mass: wp.array2d[wp.float64],
    mass32: wp.array2d[float],
  ):
    w, dof = wp.tid()
    if wp.static(enable_sleep):
      if awake[w, dof_treeid[dof]] == 0:
        return
    i = crb[w, dof_bodyid[dof]]
    v = cdof[w, dof]
    v0, v1, v2 = wp.float64(v[0]), wp.float64(v[1]), wp.float64(v[2])
    v3, v4, v5 = wp.float64(v[3]), wp.float64(v[4]), wp.float64(v[5])
    b0 = i[0] * v0 + i[3] * v1 + i[4] * v2 - i[8] * v4 + i[7] * v5
    b1 = i[3] * v0 + i[1] * v1 + i[5] * v2 + i[8] * v3 - i[6] * v5
    b2 = i[4] * v0 + i[5] * v1 + i[2] * v2 - i[7] * v3 + i[6] * v4
    b3 = i[8] * v1 - i[7] * v2 + i[9] * v3
    b4 = i[6] * v2 - i[8] * v0 + i[9] * v4
    b5 = i[7] * v0 - i[6] * v1 + i[9] * v5
    remaining = rownnz[dof]
    adr = rowadr[dof] + remaining - 1
    jntid = dof_jntid[dof]
    diagonal = wp.float64(armature[w % armature.shape[0], dof]) + _actuator_armature(
      actuator_trntype, actuator_trnid, actuator_armature, actuator_gear, w,
      int(ObjType.JOINT), jntid, jnt_actuatorid[jntid],
    )
    while remaining > 0:
      v = cdof[w, dof]
      value = (
        diagonal + wp.float64(v[0]) * b0 + wp.float64(v[1]) * b1 + wp.float64(v[2]) * b2
        + wp.float64(v[3]) * b3 + wp.float64(v[4]) * b4 + wp.float64(v[5]) * b5
      )
      mass[w, adr] = value
      mass32[w, adr] = float(value)
      diagonal = wp.float64(0.0)
      adr -= 1
      remaining -= 1
      dof = dof_parentid[dof]
  return kernel


@cache_kernel
def _tendon(enable_sleep: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    tendon_actuatorid: wp.array[int],
    tendon_armature: wp.array2d[float],
    actuator_trntype: wp.array[int],
    actuator_trnid: wp.array[wp.vec2i],
    actuator_armature: wp.array2d[float],
    actuator_gear: wp.array2d[wp.spatial_vector],
    dof_treeid: wp.array[int],
    ten_col: wp.array[int],
    pair: wp.array[wp.vec3i],
    pair_adr: wp.array[int],
    pair_madr: wp.array[int],
    jacobian: wp.array2d[float],
    awake: wp.array2d[int],
    mass: wp.array2d[wp.float64],
    mass32: wp.array2d[float],
  ):
    w, target = wp.tid()
    adr = pair_madr[target]
    value = mass[w, adr]
    for k in range(pair_adr[target], pair_adr[target + 1]):
      p = pair[k]
      if wp.static(enable_sleep):
        if awake[w, dof_treeid[ten_col[p[1]]]] == 0:
          continue
      arm = wp.float64(tendon_armature[w % tendon_armature.shape[0], p[0]]) + _actuator_armature(
        actuator_trntype, actuator_trnid, actuator_armature, actuator_gear, w,
        int(ObjType.TENDON), p[0], tendon_actuatorid[p[0]],
      )
      value += arm * wp.float64(jacobian[w, p[1]]) * wp.float64(jacobian[w, p[2]])
    mass[w, adr] = value
    mass32[w, adr] = float(value)
  return kernel


def assemble(m, d):
  enable_sleep = bool(m.opt.enableflags & EnableBit.SLEEP)
  accumulate = _accumulate_crb(enable_sleep)
  owned = (
    bool(m.opt.deterministic & DeterminismType.ATOMICS)
    or wp.config.deterministic != wp.DeterministicMode.NOT_GUARANTEED
    or accumulate.module.options["deterministic"] != wp.DeterministicMode.NOT_GUARANTEED
  )

  def _run():
    if owned:
      wp.launch(
        _owned_crb(enable_sleep), dim=(d.nworld, m.nbody),
        inputs=[m.body_treeid, m.body_subtreenum, d.cinert, d.tree_awake], outputs=[d.crb64, d.crb],
      )
    else:
      wp.launch(
        _init_crb(enable_sleep), dim=(d.nworld, m.nbody),
        inputs=[m.body_treeid, d.cinert, d.tree_awake], outputs=[d.crb64],
      )
      for level in reversed(m.body_tree):
        wp.launch(
          accumulate, dim=(d.nworld, level.size),
          inputs=[m.body_treeid, m.body_parentid, level, d.tree_awake], outputs=[d.crb64],
        )
      wp.launch(
        _export_crb(enable_sleep), dim=(d.nworld, m.nbody),
        inputs=[m.body_treeid, d.crb64, d.tree_awake], outputs=[d.crb],
      )
    wp.launch(
      _mass(enable_sleep), dim=(d.nworld, m.nv),
      inputs=[
        m.jnt_actuatorid, m.dof_bodyid, m.dof_jntid, m.dof_parentid, m.dof_treeid,
        m.dof_armature, m.actuator_trntype, m.actuator_trnid, m.actuator_armature,
        m.actuator_gear, m.M_rownnz, m.M_rowadr, d.cdof, d.crb64, d.tree_awake,
      ],
      outputs=[d.M64, d.M],
    )

  if enable_sleep and d.nworld == 1 and m.opt.graph_conditional:
    wp.capture_if(d.ntree_awake, on_true=_run)
  else:
    _run()


def tendon_armature(m, d):
  if m.ten_J_pair_madr.size:
    enable_sleep = bool(m.opt.enableflags & EnableBit.SLEEP)
    wp.launch(
      _tendon(enable_sleep), dim=(d.nworld, m.ten_J_pair_madr.size),
      inputs=[
        m.tendon_actuatorid, m.tendon_armature, m.actuator_trntype, m.actuator_trnid,
        m.actuator_armature, m.actuator_gear, m.dof_treeid, m.ten_J_colind,
        m.ten_J_pair, m.ten_J_pair_adr, m.ten_J_pair_madr, d.ten_J, d.tree_awake,
      ],
      outputs=[d.M64, d.M],
    )

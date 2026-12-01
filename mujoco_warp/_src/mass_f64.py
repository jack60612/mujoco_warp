# Copyright 2026 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

"""Double-precision mass assembly from the simulation's single-precision state."""

import warp as wp

from mujoco_warp._src.types import DeterminismType, vec10, vec10d


@wp.kernel
def _init_crb(cinert: wp.array2d[vec10], crb: wp.array2d[vec10d]):
  w, b = wp.tid()
  source = cinert[w, b]
  value = vec10d()
  for i in range(10):
    value[i] = wp.float64(source[i])
  crb[w, b] = value


@wp.kernel
def _accumulate_crb(parent: wp.array[int], level: wp.array[int], crb: wp.array2d[vec10d]):
  w, node = wp.tid()
  body = level[node]
  p = parent[body]
  if p != 0:
    wp.atomic_add(crb, w, p, crb[w, body])


@wp.kernel
def _owned_crb(subtreenum: wp.array[int], cinert: wp.array2d[vec10], crb: wp.array2d[vec10d]):
  w, b = wp.tid()
  value = vec10d()
  end = b + 1
  if b != 0:
    end = b + subtreenum[b]
  for body in range(b, end):
    source = cinert[w, body]
    for i in range(10):
      value[i] += wp.float64(source[i])
  crb[w, b] = value


@wp.kernel
def _export_crb(source: wp.array2d[vec10d], out: wp.array2d[vec10]):
  w, b = wp.tid()
  value = vec10()
  for i in range(10):
    value[i] = float(source[w, b][i])
  out[w, b] = value


@wp.kernel
def _mass(
  dof_bodyid: wp.array[int],
  dof_parentid: wp.array[int],
  armature: wp.array2d[float],
  rownnz: wp.array[int],
  rowadr: wp.array[int],
  cdof: wp.array2d[wp.spatial_vector],
  crb: wp.array2d[vec10d],
  mass: wp.array2d[wp.float64],
  mass32: wp.array2d[float],
):
  w, dof = wp.tid()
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
  diagonal = wp.float64(armature[w % armature.shape[0], dof])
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


@wp.kernel
def _tendon(
  armature: wp.array2d[float],
  pair: wp.array[wp.vec3i],
  pair_adr: wp.array[int],
  pair_madr: wp.array[int],
  jacobian: wp.array2d[float],
  mass: wp.array2d[wp.float64],
  mass32: wp.array2d[float],
):
  w, target = wp.tid()
  adr = pair_madr[target]
  value = mass[w, adr]
  for k in range(pair_adr[target], pair_adr[target + 1]):
    p = pair[k]
    value += (
      wp.float64(armature[w % armature.shape[0], p[0]])
      * wp.float64(jacobian[w, p[1]])
      * wp.float64(jacobian[w, p[2]])
    )
  mass[w, adr] = value
  mass32[w, adr] = float(value)


def assemble(m, d):
  if m.opt.deterministic & DeterminismType.ATOMICS:
    wp.launch(_owned_crb, dim=(d.nworld, m.nbody), inputs=[m.body_subtreenum, d.cinert, d.crb64])
  else:
    wp.launch(_init_crb, dim=(d.nworld, m.nbody), inputs=[d.cinert, d.crb64])
    for level in reversed(m.body_tree):
      wp.launch(_accumulate_crb, dim=(d.nworld, level.size), inputs=[m.body_parentid, level, d.crb64])
  wp.launch(_export_crb, dim=(d.nworld, m.nbody), inputs=[d.crb64], outputs=[d.crb])
  wp.launch(
    _mass,
    dim=(d.nworld, m.nv),
    inputs=[m.dof_bodyid, m.dof_parentid, m.dof_armature, m.M_rownnz, m.M_rowadr, d.cdof, d.crb64, d.M64, d.M],
  )


def tendon_armature(m, d):
  if m.ten_J_pair_madr.size:
    wp.launch(
      _tendon,
      dim=(d.nworld, m.ten_J_pair_madr.size),
      inputs=[m.tendon_armature, m.ten_J_pair, m.ten_J_pair_adr, m.ten_J_pair_madr, d.ten_J, d.M64, d.M],
    )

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

"""Double precision assembly for the discrete effective and equality metrics."""

import warp as wp

from mujoco_warp._src import support
from mujoco_warp._src.types import ROD_HINGE_SIZE
from mujoco_warp._src.types import ConstraintState
from mujoco_warp._src.types import DisableBit
from mujoco_warp._src.types import EnableBit


@wp.kernel
def add_diagonal(rownnz: wp.array[int], rowadr: wp.array[int], diagonal: wp.array2d[float],
                 matrix: wp.array2d[wp.float64]):
  w, i = wp.tid()
  adr = rowadr[i] + rownnz[i] - 1
  matrix[w, adr] += wp.float64(diagonal[w, i])


@wp.kernel
def add_tendon(ten_nnz: wp.array[int], ten_adr: wp.array[int], ten_col: wp.array[int],
               rownnz: wp.array[int], rowadr: wp.array[int], J: wp.array2d[float],
               scale: wp.array2d[float], matrix: wp.array2d[wp.float64]):
  w, t = wp.tid()
  s = wp.float64(scale[w, t])
  if s == wp.float64(0.0):
    return
  for j in range(ten_nnz[t]):
    adr = ten_adr[t] + j
    v = wp.float64(J[w, adr])
    dof = ten_col[adr]
    wp.atomic_add(matrix, w, rowadr[dof] + rownnz[dof] - 1, s * v * v)


@wp.kernel
def add_tendon_owned(ten_nnz: wp.array[int], ten_adr: wp.array[int], ten_col: wp.array[int],
                     rownnz: wp.array[int], rowadr: wp.array[int], J: wp.array2d[float],
                     scale: wp.array2d[float], matrix: wp.array2d[wp.float64]):
  w, dof = wp.tid()
  total = wp.float64(0.0)
  for t in range(ten_nnz.shape[0]):
    if scale[w, t] == 0.0:
      continue
    for j in range(ten_nnz[t]):
      adr = ten_adr[t] + j
      if ten_col[adr] == dof:
        v = wp.float64(J[w, adr])
        total += wp.float64(scale[w, t]) * v * v
  adr = rowadr[dof] + rownnz[dof] - 1
  matrix[w, adr] += total


@wp.kernel
def add_actuator_owned(rownnz: wp.array[int], rowadr: wp.array[int], Jnnz: wp.array2d[int],
                       Jadr: wp.array2d[int], Jcol: wp.array2d[int], J: wp.array2d[float],
                       scale: wp.array2d[float], matrix: wp.array2d[wp.float64]):
  w, dof = wp.tid()
  total = wp.float64(0.0)
  for a in range(Jnnz.shape[1]):
    if scale[w, a] == 0.0:
      continue
    for j in range(Jnnz[w, a]):
      adr = Jadr[w, a] + j
      if Jcol[w, adr] == dof:
        v = wp.float64(J[w, adr])
        total += wp.float64(scale[w, a]) * v * v
  adr = rowadr[dof] + rownnz[dof] - 1
  matrix[w, adr] += total


@wp.kernel
def add_actuator(rownnz: wp.array[int], rowadr: wp.array[int], Jnnz: wp.array2d[int],
                 Jadr: wp.array2d[int], Jcol: wp.array2d[int], J: wp.array2d[float],
                 scale: wp.array2d[float], matrix: wp.array2d[wp.float64]):
  w, a = wp.tid()
  s = wp.float64(scale[w, a])
  if s == wp.float64(0.0):
    return
  for j in range(Jnnz[w, a]):
    adr = Jadr[w, a] + j
    v = wp.float64(J[w, adr])
    dof = Jcol[w, adr]
    wp.atomic_add(matrix, w, rowadr[dof] + rownnz[dof] - 1, s * v * v)


@wp.kernel
def add_fluid(fluid: wp.array2d[float], matrix: wp.array2d[wp.float64]):
  w, i = wp.tid()
  matrix[w, i] += wp.float64(fluid[w, i])


@wp.func
def _find(rowadr: int, rownnz: int, col: int, columns: wp.array[int]) -> int:
  for k in range(rownnz):
    if columns[rowadr + k] == col:
      return rowadr + k
  return -1


@wp.kernel
def add_rod_twist(
  timestep: wp.array[float], disableflags: int, jnt_dofadr: wp.array[int],
  bendingadr: wp.array[int], bending: wp.array[float], damping: wp.array[float], rigid: wp.array[bool],
  rownnz: wp.array[int], rowadr: wp.array[int], has_twist: wp.array[bool],
  edgeadr: wp.array[int], edgenum: wp.array[int], edge_jnt: wp.array[int], matrix: wp.array2d[wp.float64],
):
  w, f = wp.tid()
  if rigid[f] or not support.rod_has_twist(has_twist, f):
    return
  dt = timestep[w % timestep.shape[0]]
  s1 = 0.0 if (disableflags & DisableBit.SPRING) else dt * dt
  s2 = 0.0 if (disableflags & DisableBit.DAMPER) else dt
  scale = s1 + s2 * damping[f]
  adr = bendingadr[f]
  n = int(bending[adr])
  if scale <= 0.0 or n <= 0:
    return
  for i in range(n):
    kt = bending[adr + 1 + ROD_HINGE_SIZE * i + 8]
    if kt <= 0.0:
      continue
    j0 = edge_jnt[edgeadr[f] + i]
    j1 = edge_jnt[edgeadr[f] + i + 1]
    dof0 = jnt_dofadr[j0] if j0 >= 0 else -1
    dof1 = jnt_dofadr[j1] if j1 >= 0 else -1
    value = wp.float64(scale * 2.0 * kt)
    if dof0 >= 0:
      matrix[w, rowadr[dof0] + rownnz[dof0] - 1] += value
    if dof1 >= 0:
      matrix[w, rowadr[dof1] + rownnz[dof1] - 1] += value


@wp.func
def _coupling(
  w: int, adr: int, ten_adr: wp.array[int], ten_pair: wp.array[wp.vec3i],
  act_adr: wp.array[int], act_pair: wp.array[wp.vec3i], ten_J: wp.array2d[float],
  moment_nnz: wp.array2d[int], moment_adr: wp.array2d[int], moment_col: wp.array2d[int],
  moment: wp.array2d[float], ts: wp.array2d[float], acts: wp.array2d[float],
) -> wp.float64:
  value = wp.float64(0.0)
  for p in range(ten_adr[adr], ten_adr[adr + 1]):
    pair = ten_pair[p]
    value += wp.float64(ts[w, pair[0]]) * wp.float64(ten_J[w, pair[1]]) * wp.float64(ten_J[w, pair[2]])
  for p in range(act_adr[adr], act_adr[adr + 1]):
    pair = act_pair[p]
    row = _find(moment_adr[w, pair[0]], moment_nnz[w, pair[0]], pair[1], moment_col[w])
    col = _find(moment_adr[w, pair[0]], moment_nnz[w, pair[0]], pair[2], moment_col[w])
    if row >= 0 and col >= 0:
      value += wp.float64(acts[w, pair[0]]) * wp.float64(moment[w, row]) * wp.float64(moment[w, col])
  return value


@wp.kernel
def coupled(
  enableflags: int, treeid: wp.array[int], awake: wp.array2d[int],
  rownnz: wp.array[int], rowadr: wp.array[int], colind: wp.array[int], madr: wp.array[int],
  ten_adr: wp.array[int], ten_pair: wp.array[wp.vec3i],
  act_adr: wp.array[int], act_pair: wp.array[wp.vec3i], ten_J: wp.array2d[float],
  moment_nnz: wp.array2d[int], moment_adr: wp.array2d[int], moment_col: wp.array2d[int],
  moment: wp.array2d[float], backbone: wp.array2d[wp.float64], ts: wp.array2d[float],
  acts: wp.array2d[float], out: wp.array2d[wp.float64],
):
  w, i = wp.tid()
  for adr in range(rowadr[i], rowadr[i] + rownnz[i]):
    j = colind[adr]
    if (enableflags & EnableBit.SLEEP) and (awake[w, treeid[i]] == 0 or awake[w, treeid[j]] == 0):
      out[w, adr] = wp.float64(1.0) if i == j else wp.float64(0.0)
      continue
    value = wp.float64(0.0)
    if madr[adr] >= 0:
      value = backbone[w, madr[adr]]
    value += _coupling(w, adr, ten_adr, ten_pair, act_adr, act_pair, ten_J, moment_nnz,
                       moment_adr, moment_col, moment, ts, acts)
    out[w, adr] = value


@wp.kernel
def equality(
  enableflags: int, treeid: wp.array[int], awake: wp.array2d[int],
  rownnz: wp.array[int], rowadr: wp.array[int], colind: wp.array[int], madr: wp.array[int],
  eq_adr: wp.array[int], eq_pair: wp.array[wp.vec3i], eq_nrow: wp.array[int],
  ten_adr: wp.array[int], ten_pair: wp.array[wp.vec3i], ten_J: wp.array2d[float], ts: wp.array2d[float],
  act_adr: wp.array[int], act_pair: wp.array[wp.vec3i], moment_nnz: wp.array2d[int],
  moment_adr: wp.array2d[int], moment_col: wp.array2d[int], moment: wp.array2d[float], acts: wp.array2d[float],
  Jnnz: wp.array2d[int], Jadr: wp.array2d[int], Jcol: wp.array3d[int], J: wp.array3d[float],
  D: wp.array2d[float], state: wp.array2d[int], metric: wp.array2d[wp.float64],
  row0: wp.array2d[int], out: wp.array2d[wp.float64],
):
  w, i = wp.tid()
  for adr in range(rowadr[i], rowadr[i] + rownnz[i]):
    j = colind[adr]
    if (enableflags & EnableBit.SLEEP) and (awake[w, treeid[i]] == 0 or awake[w, treeid[j]] == 0):
      out[w, adr] = wp.float64(1.0) if i == j else wp.float64(0.0)
      continue
    value = wp.float64(0.0)
    if madr[adr] >= 0:
      value = metric[w, madr[adr]]
    value += _coupling(w, adr, ten_adr, ten_pair, act_adr, act_pair, ten_J, moment_nnz,
                       moment_adr, moment_col, moment, ts, acts)
    for p in range(eq_adr[adr], eq_adr[adr + 1]):
      pair = eq_pair[p]
      first = row0[w, pair[0]]
      if first < 0:
        continue
      for t in range(eq_nrow[pair[0]]):
        row = first + t
        if row >= Jnnz.shape[1]:
          break
        if state[w, row] != ConstraintState.QUADRATIC.value:
          continue
        left = wp.float64(0.0)
        right = wp.float64(0.0)
        for k in range(Jnnz[w, row]):
          idx = Jadr[w, row] + k
          if Jcol[w, 0, idx] == pair[1]:
            left = wp.float64(J[w, 0, idx])
          if Jcol[w, 0, idx] == pair[2]:
            right = wp.float64(J[w, 0, idx])
        value += wp.float64(D[w, row]) * left * right
    out[w, adr] = value

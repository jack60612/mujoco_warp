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

"""Dense-reference regressions for the CG equality/friction preconditioner."""

import numpy as np
import warp as wp
from absl.testing import absltest, parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import derivative, solver
from mujoco_warp._src.types import ConstraintState, ConstraintType, DeterminismType


def _model(weld, tendon, friction, jacobian="sparse"):
  equality = '<weld body1="a" body2="b"/>' if weld else '<connect body1="a" body2="b" anchor="0 0 1"/>'
  loss = ' frictionloss="5"' if friction else ''
  spatial = '<tendon><spatial name="t" stiffness="300" damping="2" springlength=".5" frictionloss="10"><site site="s1"/><site site="s2"/></spatial></tendon><actuator><velocity tendon="t" kv="2"/></actuator>' if tendon else ''
  return f'''<mujoco>
    <option integrator="discrete" solver="CG" jacobian="{jacobian}" timestep=".002"/>
    <worldbody>
      <body name="a" pos="0 0 1"><joint name="ja" type="hinge"{loss}/><geom type="sphere" size=".1" mass="1"/><site name="s1" pos=".1 0 0"/></body>
      <body name="b" pos=".4 0 1"><joint name="jb" type="hinge"{loss}/><geom type="sphere" size=".1" mass="1"/><site name="s2" pos=".1 0 0"/></body>
    </worldbody>
    <equality>{equality}<joint joint1="ja" joint2="jb" polycoef="0 1 0 0 0"/></equality>
    {spatial}
    </mujoco>'''


def _dense_layout(m, values):
  result = np.zeros((m.nv, m.nv))
  nnz, adr, col = (a.numpy() for a in (m.efq_qH_rownnz, m.efq_qH_rowadr, m.efq_qH_colind))
  for i in range(m.nv):
    for k in range(adr[i], adr[i] + nnz[i]):
      result[i, col[k]] = result[col[k], i] = values[k]
  return result


def _reference(m, d, world):
  # Use the actual matrix-free operator, independently of the symbolic layout.
  metric = np.empty((m.nv, m.nv))
  for i in range(m.nv):
    basis = np.zeros((d.nworld, m.nv), dtype=np.float32)
    basis[:, i] = 1
    out = wp.zeros_like(wp.array(basis))
    derivative.eff_mul_m(m, d, out, wp.array(basis))
    metric[:, i] = out.numpy()[world]
  nefc = int(d.nefc.numpy()[world])
  typ, ids, state = (a.numpy()[world] for a in (d.efc.type, d.efc.id, d.efc.state))
  nnz, adr = (a.numpy()[world] for a in (d.efc.J_rownnz, d.efc.J_rowadr))
  col, vals = (a.numpy()[world, 0] for a in (d.efc.J_colind, d.efc.J))
  weights = d.efc.D.numpy()[world]
  group_nrow = m.efq_qH_eq_nrow.numpy()
  offsets = {ConstraintType.EQUALITY: 0, ConstraintType.FRICTION_TENDON: m.neq,
             ConstraintType.FRICTION_DOF: m.neq + m.ntendon}
  for r in range(nefc):
    if typ[r] not in offsets or state[r] != ConstraintState.QUADRATIC:
      continue
    if not group_nrow[offsets[typ[r]] + ids[r]]:
      continue
    row = np.zeros(m.nv)
    row[col[adr[r]:adr[r] + nnz[r]]] = vals[adr[r]:adr[r] + nnz[r]]
    metric += weights[r] * np.outer(row, row)
  return metric


class CgEqualityPrecTest(parameterized.TestCase):
  @parameterized.product(weld=[False, True], tendon=[False, True], friction=[False, True], nworld=[1, 2])
  def test_assembled_and_solve(self, weld, tendon, friction, nworld):
    _, _, m, d = test_data.fixture(xml=_model(weld, tendon, friction), nworld=nworld)
    if nworld == 2:
      active = d.eq_active.numpy()
      active[1, 0] = False
      d.eq_active = wp.array(active, dtype=bool)
    mjw.forward(m, d)
    ctx = solver.create_solver_context(m, d)
    self.assertIsNotNone(ctx.efq_H)
    derivative.eff_equality_prec(m, d, ctx.efq_H, ctx.efq_HLD, ctx.efq_diag_inv, ctx.efq_row0)
    rhs = np.random.default_rng(42).normal(size=(nworld, m.nv)).astype(np.float32)
    result = wp.zeros((nworld, m.nv), dtype=float)
    derivative.eff_solve_equality_prec(m, d, result, wp.array(rhs), ctx.efq_HLD, ctx.efq_diag_inv,
                                      wp.zeros(nworld, dtype=bool))
    for world in range(nworld):
      reference = _reference(m, d, world)
      np.testing.assert_allclose(_dense_layout(m, ctx.efq_H.numpy()[world]), reference, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(result.numpy()[world], np.linalg.solve(reference, rhs[world]), rtol=1e-3, atol=1e-4)
    if nworld == 2:
      self.assertEqual(ctx.efq_row0.numpy()[1, 0], -1)

  def test_deterministic_factor(self):
    _, _, m, d = test_data.fixture(xml=_model(True, True, True))
    m.opt.deterministic |= DeterminismType.ATOMICS
    mjw.forward(m, d)
    ctx = solver.create_solver_context(m, d)
    derivative.eff_equality_prec(m, d, ctx.efq_H, ctx.efq_HLD, ctx.efq_diag_inv, ctx.efq_row0)
    first = ctx.efq_HLD.numpy().copy()
    derivative.eff_equality_prec(m, d, ctx.efq_H, ctx.efq_HLD, ctx.efq_diag_inv, ctx.efq_row0)
    np.testing.assert_array_equal(first, ctx.efq_HLD.numpy())


  def test_sliding_friction_and_done_world(self):
    _, _, m, d = test_data.fixture(xml=_model(False, True, True), nworld=2)
    mjw.forward(m, d)
    typ = d.efc.type.numpy()
    states = d.efc.state.numpy()
    friction = np.flatnonzero(np.isin(typ[0, :int(d.nefc.numpy()[0])],
                                      [ConstraintType.FRICTION_DOF, ConstraintType.FRICTION_TENDON]))
    self.assertGreater(len(friction), 0)
    states[0, friction[0]] = ConstraintState.LINEARPOS
    d.efc.state = wp.array(states, dtype=int)
    ctx = solver.create_solver_context(m, d)
    derivative.eff_equality_prec(m, d, ctx.efq_H, ctx.efq_HLD, ctx.efq_diag_inv, ctx.efq_row0)
    np.testing.assert_allclose(_dense_layout(m, ctx.efq_H.numpy()[0]), _reference(m, d, 0), rtol=1e-5, atol=1e-5)
    rhs = wp.ones((2, m.nv), dtype=float)
    result = wp.full((2, m.nv), 7.0, dtype=float)
    derivative.eff_solve_equality_prec(m, d, result, rhs, ctx.efq_HLD, ctx.efq_diag_inv,
                                      wp.array([False, True], dtype=bool))
    np.testing.assert_array_equal(result.numpy()[1], np.full(m.nv, 7.0))

  def test_dense_jacobian_does_not_activate(self):
    _, _, m, d = test_data.fixture(xml=_model(False, False, False, jacobian="dense"))
    self.assertIsNone(solver.create_solver_context(m, d).efq_H)


if __name__ == "__main__":
  absltest.main()

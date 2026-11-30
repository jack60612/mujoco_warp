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

"""Direct double-precision regressions for CG metric operators."""

from absl.testing import absltest, parameterized
import numpy as np
import warp as wp

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import derivative, solver, support
from mujoco_warp._src.cg_equality_prec_test import _dense_layout, _model, _reference


class CgMetricPrecisionTest(parameterized.TestCase):
  @parameterized.parameters("sparse", "dense")
  def test_mass_and_effective_metric(self, jacobian):
    # Offset one site so the tendon length has a nonzero hinge derivative.
    xml = _model(False, True, True, jacobian=jacobian).replace(
      'name="s2" pos=".1 0 0"', 'name="s2" pos=".1 .1 0"'
    )
    _, _, m, d = test_data.fixture(xml=xml, nworld=2)
    mjw.forward(m, d)

    # Reconstruct the float32 model's matrices independently of the test vector.
    # Basis vectors are exactly representable, while the vector below is not.
    mass = np.empty((d.nworld, m.nv, m.nv))
    metric = np.empty_like(mass)
    for i in range(m.nv):
      basis = np.zeros((d.nworld, m.nv), dtype=np.float64)
      basis[:, i] = 1.0
      vec = wp.array(basis, dtype=wp.float64)
      out = wp.zeros_like(vec)
      support.mul_m(m, d, out, vec)
      mass[:, :, i] = out.numpy()
      derivative.eff_mul_m(m, d, out, vec)
      metric[:, :, i] = out.numpy()

    values = np.array([[1.0 + 2**-30, -0.75 + 2**-29],
                       [-0.5 - 2**-30, 1.25 + 2**-29]], dtype=np.float64)
    vec = wp.array(values, dtype=wp.float64)
    out = wp.zeros_like(vec)
    for matrix in (None, wp.array(mass.astype(np.float32), dtype=wp.float32)):
      support.mul_m(m, d, out, vec, M=matrix)
      np.testing.assert_allclose(out.numpy(), np.einsum("wij,wj->wi", mass, values), rtol=1e-13, atol=1e-14)

    derivative.eff_mul_m(m, d, out, vec)
    np.testing.assert_allclose(out.numpy(), np.einsum("wij,wj->wi", metric, values), rtol=1e-12, atol=1e-13)
    # Verify that this fixture exercises more than the ordinary mass operator.
    self.assertGreater(np.linalg.norm(metric - mass), 1e-8)

    skipped = wp.array([False, True], dtype=bool)
    out.fill_(7.0)
    derivative.eff_mul_m(m, d, out, vec, skip=skipped)
    np.testing.assert_allclose(out.numpy()[0], metric[0] @ values[0], rtol=1e-12, atol=1e-13)
    np.testing.assert_array_equal(out.numpy()[1], np.full(m.nv, 7.0))

  @parameterized.parameters(False, True)
  def test_equality_preconditioner_double_rhs(self, deterministic):
    _, _, m, d = test_data.fixture(xml=_model(False, True, True), nworld=2)
    if deterministic:
      from mujoco_warp._src.types import DeterminismType
      m.opt.deterministic |= DeterminismType.ATOMICS
    mjw.forward(m, d)
    ctx = solver.create_solver_context(m, d)
    self.assertIsNotNone(ctx.efq_H)
    derivative.eff_equality_prec(m, d, ctx.efq_H, ctx.efq_HLD, ctx.efq_diag_inv, ctx.efq_row0)
    for world in range(d.nworld):
      np.testing.assert_allclose(_dense_layout(m, ctx.efq_H.numpy()[world]), _reference(m, d, world),
                                 rtol=1e-5, atol=1e-5)

    done = wp.zeros(d.nworld, dtype=bool)
    inverse = np.empty((d.nworld, m.nv, m.nv))
    for i in range(m.nv):
      basis = np.zeros((d.nworld, m.nv), dtype=np.float64)
      basis[:, i] = 1.0
      vec = wp.array(basis, dtype=wp.float64)
      out = wp.zeros_like(vec)
      derivative.eff_solve_equality_prec(m, d, out, vec, ctx.efq_HLD, ctx.efq_diag_inv, done)
      inverse[:, :, i] = out.numpy()

    rhs = np.array([[1.0 + 2**-30, -0.75 + 2**-29],
                    [-0.5 - 2**-30, 1.25 + 2**-29]], dtype=np.float64)
    vec = wp.array(rhs, dtype=wp.float64)
    out = wp.zeros_like(vec)
    derivative.eff_solve_equality_prec(m, d, out, vec, ctx.efq_HLD, ctx.efq_diag_inv, done)
    np.testing.assert_allclose(out.numpy(), np.einsum("wij,wj->wi", inverse, rhs), rtol=1e-12, atol=1e-12)
    for world in range(d.nworld):
      np.testing.assert_allclose(out.numpy()[world], np.linalg.solve(_reference(m, d, world), rhs[world]),
                                 rtol=1e-3, atol=1e-4)

    out.fill_(7.0)
    derivative.eff_solve_equality_prec(m, d, out, vec, ctx.efq_HLD, ctx.efq_diag_inv,
                                      wp.array([False, True], dtype=bool))
    np.testing.assert_allclose(out.numpy()[0], inverse[0] @ rhs[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(out.numpy()[1], np.full(m.nv, 7.0))


if __name__ == "__main__":
  absltest.main()

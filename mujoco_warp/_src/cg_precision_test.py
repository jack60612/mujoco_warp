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

"""CG uses a double-precision working state without changing public data precision."""

from unittest import mock

from absl.testing import absltest, parameterized
import numpy as np
import warp as wp

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import solver
from mujoco_warp._src.cg_equality_prec_test import _model


class CgPrecisionTest(parameterized.TestCase):
  @parameterized.parameters(1, 2)
  def test_equality_friction_working_precision(self, nworld):
    _, _, m, d = test_data.fixture(xml=_model(False, False, True), nworld=nworld)
    m.opt.tolerance.fill_(1e-8)
    m.opt.iterations = 500
    d.qfrc_applied.assign(np.tile(np.array([0.1, -0.2], dtype=np.float32), (nworld, 1)))
    captured = []
    original = solver._solve

    def capture(model, data, ctx, compact=False):
      original(model, data, ctx, compact=compact)
      captured.append(ctx)

    with mock.patch.object(solver, '_solve', capture):
      mjw.forward(m, d)
    self.assertLen(captured, 1)
    ctx = captured[0]
    for name in ('cg_qacc', 'cg_Ma', 'cg_force', 'cg_qfrc_constraint', 'Jaref', 'grad', 'search', 'alpha'):
      self.assertEqual(getattr(ctx, name).dtype, wp.float64, name)
    self.assertEqual(d.qacc.dtype, wp.float32)
    grad = ctx.grad.numpy()[:, :m.nv]
    scaled = np.linalg.norm(grad, axis=1) * ctx.inertia_scale.numpy()
    self.assertTrue(np.all(scaled < 1e-8), scaled)
    self.assertTrue(np.all(d.solver_niter.numpy() < 500))
    np.testing.assert_array_equal(d.qacc.numpy(), ctx.cg_qacc.numpy().astype(np.float32))


if __name__ == '__main__':
  absltest.main()

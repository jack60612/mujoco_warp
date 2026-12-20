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

import numpy as np
import warp as wp
from absl.testing import absltest

import mujoco_warp as mjw
from mujoco_warp import test_data

_XML = """
<mujoco>
  <option integrator="discrete" solver="CG" timestep="0.002"/>
  <worldbody>
    <geom type="plane" size="1 1 .1"/>
    <body pos="0 0 .09">
      <freejoint/>
      <geom type="sphere" size=".1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""


class DiscreteWarmStateTest(absltest.TestCase):
  def test_initial_step_and_masked_reset(self):
    mjm, mjd, m, d = test_data.fixture(xml=_XML, nworld=2)
    np.testing.assert_array_equal(d.qacc_constraint.numpy(), 0.0)
    np.testing.assert_array_equal(mjw.make_data(mjm, nworld=2).qacc_constraint.numpy(), 0.0)
    np.testing.assert_array_equal(mjw.put_data(mjm, mjd, nworld=2).qacc_constraint.numpy(), 0.0)
    mjw.step(m, d)
    previous = d.qacc_constraint.numpy()
    np.testing.assert_array_equal(previous, d.qacc.numpy() - d.qacc_smooth.numpy())
    self.assertGreater(np.abs(previous).max(), 0.0)
    mjw.reset_data(m, d, reset=wp.array([True, False], dtype=bool))
    after = d.qacc_constraint.numpy()
    np.testing.assert_array_equal(after[0], 0.0)
    np.testing.assert_array_equal(after[1], previous[1])
    mjw.reset_data(m, d)
    np.testing.assert_array_equal(d.qacc_constraint.numpy(), 0.0)

  def test_implicitfast_does_not_update_state(self):
    _, _, m, d = test_data.fixture(xml=_XML.replace('integrator="discrete"', 'integrator="implicitfast"'))
    d.qacc_constraint.fill_(3.0)
    mjw.step(m, d)
    np.testing.assert_array_equal(d.qacc_constraint.numpy(), 3.0)

  def test_skipped_smooth_acceleration_clears_state(self):
    _, _, m, d = test_data.fixture(xml=_XML.replace('solver="CG"', 'solver="Newton"'))
    m.opt.run_qacc_smooth = False
    d.qacc_constraint.fill_(3.0)
    mjw.step(m, d)
    np.testing.assert_array_equal(d.qacc_constraint.numpy(), 0.0)

  def test_captured_steps_and_reset(self):
    if not wp.get_device().is_cuda:
      self.skipTest("CUDA graph capture requires a CUDA device")
    _, _, m, d = test_data.fixture(xml=_XML, nworld=2)
    _, _, m_eager, d_eager = test_data.fixture(xml=_XML, nworld=2)
    mask = wp.array([True, False], dtype=bool)
    mjw.step(m, d)
    mjw.step(m_eager, d_eager)
    with wp.ScopedCapture() as capture:
      mjw.reset_data(m, d, reset=mask)
      mjw.step(m, d)
    for _ in range(3):
      wp.capture_launch(capture.graph)
      mjw.reset_data(m_eager, d_eager, reset=mask)
      mjw.step(m_eager, d_eager)
      np.testing.assert_allclose(d.qacc_constraint.numpy(), d_eager.qacc_constraint.numpy(), rtol=1e-5, atol=1e-6)
      np.testing.assert_array_equal(d.qacc_constraint.numpy(), d.qacc.numpy() - d.qacc_smooth.numpy())


if __name__ == "__main__":
  absltest.main()

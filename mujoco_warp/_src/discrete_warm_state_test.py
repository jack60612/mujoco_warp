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

import mujoco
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


class GeneralizedAlphaSpringTest(absltest.TestCase):
  """Passive springs of the discrete integrator without numerical damping."""

  _SPRINGS = {
    "joint": ('<joint name="j" type="slide" axis="1 0 0" stiffness="{k}" damping="{b}"/>', ""),
    "tendon": (
      '<joint name="j" type="slide" axis="1 0 0"/>',
      '<tendon><fixed stiffness="{k}" damping="{b}"><joint joint="j" coef="1"/></fixed></tendon>',
    ),
    "passive_actuator": (
      '<joint name="j" type="slide" axis="1 0 0"/>',
      '<actuator><general joint="j" gainprm="0" biastype="affine" biasprm="0 -{k} -{b}"/></actuator>',
    ),
    "servo": (
      '<joint name="j" type="slide" axis="1 0 0"/>',
      '<actuator><general joint="j" gainprm="{k}" biastype="affine" biasprm="0 -{k} -{b}"/></actuator>',
    ),
  }

  def _energy_ratio(self, spring: str, alpha: bool, omega: float, zeta: float, steps: int) -> float:
    joint, extra = (text.format(k=omega**2, b=2 * zeta * omega) for text in self._SPRINGS[spring])
    xml = f"""
    <mujoco>
      <option timestep="0.002" integrator="discrete" gravity="0 0 0"/>
      <worldbody><body>{joint}<geom type="sphere" size=".1" mass="1"/></body></worldbody>
      {extra}
    </mujoco>
    """
    mjm = mujoco.MjModel.from_xml_string(xml)
    mjd = mujoco.MjData(mjm)
    mjd.qpos[0] = 0.01
    m, d = mjw.put_model(mjm), mjw.put_data(mjm, mjd)
    m.opt.generalized_alpha_springs = alpha
    position, velocity = [], []
    for _ in range(steps):
      mjw.step(m, d)
      position.append(float(d.qpos.numpy()[0, 0]))
      velocity.append(float(d.qvel.numpy()[0, 0]))
    q, v = np.asarray(position), np.asarray(velocity)
    # Velocities sit half a step before positions.
    middle = q - 0.5 * 0.002 * v
    energy = 0.5 * v**2 + 0.5 * omega**2 * middle**2
    return float(energy[-1] / energy[0])

  def test_resolved_springs_conserve_energy_and_unresolved_ones_settle(self):
    for spring in ("joint", "tendon", "passive_actuator"):
      with self.subTest(spring=spring):
        self.assertAlmostEqual(self._energy_ratio(spring, True, 10.0, 0.0, 1000), 1.0, delta=2e-3)
        self.assertLess(self._energy_ratio(spring, True, 1e4, 0.0, 50), 1e-6)

  def test_authored_damping_is_recovered(self):
    omega, zeta, steps = 15.0, 0.013, 2000
    expected = np.exp(-2 * zeta * omega * 0.002 * (steps - 1))
    for spring in ("joint", "tendon", "passive_actuator"):
      with self.subTest(spring=spring):
        self.assertAlmostEqual(self._energy_ratio(spring, True, omega, zeta, steps) / expected, 1.0, delta=0.05)
        self.assertLess(self._energy_ratio(spring, False, omega, zeta, steps), 0.5 * expected)

  def test_unresolved_springs_never_return_more_speed(self):
    # A cable that goes slack, or a contact that opens, keeps whatever speed the spring returned.
    joint = '<joint name="j" type="slide" axis="1 0 0"{spring}/>'
    cable = (
      """<tendon><spatial stiffness="{k}" springlength="0 1"><site site="anchor"/><site site="ball"/></spatial></tendon>"""
    )
    for name, spring, extra in (("joint", ' stiffness="{k}"', ""), ("cable", "", cable)):
      for k in (1e4, 1e6, 1e9):
        with self.subTest(spring=name, stiffness=k):
          xml = f"""
          <mujoco>
            <option timestep="0.002" integrator="discrete" gravity="0 0 0"/>
            <worldbody>
              <site name="anchor" pos="-1 0 0"/>
              <body>{joint.format(spring=spring.format(k=k))}<geom type="sphere" size=".1" mass="1"/><site name="ball"/></body>
            </worldbody>
            {extra.format(k=k)}
          </mujoco>
          """
          mjm = mujoco.MjModel.from_xml_string(xml)
          for start in (-1e-3, -1e-4, 0.0):
            mjd = mujoco.MjData(mjm)
            mjd.qpos[0], mjd.qvel[0] = start, 1.0
            if name == "joint":
              mjd.qpos[0] = 0.0
            m, d = mjw.put_model(mjm), mjw.put_data(mjm, mjd)
            m.opt.generalized_alpha_springs = True
            for _ in range(30):
              mjw.step(m, d)
              self.assertLessEqual(abs(float(d.qvel.numpy()[0, 0])), 1.005)

  def test_controlled_actuators_keep_backward_euler(self):
    self.assertEqual(self._energy_ratio("servo", True, 100.0, 0.1, 50), self._energy_ratio("servo", False, 100.0, 0.1, 50))

  def test_other_integrators_are_rejected(self):
    mjm = mujoco.MjModel.from_xml_string("<mujoco><worldbody><body><freejoint/><geom size='.1'/></body></worldbody></mujoco>")
    m, d = mjw.put_model(mjm), mjw.make_data(mjm)
    m.opt.generalized_alpha_springs = True
    with self.assertRaises(NotImplementedError):
      mjw.step(m, d)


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

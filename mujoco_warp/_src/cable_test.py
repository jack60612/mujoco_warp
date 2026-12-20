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

"""Pull-only cable forces, derivatives, and coupled discrete dynamics."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import derivative
from mujoco_warp._src.types import DeterminismType
from mujoco_warp._src.types import DisableBit


_CABLE = """
<mujoco>
  <option integrator="discrete" timestep=".01" gravity="0 0 0" solver="Newton"/>
  <worldbody>
    <site name="anchor"/>
    <body>
      <joint type="slide" axis="1 0 0"/>
      <geom type="sphere" size=".01" mass="1" contype="0" conaffinity="0"/>
      <site name="end"/>
    </body>
  </worldbody>
  <tendon>
    <spatial name="cable" stiffness="100 40 5" damping="10 2 1" springlength="0 1">
      <site site="anchor"/><site site="end"/>
    </spatial>
  </tendon>
  <actuator><general tendon="cable" damping="3 1 .5" gainprm="2"/></actuator>
</mujoco>
"""


class CableTest(parameterized.TestCase):
  @parameterized.product(
    length=(0.9, 1.1),
    velocity=(-0.2, 0.2),
    disableflags=(0, DisableBit.SPRING, DisableBit.DAMPER, DisableBit.SPRING | DisableBit.DAMPER),
  )
  def test_discrete_forces_and_inverse(self, length, velocity, disableflags):
    mjm, mjd, m, d = test_data.fixture(xml=_CABLE, overrides={"opt.disableflags": disableflags})
    qpos = np.array([[length]], dtype=np.float32)
    qvel = np.array([[velocity]], dtype=np.float32)
    ctrl = np.array([[0.3]], dtype=np.float32)
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    d.ctrl.assign(ctrl)
    mjd.qpos[:], mjd.qvel[:], mjd.ctrl[:] = qpos[0], qvel[0], ctrl[0]
    mujoco.mj_forward(mjm, mjd)
    mujoco.mj_rnePostConstraint(mjm, mjd)
    mjw.forward(m, d)
    mjw.rne_postconstraint(m, d)
    for name in ("qfrc_spring", "qfrc_damper", "qfrc_actuator", "qfrc_passive", "qacc_smooth", "efm_c", "cfrc_ext"):
      np.testing.assert_allclose(getattr(d, name).numpy()[0], getattr(mjd, name), rtol=4e-5, atol=4e-5, err_msg=name)
    ts = np.zeros(mjm.ntendon)
    ts[mjd.efm_tid[: mjd.nefmT]] = mjd.efm_ts[: mjd.nefmT]
    np.testing.assert_allclose(d.efm_ts.numpy()[0], ts, rtol=4e-5, atol=4e-6)
    if length < 1 or disableflags & DisableBit.SPRING:
      self.assertEqual(d.qfrc_passive.numpy()[0, 0], 0.0)
      self.assertEqual(d.efm_ts.numpy()[0, 0], 0.0)

    acceleration = np.array([[0.7]], dtype=np.float32)
    d.qacc.assign(acceleration)
    mjd.qacc[:] = acceleration[0]
    mujoco.mj_inverse(mjm, mjd)
    mjw.inverse(m, d)
    np.testing.assert_allclose(d.qfrc_inverse.numpy()[0], mjd.qfrc_inverse, rtol=4e-5, atol=4e-5)

  @parameterized.parameters(-0.4, 0.4)
  def test_discrete_derivatives_by_finite_difference(self, velocity):
    mjm, _, m, d = test_data.fixture(xml=_CABLE)
    h = mjm.opt.timestep

    def forces(x, v):
      d.qpos.assign(np.array([[x]], dtype=np.float32))
      d.qvel.assign(np.array([[v]], dtype=np.float32))
      mjw.forward(m, d)
      return float(d.qfrc_passive.numpy()[0, 0])

    forces(1.2, velocity)
    ts = float(d.efm_ts.numpy()[0, 0])
    k = -float(d.efm_c.numpy()[0, 0]) / (h * velocity)
    b = (ts - h * h * k) / h
    eps = 0.001
    k_fd = -(forces(1.2 + eps, velocity) - forces(1.2 - eps, velocity)) / (2 * eps)
    b_fd = -(forces(1.2, velocity + eps) - forces(1.2, velocity - eps)) / (2 * eps)
    np.testing.assert_allclose([k, b], [k_fd, b_fd], rtol=2e-3, atol=2e-3)

  @parameterized.product(length=(0.9, 1.15), velocity=(-0.3, 0.3), spring_disabled=(False, True))
  def test_implicit_velocity_derivative(self, length, velocity, spring_disabled):
    mjm, mjd, m, d = test_data.fixture(
      xml=_CABLE.replace('integrator="discrete"', 'integrator="implicitfast"'),
      overrides={"opt.disableflags": DisableBit.SPRING if spring_disabled else 0},
    )
    qpos = np.array([[length]], dtype=np.float32)
    qvel = np.array([[velocity]], dtype=np.float32)
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    mjd.qpos[:], mjd.qvel[:] = qpos[0], qvel[0]
    mjw.forward(m, d)
    out = wp.zeros((1, m.nC), dtype=float)
    derivative.deriv_smooth_vel(m, d, out)
    mujoco.mj_step(mjm, mjd)
    expected = mjd.M - mjm.opt.timestep * mjd.qDeriv[mjm.mapD2M]
    np.testing.assert_allclose(out.numpy()[0], expected, rtol=4e-5, atol=4e-5)

  @parameterized.product(velocity=(-0.3, 0.3), deterministic=(False, True))
  def test_cross_tree_discrete_metric_and_acceleration(self, velocity, deterministic):
    xml = """
    <mujoco>
      <option integrator="discrete" timestep=".01" gravity="0 0 0" solver="Newton"/>
      <worldbody>
        <body><joint type="slide" axis="1 0 0"/><geom size=".01" mass="1" contype="0" conaffinity="0"/><site name="a"/></body>
        <body pos="1.2 0 0"><joint type="slide" axis="1 0 0"/><geom size=".01" mass="2" contype="0" conaffinity="0"/><site name="b"/></body>
      </worldbody>
      <tendon><spatial stiffness="100 40 5" damping="10 2 1" springlength="0 1"><site site="a"/><site site="b"/></spatial></tendon>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)
    if deterministic:
      m.opt.deterministic = DeterminismType.ALL
    qvel = np.array([[0.0, velocity]], dtype=np.float32)
    d.qvel.assign(qvel)
    mjd.qvel[:] = qvel[0]
    mjd.qfrc_applied[:] = [0.2, -0.4]
    d.qfrc_applied.assign(np.array([[0.2, -0.4]], dtype=np.float32))
    mujoco.mj_forward(mjm, mjd)
    mjw.forward(m, d)
    self.assertTrue(m.efm_qH_coupled)
    np.testing.assert_allclose(d.qacc_smooth.numpy()[0], mjd.qacc_smooth, rtol=5e-5, atol=5e-5)
    ts = float(mjd.efm_ts[0])
    expected = np.diag([1.0, 2.0]) + ts * np.array([[1.0, -1.0], [-1.0, 1.0]])
    columns = []
    for i in range(2):
      unit = wp.array(np.eye(2, dtype=np.float32)[i:i + 1], dtype=float)
      out = wp.zeros((1, 2), dtype=float)
      derivative.eff_mul_m(m, d, out, unit)
      columns.append(out.numpy()[0])
    np.testing.assert_allclose(np.stack(columns, axis=1), expected, rtol=5e-5, atol=5e-6)

  @parameterized.product(length=(0.9, 1.1), speed_sign=(-1.0, 1.0), spring_disabled=(False, True), use_csr=(False, True))
  def test_free_body_implicit_cable(self, length, speed_sign, spring_disabled, use_csr):
    xml = f"""
    <mujoco>
      <option integrator="implicitfast" timestep=".002" gravity="0 0 0"/>
      <worldbody>
        <site name="anchor" pos="0 0 0"/>
        <body pos="{length} 0 0"><freejoint/><geom type="box" size=".1 .05 .03" mass="1" contype="0" conaffinity="0"/>
          <site name="tip" pos="0 .1 0"/>
        </body>
      </worldbody>
      <tendon><spatial stiffness="100" damping="10 2 1" springlength="0 1"><site site="anchor"/><site site="tip"/></spatial></tendon>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, overrides={"opt.disableflags": DisableBit.SPRING if spring_disabled else 0})
    qvel = speed_sign * np.array([[0.3, -0.2, 0.1, 0.4, -0.3, 0.5]], dtype=np.float32)
    d.qvel.assign(qvel)
    mjd.qvel[:] = qvel[0]
    if use_csr:
      m.M_elemid = wp.empty((0, 0), dtype=int)
    mjw.step(m, d)
    mujoco.mj_step(mjm, mjd)
    np.testing.assert_allclose(d.qvel.numpy()[0], mjd.qvel, rtol=2e-4, atol=2e-4)

  @parameterized.parameters(-3000.0, 3000.0)
  def test_cable_tension_saturates_without_pushing(self, velocity):
    mjm, mjd, m, d = test_data.fixture(xml=_CABLE)
    d.qpos.assign(np.array([[1.1]], dtype=np.float32))
    d.qvel.assign(np.array([[velocity]], dtype=np.float32))
    mjd.qpos[:] = [np.float32(1.1)]
    mjd.qvel[:] = [np.float32(velocity)]
    mujoco.mj_forward(mjm, mjd)
    mjw.forward(m, d)
    force = float(d.qfrc_passive.numpy()[0, 0])
    spring = -float(d.qfrc_spring.numpy()[0, 0])
    self.assertGreaterEqual(-force, 0.0)
    self.assertLessEqual(-force, 3.0 * spring)
    np.testing.assert_allclose(force, mjd.qfrc_passive[0], rtol=5e-5, atol=5e-5)

  @parameterized.parameters(0, DisableBit.ACTUATION)
  def test_runtime_ranges_change_cable_classification(self, disableflags):
    mjm, mjd, m, d = test_data.fixture(
      xml=_CABLE, nworld=2, overrides={"opt.disableflags": disableflags}, batch_sizes={"tendon_lengthspring": 2}
    )
    qpos = np.array([[1.1], [1.1]], dtype=np.float32)
    qvel = np.array([[0.3], [0.3]], dtype=np.float32)
    ctrl = np.array([[0.2], [0.2]], dtype=np.float32)
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    d.ctrl.assign(ctrl)
    for ranges in (([0.0, 1.2], [0.2, 1.2]), ([0.2, 1.2], [0.0, 1.2])):
      m.tendon_lengthspring.assign(np.array([[ranges[0]], [ranges[1]]], dtype=np.float32))
      mjw.forward(m, d)
      for world in range(2):
        mjm.tendon_lengthspring[0] = ranges[world]
        mjd.qpos[:], mjd.qvel[:], mjd.ctrl[:] = qpos[world], qvel[world], ctrl[world]
        mujoco.mj_forward(mjm, mjd)
        for name in ("qfrc_spring", "qfrc_damper", "qfrc_actuator", "qacc_smooth"):
          np.testing.assert_allclose(getattr(d, name).numpy()[world], getattr(mjd, name), rtol=4e-5, atol=4e-5)

  def test_batched_plastic_cable_ranges(self):
    xml = _CABLE.replace('springlength="0 1"', 'springlength="0 1" springyield="0.05"')
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=2)
    padr = mjm.tendon_plasticadr[0]
    self.assertGreaterEqual(padr, 0)
    qpos = np.array([[1.1], [1.1]], dtype=np.float32)
    qvel = np.array([[0.3], [-0.3]], dtype=np.float32)
    plastic = np.tile(mjd.plastic, (2, 1)).astype(np.float32)
    plastic[0, padr + 1], plastic[1, padr + 1] = 1.0, 1.2
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    d.plastic.assign(plastic)
    mjw.forward(m, d)
    for world in range(2):
      mjd.qpos[:], mjd.qvel[:], mjd.plastic[:] = qpos[world], qvel[world], plastic[world]
      mujoco.mj_forward(mjm, mjd)
      np.testing.assert_allclose(d.qfrc_passive.numpy()[world], mjd.qfrc_passive, rtol=4e-5, atol=4e-5)
      ts = np.zeros(mjm.ntendon)
      ts[mjd.efm_tid[: mjd.nefmT]] = mjd.efm_ts[: mjd.nefmT]
      np.testing.assert_allclose(d.efm_ts.numpy()[world], ts, rtol=4e-5, atol=4e-6)

  def test_implicit_batched_plastic_cable_ranges(self):
    xml = _CABLE.replace('integrator="discrete"', 'integrator="implicitfast"')
    xml = xml.replace('springlength="0 1"', 'springlength="0 1" springyield="0.05"')
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=2)
    padr = mjm.tendon_plasticadr[0]
    qpos = np.array([[1.1], [1.1]], dtype=np.float32)
    qvel = np.array([[0.3], [-0.3]], dtype=np.float32)
    plastic = np.tile(mjd.plastic, (2, 1)).astype(np.float32)
    plastic[0, padr + 1], plastic[1, padr + 1] = 1.0, 1.2
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    d.plastic.assign(plastic)
    mjw.forward(m, d)
    out = wp.zeros((2, m.nC), dtype=float)
    derivative.deriv_smooth_vel(m, d, out)
    actual = out.numpy()
    for world in range(2):
      mjd.qpos[:], mjd.qvel[:], mjd.plastic[:] = qpos[world], qvel[world], plastic[world]
      mujoco.mj_step(mjm, mjd)
      expected = mjd.M - mjm.opt.timestep * mjd.qDeriv[mjm.mapD2M]
      np.testing.assert_allclose(actual[world], expected, rtol=4e-5, atol=4e-5)

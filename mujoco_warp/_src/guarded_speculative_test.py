# Copyright 2026 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import unittest
from pathlib import Path

import mujoco
import numpy as np
import warp as wp
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp._src.types import ContactType
from mujoco_warp._src.types import DeterminismType
from mujoco_warp._src.types import IntegratorType


def _sphere(*, radius=0.05, gap=1e-5, gravity=-9.81, stack=False, sleep=False):
  upper = (
    f'<body pos="0 0 {3 * radius + gap - 1e-5}"><joint type="slide"/><geom type="sphere" size="{radius}"/></body>'
    if stack
    else ""
  )
  return mujoco.MjModel.from_xml_string(f'''<mujoco>
  <option integrator="discrete" timestep=".002" gravity="0 0 {gravity}" solver="Newton" iterations="500"
          tolerance="1e-8" cone="elliptic" sleep_tolerance=".01">
    <flag speculative="enable" sleep="{"enable" if sleep else "disable"}"/>
  </option>
  <default><geom mass=".05" condim="3" solref=".00832976938 .24634015786" solimp=".95 .95 .001 .5 2"
                 friction=".505 0 0"/></default>
  <worldbody>
    <geom type="plane" size="1 1 .1"/>
    <body pos="0 0 {radius + gap}">
      <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 0 1"/>
      <geom type="sphere" size="{radius}"/>
    </body>
    {upper}
  </worldbody>
  </mujoco>''')


def _data(m, d, nworld=1):
  wm = mjw.put_model(m)
  wd = mjw.put_data(m, d, nworld=nworld, nconmax=32, njmax=32)
  return wm, wd


class GuardedSpeculativeTest(parameterized.TestCase):
  @parameterized.named_parameters(
    ("tangential", 1.0, 0.0, 9.81, 0.0),
    ("opening", 1.0, 0.001, 9.81, 0.0),
    ("opening_zero_gravity", 0.0, 0.01, 0.0, 0.0),
    ("closing_without_crossing", 0.0, 0.0, -9.81, 0.05 * 7.81),
  )
  def test_clear_trajectory_has_no_force(self, vx, vz, gravity, applied):
    m = _sphere(gravity=gravity)
    d = mujoco.MjData(m)
    d.qvel[:] = vx, vz
    d.qfrc_applied[1] = applied
    expected = vz + m.opt.timestep * (gravity + applied / 0.05)
    self.assertGreater(1e-5 + m.opt.timestep * expected, 0.0)
    with wp.ScopedDevice("cpu"):
      wm, wd = _data(m, d)
      mjw.step(wm, wd)
    self.assertEqual(int(np.count_nonzero(wd.contact.efc_address.numpy()[0] >= 0)), 1)
    np.testing.assert_allclose(wd.efc.force.numpy()[0, 0], 0.0, atol=1e-6)
    np.testing.assert_allclose(wd.qvel.numpy()[0], (vx, expected), atol=1e-7)

  def test_preview_brakes_only_the_world_that_would_close(self):
    m = _sphere()
    d = mujoco.MjData(m)
    d.qvel[0] = 0.1
    with wp.ScopedDevice("cpu"):
      wm, wd = _data(m, d, nworld=2)
      wm.opt.run_qacc_smooth = False
      wd.qfrc_applied.assign(np.array([[0.0, 0.0], [0.0, 0.05 * 9.81]], dtype=np.float32))
      mjw.step(wm, wd)
    v = wd.qvel.numpy()
    self.assertLess(float(v[0, 0]), 0.095)
    np.testing.assert_allclose(v[1], [0.1, 0.0], atol=1e-7)

  @parameterized.named_parameters(("floor", False), ("moving_support", True))
  def test_projected_witness_does_not_brake_a_clear_step(self, moving_support):
    floor = '<geom name="support" type="plane" size="1 1 .1"/>'
    if moving_support:
      floor = """<body pos="0 0 -.1" gravcomp="1">
        <joint type="slide" axis="0 0 1"/>
        <geom name="support" type="box" size=".5 .5 .1" mass="1"/>
      </body>"""
    model = mujoco.MjModel.from_xml_string(f"""<mujoco>
      <option integrator="discrete" timestep=".002" cone="elliptic" tolerance="1e-8">
        <flag speculative="enable"/>
      </option>
      <worldbody>
        {floor}
        <body name="root" pos="0 0 .050037">
          <freejoint/>
          <geom name="ball" size=".05" mass=".05" friction=".505"/>
          <body pos="0 0 -.02">
            <joint axis="0 0 1"/>
            <inertial pos="0 0 0" mass=".05" diaginertia=".00005 .00005 .00005"/>
          </body>
        </body>
      </worldbody>
    </mujoco>""")
    data = mujoco.MjData(model)
    if moving_support:
      data.qvel[0] = 0.001
    root_dof = model.body("root").dofadr[0]
    data.qvel[[root_dof, root_dof + 4]] = [0.1, 25.0]
    with wp.ScopedDevice("cpu"):
      wm, wd = _data(model, data)
      mjw.step(wm, wd)
      self.assertEqual(int(wd.contact.dim.numpy()[0]), 1)
      wm.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
      wd = mjw.put_data(model, data, nconmax=32, njmax=32)
      mjw.step(wm, wd)
    data.qpos[:] = wd.qpos.numpy()[0]
    mujoco.mj_kinematics(model, data)
    support_z = data.geom("support").xpos[2] + (0.1 if moving_support else 0.0)
    self.assertGreater(data.geom("ball").xpos[2] - 0.05, support_z)

  def test_inverse_recovers_applied_load_under_preview_friction(self):
    model = _sphere()
    data = mujoco.MjData(model)
    data.qvel[0] = 0.1
    with wp.ScopedDevice("cpu"):
      wm, wd = _data(model, data)
      mjw.forward(wm, wd)
      self.assertLess(float(wd.qacc.numpy()[0, 0]), -1.0)
      mjw.inverse(wm, wd)
    np.testing.assert_allclose(wd.qfrc_inverse.numpy()[0], [0.0, 0.0], atol=5e-5)

  def test_preview_workspace_is_ready_before_first_forward(self):
    model = _sphere()
    with wp.ScopedDevice("cpu"):
      for data in (mjw.make_data(model), mjw.put_data(model, mujoco.MjData(model))):
        self.assertEqual(data._guard_friction.reference.shape, (data.naconmax,))

  def test_unloaded_grazing_does_not_generate_impulse(self):
    model = _sphere(gap=0.0, gravity=0.0)
    data = mujoco.MjData(model)
    data.qvel[0] = 0.1
    with wp.ScopedDevice("cpu"):
      wm, wd = _data(model, data)
      mjw.step(wm, wd)
    np.testing.assert_allclose(wd.qvel.numpy()[0], [0.1, 0.0], atol=1e-7)

  def test_preview_gate_switches_without_touching_a_world_with_no_preview(self):
    model = _sphere()
    data = mujoco.MjData(model)
    data.qvel[0] = 0.1
    with wp.ScopedDevice("cpu"):
      wm, wd = _data(model, data, nworld=2)
      wm.opt.run_qacc_smooth = False
      initial_q = wd.qpos.numpy().copy()
      initial_q[1, 1] = 0.01
      initial_v = wd.qvel.numpy().copy()
      for force, braking in [(0.0, True), (0.05 * 9.81, False), (0.0, True)]:
        wd.qpos.assign(initial_q)
        wd.qvel.assign(initial_v)
        wd.qacc_smooth.fill_(123.0)
        wd.qfrc_applied.assign(np.array([[0.0, force], [0.0, 0.0]], dtype=np.float32))
        mjw.step(wm, wd)
        np.testing.assert_array_equal(wd.qacc_smooth.numpy()[1], [123.0, 123.0])
        actual = wd.qvel.numpy()
        np.testing.assert_allclose(actual[1], [0.1, -0.002 * 9.81], atol=1e-7)
        if braking:
          self.assertLess(float(actual[0, 0]), 0.095)
        else:
          np.testing.assert_allclose(actual[0], [0.1, 0.0], atol=1e-7)

  def test_exported_island_maps_do_not_include_inert_slots(self):
    model = _sphere(gravity=9.81, sleep=True, stack=True)
    data = mujoco.MjData(model)
    data.qvel[0] = 0.1
    with wp.ScopedDevice("cpu"):
      wm, wd = _data(model, data)
      mjw.forward(wm, wd)
    result = mujoco.MjData(model)
    mjw.get_data_into(result, model, wd)
    self.assertGreater(result.nisland, 0)
    self.assertEqual(int(result.island_nefc.sum()), result.nefc)
    np.testing.assert_array_equal(result.map_efc2iefc[result.map_iefc2efc], np.arange(result.nefc))

  @parameterized.named_parameters(("compressed", -1e-5), ("preview", 1e-5))
  def test_inverse_regularizes_damped_contact_once(self, gap):
    model = _sphere(gap=gap)
    model.dof_damping[1] = 25.0
    data = mujoco.MjData(model)
    with wp.ScopedDevice("cpu"):
      wm, wd = _data(model, data)
      mjw.forward(wm, wd)
      forward_diag = wd.efc.D.numpy()[0, 0].copy()
      mjw.inverse(wm, wd)
    np.testing.assert_equal(wd.efc.D.numpy()[0, 0], forward_diag)
    np.testing.assert_allclose(wd.qfrc_inverse.numpy()[0], [0.0, 0.0], atol=5e-5)

  def test_rotating_hinge_clears_the_moving_support(self):
    model = mujoco.MjModel.from_xml_string("""<mujoco>
      <option integrator="discrete" timestep=".002" cone="elliptic"><flag speculative="enable"/></option>
      <worldbody>
        <body pos="0 0 .15001" gravcomp="1">
          <joint axis="0 1 0"/><geom pos="0 0 -.1" size=".05" mass=".05"/>
        </body>
        <body pos="0 0 -.1" gravcomp="1">
          <joint type="slide" axis="0 0 1"/><geom type="box" size="1 1 .1" mass="1"/>
        </body>
      </worldbody>
    </mujoco>""")
    data = mujoco.MjData(model)
    data.qvel[:] = [10.0, 0.01]
    with wp.ScopedDevice("cpu"):
      wm, wd = _data(model, data)
      mjw.step(wm, wd)
    self.assertTrue(wd.contact.type.numpy()[0] & ContactType.ACCELERATION_PREVIEW)
    self.assertEqual(wd.contact.dim.numpy()[0], 1)
    np.testing.assert_allclose(wd.qvel.numpy()[0], [10.0, 0.01], atol=5e-6)

  def test_discrete_preview_after_live_integrator_change(self):
    model = _sphere(gravity=9.81, gap=0.0)
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    data = mujoco.MjData(model)
    data.qvel[0] = 0.1
    with wp.ScopedDevice("cpu"):
      wm, wd = _data(model, data)
      wm.opt.integrator = IntegratorType.DISCRETE
      mjw.step(wm, wd)
    self.assertTrue(wd.contact.type.numpy()[0] & ContactType.ACCELERATION_PREVIEW)
    self.assertEqual(wd.contact.dim.numpy()[0], 1)
    np.testing.assert_allclose(wd.qvel.numpy()[0], [0.1, 9.81 * 0.002], atol=1e-7)

  @parameterized.named_parameters(("fast", 1.0), ("slow", 0.05), ("twig", None))
  def test_continuous_preview_does_not_add_energy(self, speed):
    if speed is None:
      model = mujoco.MjModel.from_xml_string("""<mujoco>
        <option integrator="discrete" timestep=".002" cone="elliptic" iterations="100" tolerance="1e-8">
          <flag speculative="enable"/>
        </option>
        <default>
          <geom friction=".505 .001 .0001" solref=".00832976938 .24634015786" solimp=".95 .95 .001 .5 2"/>
        </default>
        <worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body pos="0 0 .034" quat=".9987503 0 .0499792 0">
            <freejoint/>
            <geom type="capsule" size=".009 .09" quat=".70710678 0 .70710678 0" mass=".045"/>
            <body pos=".075 0 0">
              <joint axis="0 1 0" damping=".0008"/>
              <geom size=".012" mass=".005" contype="0" conaffinity="0"/>
            </body>
          </body>
        </worldbody>
      </mujoco>""")
      data = mujoco.MjData(model)
      data.qvel[:] = [0.11, 0.0, -0.5, 0.0, 4.0, 0.0, 0.0]
    else:
      model = _sphere()
      data = mujoco.MjData(model)
      data.qvel[0] = speed

    def energy():
      mujoco.mj_fwdPosition(model, data)
      mujoco.mj_fwdVelocity(model, data)
      mujoco.mj_energyPos(model, data)
      mujoco.mj_energyVel(model, data)
      return float(data.energy.sum())

    initial = energy()
    peak = initial
    with wp.ScopedDevice("cpu"):
      wm, wd = _data(model, data)
      for _ in range(350):
        mjw.step(wm, wd)
        data.qpos[:] = wd.qpos.numpy()[0]
        data.qvel[:] = wd.qvel.numpy()[0]
        final = energy()
        peak = max(peak, final)
    # The twig's first unconstrained tick changes computed energy by a few float32 ULPs.
    self.assertLessEqual(peak, initial * (1.0 + 8.0 * np.finfo(np.float32).eps))
    self.assertLess(final, initial)

  def test_acceleration_only_first_impact_and_inverse(self):
    m = _sphere()
    d = mujoco.MjData(m)
    with wp.ScopedDevice("cpu"):
      wm, wd = _data(m, d, nworld=2)
      wd.qfrc_applied.assign(np.array([[0.0, 0.0], [0.0, 0.05 * 9.81]], dtype=np.float32))
      mjw.forward(wm, wd)
      forces = wd.efc.force.numpy()[:, 0]
      self.assertBetween(float(forces[0]), 0.33, 0.4)
      self.assertAlmostEqual(float(forces[1]), 0.0, places=6)
      mjw.inverse(wm, wd)
      np.testing.assert_allclose(wd.qfrc_inverse.numpy()[:, 1], [0.0, 0.05 * 9.81], atol=5e-5)

  def test_loaded_fork_settles_at_two_milliseconds(self):
    m = mujoco.MjModel.from_xml_path(str(Path(__file__).parents[1] / "test_data" / "discrete_recontact.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    d.xfrc_applied[m.body("loaded").id] = (
      -1.6468930579,
      -0.2777401102,
      -9.7216484158,
      0.6479637075,
      0.2940168039,
      -0.1549078629,
    )
    with wp.ScopedDevice("cpu"):
      wm, wd = _data(m, d)
      # The unguarded witness never drops below 1 rad/s in the final 0.5 s.
      # Test the whole late window, not a single favourable phase sample.
      peak = 0.0
      for i in range(1000):
        mjw.step(wm, wd)
        if i >= 750:
          peak = max(peak, float(np.linalg.norm(wd.qvel.numpy()[0])))
      self.assertLess(peak, 0.04)
      self.assertEqual(int(wd.overflow.numpy()[0]), 0)

  @parameterized.product(device=("cpu", "cuda:0"), generalized_alpha_springs=(False, True))
  def test_zero_gravity_spring_recontact_settles(self, device, generalized_alpha_springs):
    if device == "cuda:0" and not wp.is_cuda_available():
      self.skipTest("CUDA device required")
    fixture = Path(__file__).parents[1] / "test_data" / "discrete_recontact_zero_gravity.xml"
    m = mujoco.MjModel.from_xml_path(str(fixture))
    d = mujoco.MjData(m)
    dof = int(m.joint("twig").dofadr[0])
    with wp.ScopedDevice(device):
      wm, wd = _data(m, d)
      wm.opt.generalized_alpha_springs = generalized_alpha_springs
      if device == "cuda:0":
        with wp.ScopedCapture(force_module_load=True) as cap:
          mjw.step(wm, wd)
      peak = 0.0
      # Without backward Euler's damping the twig rings down physically, as at a 0.1 ms step.
      settle, steps = (400, 500) if generalized_alpha_springs else (150, 250)
      for i in range(steps):
        if device == "cuda:0":
          wp.capture_launch(cap.graph)
        else:
          mjw.step(wm, wd)
        if i >= settle:
          peak = max(peak, float(abs(wd.qvel.numpy()[0, dof])) * 0.115)
      # Without a separated guard the tip keeps moving at 20 mm/s at 83 Hz.
      # The resting fixture may still have an ordinary compressed contact.
      self.assertLess(peak, 0.0001)
      self.assertEqual(int(wd.overflow.numpy()[0]), 0)

  def test_resting_stack_keeps_weight_support(self):
    m = _sphere(gap=-1e-5, stack=True)
    d = mujoco.MjData(m)
    with wp.ScopedDevice("cpu"):
      wm, wd = _data(m, d)
      for _ in range(100):
        mjw.step(wm, wd)
      self.assertLess(float(np.linalg.norm(wd.qvel.numpy())), 1e-5)
      normal = np.sort(wd.efc.force.numpy()[0, :6:3])
      np.testing.assert_allclose(normal, [0.05 * 9.81, 0.1 * 9.81], atol=4e-4)

  @unittest.skipUnless(wp.is_cuda_available(), "CUDA graph capture requires a CUDA device")
  def test_captured_two_worlds_sleep_and_replay(self):
    with wp.ScopedDevice("cuda:0"):
      m = _sphere(gap=-1e-5, sleep=True)
      d = mujoco.MjData(m)
      worlds = []
      for _ in range(2):
        wm, wd = _data(m, d, nworld=2)
        wm.opt.deterministic |= DeterminismType.CONTACTS
        with wp.ScopedCapture(force_module_load=True) as cap:
          mjw.step(wm, wd)
        # The captured allocation nodes have not executed yet.
        mjw.step(wm, wd)
        for _ in range(30):
          wp.capture_launch(cap.graph)
        wp.synchronize()
        np.testing.assert_array_equal(wd.tree_awake.numpy(), 0)
        np.testing.assert_array_equal(wd.overflow.numpy(), 0)
        worlds.append(wd.qpos.numpy())
      np.testing.assert_array_equal(*worlds)

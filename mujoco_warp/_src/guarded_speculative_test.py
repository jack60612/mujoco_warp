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
from mujoco_warp._src import constraint
from mujoco_warp._src import forward
from mujoco_warp._src import smooth
from mujoco_warp._src.types import ContactType
from mujoco_warp._src.types import DeterminismType
from mujoco_warp._src.types import DisableBit
from mujoco_warp._src.types import EnableBit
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

  @parameterized.named_parameters(
    ("vertical_closing", 90.0, True, False),
    ("vertical_opening", 90.0, False, False),
    ("tilted_closing", 60.0, True, False),
    ("tilted_opening", 60.0, False, False),
    ("tilted_mocap_opening", 60.0, False, True),
  )
  def test_preview_beside_wall(self, angle, closing, mocap):
    radians = np.deg2rad(angle)
    normal_x, normal_z = np.sin(radians), np.cos(radians)
    x, z = 0.1 + 0.05001 * normal_x, 0.05001 * normal_z
    wall = f'<geom type="plane" pos=".1 0 0" euler="0 {angle} 0" size="1 1 .1"/>'
    if mocap:
      # MuJoCo requires world planes; use a box's flat top as the mocap witness.
      wall = f"""<body mocap="true" pos="{0.1 - 0.1 * normal_x} 0 {-0.1 * normal_z}" euler="0 {angle} 0">
        <geom type="box" size="1 1 .1"/>
      </body>"""
    model = mujoco.MjModel.from_xml_string(f"""<mujoco>
      <option integrator="discrete" timestep=".002" cone="elliptic" gravity="{-9.81 * normal_x} 0 {-9.81 * normal_z}">
        <flag speculative="enable"/>
      </option>
      <worldbody>
        {wall}
        <body pos="{x} 0 {z}">
          <joint type="slide" axis="{normal_x} 0 {normal_z}"/><joint type="slide" axis="0 1 0"/>
          <geom size=".05" mass=".05" friction=".5 .01 .001"/>
        </body>
      </worldbody>
    </mujoco>""")
    data = mujoco.MjData(model)
    data.qvel[1] = 0.1
    if not closing:
      data.qfrc_applied[0] = 0.05 * 9.81 * 2
    with wp.ScopedDevice("cpu"):
      wm, wd = _data(model, data)
      mjw.step(wm, wd)
    self.assertTrue(wd.contact.type.numpy()[0] & ContactType.ACCELERATION_PREVIEW)
    if closing:
      self.assertEqual(wd.contact.dim.numpy()[0], 3)
      self.assertLess(wd.qvel.numpy()[0, 1], 0.099)
      self.assertLess(wd.efc.force.numpy()[0, 0], 0.5)
    else:
      self.assertEqual(wd.contact.dim.numpy()[0], 1)
      np.testing.assert_allclose(wd.qvel.numpy()[0], [0.002 * 9.81, 0.1], atol=1e-7)

  def test_predicted_mixed_body_poses_match_applied_step(self):
    model = mujoco.MjModel.from_xml_string("""<mujoco>
      <option integrator="discrete" timestep=".002" cone="elliptic"><flag speculative="enable"/></option>
      <default><geom size=".02" mass=".1" contype="0" conaffinity="0"/></default>
      <worldbody>
        <body pos=".37 .22 .3"><joint type="hinge" axis="1 2 3"/><geom pos=".07 .01 .03"/>
          <body pos=".19 .34 -.01"><joint type="slide" axis="3 -1 1"/><geom/></body>
        </body>
        <body pos="1 .11 .3"><freejoint/><geom pos=".01 .03 .11"/>
          <body pos=".13 .04 .17"><joint type="ball" pos=".02 .04 .01"/><geom/></body>
        </body>
        <body pos=".03 .01 .29" mocap="true"><geom/></body>
      </worldbody>
    </mujoco>""")
    rng = np.random.default_rng(1239)
    with wp.ScopedDevice("cpu"):
      mask = wp.zeros(1, dtype=bool)
      for _ in range(4):
        data = mujoco.MjData(model)
        mujoco.mj_integratePos(model, data.qpos, rng.uniform(-0.8, 0.8, model.nv), 0.75)
        data.qvel[:] = rng.uniform(-3, 3, model.nv)
        data.mocap_pos[0] = rng.uniform(-1, 1, 3)
        q = rng.normal(size=4)
        data.mocap_quat[0] = q / np.linalg.norm(q)
        wm, wd = _data(model, data)
        mjw.forward(wm, wd)
        forward._predict_guard_projection(wm, wd, mask, wd.qacc_smooth)
        pos, quat = wd._guard_friction.xpos.numpy(), wd._guard_friction.xquat.numpy()
        mjw.step(wm, wd)
        smooth.kinematics(wm, wd)
        # FK and the integrator use float32 joint coordinates and quaternions.
        np.testing.assert_allclose(pos, wd.xpos64.numpy(), atol=5e-7, rtol=0)
        np.testing.assert_allclose(quat, wd.xquat.numpy(), atol=5e-7, rtol=0)

  def test_inverse_does_not_evaluate_control_without_preview(self):
    model = mujoco.MjModel.from_xml_string("""<mujoco>
      <option integrator="discrete" timestep=".002" cone="elliptic"><flag speculative="enable"/></option>
      <worldbody>
        <geom type="plane" size="1 1 .1"/>
        <body pos="0 0 .5"><joint name="lift" type="slide" axis="0 0 1"/><geom size=".05" mass=".05"/></body>
      </worldbody>
      <actuator><position joint="lift" kp="30" forcerange="-2 4" timeconst=".01"/></actuator>
    </mujoco>""")
    with wp.ScopedDevice("cpu"):
      wm, wd = _data(model, mujoco.MjData(model))
      wd.act.fill_(1.0)
      wd.ctrl.fill_(2.0)
      mjw.forward(wm, wd)
      self.assertEqual(wd.actuator_force.numpy()[0, 0], 4.0)
      outputs = (wd.actuator_force, wd.qfrc_actuator, wd.act_dot, wd.qacc_smooth)
      before = [output.numpy() for output in outputs]
      wm.callback.act_bias = lambda *_: self.fail("inverse invoked the actuator callback")
      wd.ctrl.fill_(-2.0)
      wd.act.fill_(-1.0)
      mjw.inverse(wm, wd)
    for original, output in zip(before, outputs):
      np.testing.assert_array_equal(output.numpy(), original)

  @parameterized.named_parameters(("reset", False), ("disabled_actuation", True))
  def test_inverse_ignores_invalid_recorded_actuator_force(self, disable):
    model = self._motor_sphere()
    data = mujoco.MjData(model)
    with wp.ScopedDevice("cpu"):
      wm, wd = _data(model, data)
      wd.ctrl.fill_(0.4905)
      mjw.forward(wm, wd)
      if disable:
        wm.opt.disableflags |= DisableBit.ACTUATION
      else:
        mjw.reset_data(wm, wd)
      _, fresh = _data(model, data)
      for state in (wd, fresh):
        state.qvel.assign(np.array([[0.1, 0.0]], dtype=np.float32))
        state.qacc.zero_()
        mjw.inverse(wm, state)
    self.assertEqual(fresh.contact.dim.numpy()[0], 3)
    self.assertEqual(wd.contact.dim.numpy()[0], fresh.contact.dim.numpy()[0])
    np.testing.assert_array_equal(wd.qfrc_inverse.numpy(), fresh.qfrc_inverse.numpy())

  @staticmethod
  def _motor_sphere():
    return mujoco.MjModel.from_xml_string("""<mujoco>
      <option integrator="discrete" timestep=".002" cone="elliptic"><flag speculative="enable"/></option>
      <worldbody>
        <geom type="plane" size="1 1 .1"/>
        <body pos="0 0 .05001">
          <joint type="slide" axis="1 0 0"/><joint name="height" type="slide" axis="0 0 1"/>
          <geom size=".05" mass=".05" friction=".505 0 0"/>
        </body>
      </worldbody>
      <actuator><motor joint="height"/></actuator>
    </mujoco>""")

  def test_masked_reset_invalidates_only_the_reset_worlds_actuator_force(self):
    model = self._motor_sphere()
    with wp.ScopedDevice("cpu"):
      wm, wd = _data(model, mujoco.MjData(model), nworld=2)
      wd.ctrl.fill_(0.4905)
      mjw.forward(wm, wd)
      mjw.reset_data(wm, wd, reset=wp.array([True, False], dtype=bool))
      expected = np.array([0.0, 0.4905], dtype=np.float32)
      np.testing.assert_array_equal(wd.qfrc_actuator.numpy()[:, 1], expected)
      np.testing.assert_array_equal(wd.actuator_force.numpy()[:, 0], expected)
      wd.qvel.assign(np.array([[0.1, 0.0], [0.1, 0.0]], dtype=np.float32))
      wd.qacc.zero_()
      mjw.inverse(wm, wd)
    world = wd.contact.worldid.numpy()[:2]
    dims = wd.contact.dim.numpy()[:2]
    np.testing.assert_array_equal(dims[np.argsort(world)], [3, 1])

  @parameterized.named_parameters(("fast", 1.0, 6), ("slow", 0.05, 0), ("twig", None, 2))
  def test_continuous_preview_does_not_add_energy(self, speed, max_switches):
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

    def replay(wm, wd):
      previous = {}
      switches = 0
      energies = [energy()]
      for _ in range(350):
        mjw.step(wm, wd)
        ncontacts = wd.nacon.numpy()[0]
        contact_types = wd.contact.type.numpy()[:ncontacts]
        address = wd.contact.efc_address.numpy()[:ncontacts]
        current = {
          tuple(geom): row[1] >= 0
          for geom, kind, row in zip(wd.contact.geom.numpy()[:ncontacts], contact_types, address)
          if kind & ContactType.ACCELERATION_PREVIEW and row[0] >= 0
        }
        switches += sum(previous[geom] != current[geom] for geom in previous.keys() & current.keys())
        previous = current
        data.qpos[:] = wd.qpos.numpy()[0]
        data.qvel[:] = wd.qvel.numpy()[0]
        energies.append(energy())
      return np.asarray(energies), switches

    initial_pos, initial_vel = data.qpos.copy(), data.qvel.copy()
    with wp.ScopedDevice("cpu"):
      preview, switches = replay(*_data(model, data))
      data.qpos[:], data.qvel[:] = initial_pos, initial_vel
      wm, wd = _data(model, data)
      wm.opt.enableflags &= ~EnableBit.SPECULATIVE
      ordinary, ordinary_switches = replay(wm, wd)
    self.assertEqual(ordinary_switches, 0)
    self.assertLessEqual(switches, max_switches)
    # The twig's first unconstrained tick changes computed energy by a few float32 ULPs.
    roundoff = preview[0] * 8.0 * np.finfo(np.float32).eps
    self.assertLessEqual(preview.max(), preview[0] + roundoff)
    self.assertLessEqual(np.diff(preview).max(), np.diff(ordinary).max() + roundoff)
    self.assertLess(preview[-1], preview[0])

  @parameterized.named_parameters(("full_forward", False), ("acceleration_only", True))
  def test_external_contacts_do_not_reuse_internal_preview_mask(self, acceleration_only):
    model = _sphere()
    with wp.ScopedDevice("cpu"):
      wm, wd = _data(model, mujoco.MjData(model))
      mjw.forward(wm, wd)
      self.assertTrue(wd.contact.type.numpy()[0] & ContactType.ACCELERATION_PREVIEW)
      wm.opt.run_collision_detection = False
      wm.opt.run_qacc_smooth = False
      wd.nacon.zero_()
      wd.qacc_smooth.fill_(123.0)
      if acceleration_only:
        forward.fwd_acceleration(wm, wd)
      else:
        mjw.forward(wm, wd)
    np.testing.assert_array_equal(wd.qacc_smooth.numpy(), 123.0)

  @parameterized.named_parameters(("dense", mujoco.mjtJacobian.mjJAC_DENSE), ("sparse", mujoco.mjtJacobian.mjJAC_SPARSE))
  def test_demoted_preview_needs_fresh_collision_to_regain_friction(self, jacobian):
    model = _sphere()
    model.opt.jacobian = jacobian
    data = mujoco.MjData(model)
    data.qvel[0] = 0.1
    with wp.ScopedDevice("cpu"):
      wm, wd = _data(model, data, nworld=2)
      # World 0 has a preview; world 1 has an ordinary compressed contact.
      positions = np.array([[0.0, 0.0], [0.0, -0.0001]], dtype=np.float32)
      wd.qpos.assign(positions)
      wd.qfrc_applied.assign(np.array([[0.0, 0.4905], [0.0, 0.0]], dtype=np.float32))
      forward.fwd_position(wm, wd, factorize=False)
      forward.fwd_velocity(wm, wd)
      forward.fwd_actuation(wm, wd)
      forward.fwd_acceleration(wm, wd)
      order = np.argsort(wd.contact.worldid.numpy()[:2])
      self.assertTrue(wd.contact.type.numpy()[order[0]] & ContactType.ACCELERATION_PREVIEW)
      np.testing.assert_array_equal(wd.contact.dim.numpy()[order], [1, 3])
      wd.qfrc_applied.zero_()
      constraint.make_constraint(wm, wd)
      forward.fwd_velocity(wm, wd)
      forward.fwd_actuation(wm, wd)
      forward.fwd_acceleration(wm, wd)
      np.testing.assert_array_equal(wd.nefc.numpy(), [1, 3])
      np.testing.assert_array_equal(wd.contact.dim.numpy()[order], [1, 3])
      np.testing.assert_array_equal(wd.contact.efc_address.numpy()[order, :3], [[0, -1, -1], [0, 1, 2]])

      _, fresh = _data(model, data, nworld=2)
      fresh.qpos.assign(positions)
      mjw.forward(wm, wd)  # Refreshes collisions and rebuilds all rows.
      mjw.forward(wm, fresh)
    self.assertLess(fresh.qacc.numpy()[0, 0], -1.0)
    np.testing.assert_array_equal(wd.nefc.numpy(), [3, 3])
    np.testing.assert_array_equal(wd.qfrc_constraint.numpy(), fresh.qfrc_constraint.numpy())
    np.testing.assert_array_equal(wd.qacc.numpy(), fresh.qacc.numpy())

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

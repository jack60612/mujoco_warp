# Copyright 2026 The MuJoCo Warp Authors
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

import unittest

import mujoco
import numpy as np
import warp as wp
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp._src import sleep


_CHAIN = '''<mujoco>
  <option integrator="discrete" timestep=".002" gravity="0 0 -9.81" solver="Newton" tolerance="1e-8" iterations="500">
    <flag sleep="{sleep}"/>
  </option>
  <default><geom contype="0" conaffinity="0"/><joint damping=".002"/></default>
  <worldbody><body pos=".1 .2 .3" euler="10 20 -15">
    <freejoint/><geom type="box" size=".10 .03 .02" mass=".2"/>
    <body pos=".12 .01 0"><joint axis="0 1 0" stiffness="12"/>
      <geom type="capsule" fromto="0 0 0 .16 0 0" size=".012" mass=".04"/>
      <body pos=".16 0 0" euler="10 0 0"><joint axis="1 0 0" stiffness="5"/>
        <geom type="capsule" fromto="0 0 0 .12 .03 0" size=".01" mass=".025"/>
        <body pos=".12 .03 0"><joint axis="0 0 1" stiffness="7"/>
          <geom type="capsule" fromto="0 0 0 .10 0 0" size=".009" mass=".02"/>
        </body>
      </body>
    </body>
  </body></worldbody>
</mujoco>'''

_SPIN = np.array([.2, -.1, .3, 23., -11., 7., .3, -.2, .15])

_PAIR = '''<mujoco>
  <option timestep=".002" integrator="discrete" gravity="0 0 0" solver="Newton" tolerance="1e-8" iterations="500"/>
  <worldbody>
    <body name="one" pos="-.065 0 0">
      <freejoint/><geom size=".07" mass=".4" contype="{mask}" conaffinity="{mask}"/>
      <body pos="-.1 .025 0"><joint axis="0 1 0" stiffness="1" damping=".02"/>
        <geom size=".02" mass=".1" contype="0" conaffinity="0"/>
      </body>
    </body>
    <body name="two" pos=".065 .01 0">
      <freejoint/><geom size=".07" mass=".4" contype="{mask}" conaffinity="{mask}"/>
      <body pos=".1 -.025 .02"><joint axis="0 0 1" stiffness="1" damping=".02"/>
        <geom size=".02" mass=".15" contype="0" conaffinity="0"/>
      </body>
    </body>
  </worldbody>
  {equality}
</mujoco>'''


def _centroidal(m, d, root):
  """Independent body-COM Jacobian and spin/angular impulse oracle."""
  mujoco.mj_kinematics(m, d)
  mujoco.mj_comPos(m, d)
  com = d.subtree_com[root].copy()
  linear = np.zeros(3)
  angular = np.zeros(3)
  jac = np.empty((3, m.nv))
  rot = np.empty((3, m.nv))
  energy = 0.
  for b in range(1, m.nbody):
    if m.body_rootid[b] != root:
      continue
    mujoco.mj_jacBodyCom(m, d, jac, rot, b)
    v, w = jac @ d.qvel, rot @ d.qvel
    p = m.body_mass[b] * v
    spin = d.ximat[b].reshape(3, 3).T @ w
    inertia_spin = m.body_inertia[b] * spin
    energy += .5 * (v @ p + spin @ inertia_spin)
    linear += p
    angular += d.ximat[b].reshape(3, 3) @ inertia_spin + np.cross(d.xipos[b] - com, p)
    for joint in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
      if m.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE:
        qa = m.jnt_qposadr[joint]
        energy += .5 * m.jnt_stiffness[joint] * (d.qpos[qa] - m.qpos_spring[qa]) ** 2
  return com, linear, angular, energy - .5 * (linear @ linear) / m.body_subtreemass[root]


class FreeTreeTest(parameterized.TestCase):
  def test_spinning_chain_against_small_timestep_reference(self):
    m = mujoco.MjModel.from_xml_string(_CHAIN.format(sleep='disable'))
    d = mujoco.MjData(m)
    d.qpos[7:] = [.06, -.03, .04]
    d.qvel[:] = _SPIN
    x0, p0, l0, e0 = _centroidal(m, d, 1)
    h, mass = m.opt.timestep, m.body_subtreemass[1]
    with wp.ScopedDevice('cpu'):
      model = mjw.put_model(m)
      data = mjw.put_data(m, d, nconmax=0, njmax=0)
      ref = mujoco.MjModel.from_xml_string(_CHAIN.format(sleep='disable'))
      ref.opt.timestep = 0.00001
      ref.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
      ref_data = mujoco.MjData(ref)
      ref_data.qpos[:], ref_data.qvel[:] = d.qpos, d.qvel
      mujoco.mj_step(ref, ref_data, nstep=10000)
      xr, pr, lr, er = _centroidal(ref, ref_data, 1)
      for step in range(1, 5001):
        mjw.step(model, data)
        if step % 10:
          continue
        d.qpos[:], d.qvel[:] = data.qpos.numpy()[0], data.qvel.numpy()[0]
        x, p, l, e = _centroidal(m, d, 1)
        t = step * h
        np.testing.assert_allclose(x, x0 + (p0 / mass + .5 * t * m.opt.gravity) * t, atol=.003, rtol=0)
        np.testing.assert_allclose(p, p0 + t * mass * m.opt.gravity, atol=.0004, rtol=0)
        np.testing.assert_allclose(l, l0, atol=.0015 * np.linalg.norm(l0), rtol=0)
        self.assertLessEqual(e, e0 * 1.0001)
        if step == 50:
          np.testing.assert_allclose(x, xr, atol=1e-5, rtol=0)
          np.testing.assert_allclose(p, pr, atol=1e-5, rtol=0)
          np.testing.assert_allclose(l, lr, atol=1e-5, rtol=0)
          self.assertLess(abs(e / er - 1.), .06)
      np.testing.assert_array_equal(data.overflow.numpy(), 0)

  @parameterized.parameters('contact', 'connect', 'applied')
  def test_wrench_impulse(self, case):
    eq = '<equality><connect body1="one" body2="two" anchor=".065 .02 -.01"/></equality>'
    m = mujoco.MjModel.from_xml_string(_PAIR.format(equality=eq if case == 'connect' else '', mask=int(case == 'contact')))
    d = mujoco.MjData(m)
    d.qvel[[0, 1, 4, 5, 7, 8, 11]] = [2., -.2, .5, -.7, -.4, .3, 1.]
    if case == 'applied':
      d.xfrc_applied[2] = [.5, 3., 6., .2, -.1, .4]
    roots = (1, 3)
    old = [_centroidal(m, d, r) for r in roots]
    v0 = d.qvel.copy()
    xip = d.xipos.copy()
    xr, rr = d.xpos.copy(), d.xmat.reshape(-1, 3, 3).copy()
    with wp.ScopedDevice('cpu'):
      model = mjw.put_model(m)
      data = mjw.put_data(m, d, nconmax=4, njmax=16)
      mjw.step(model, data)
      f = data.qfrc_constraint.numpy()[0]
      d.qpos[:], d.qvel[:] = data.qpos.numpy()[0], data.qvel.numpy()[0]
    if case == 'connect':
      # This is one coupled mechanism, not two freely moving trees. Keep the
      # native step while the constraint is present, including its reaction.
      h = m.opt.timestep
      np.testing.assert_allclose(d.qvel, v0 + h * data.qacc.numpy()[0], atol=2e-7, rtol=0)
      self.assertGreater(np.linalg.norm(f[:3]), .1)
      offset = m.body_dofadr[roots[1]]
      np.testing.assert_allclose(h * (f[:3] + f[offset:offset+3]), 0., atol=2e-6, rtol=0)
      t1 = rr[roots[0]] @ f[3:6] + np.cross(xr[roots[0]], f[:3])
      t2 = rr[roots[1]] @ f[offset+3:offset+6] + np.cross(xr[roots[1]], f[offset:offset+3])
      np.testing.assert_allclose(h * (t1 + t2), 0., atol=2e-6, rtol=0)
      return
    total_f, total_t = np.zeros(3), np.zeros(3)
    for root, (x0, p0, l0, _) in zip(roots, old, strict=True):
      dof = m.body_dofadr[root]
      x1, p1, l1, _ = _centroidal(m, d, root)
      if case != 'applied':
        ff = f[dof:dof+3]
        tt = rr[root] @ f[dof+3:dof+6] + np.cross(xr[root], ff)
        self.assertGreater(np.linalg.norm(ff), .1)
      elif root == 1:
        ff, tor = d.xfrc_applied[2, :3], d.xfrc_applied[2, 3:]
        tt = tor + np.cross(xip[2], ff)
      else:
        ff, tt = np.zeros(3), np.zeros(3)
      h = m.opt.timestep
      np.testing.assert_allclose(p1 - p0, h * ff, atol=2e-6, rtol=0)
      dl = l1 + np.cross(x1, p1) - l0 - np.cross(x0, p0)
      np.testing.assert_allclose(dl, h * tt, atol=2e-6, rtol=0)
      total_f += p1 - p0
      total_t += dl
    if case != 'applied':
      np.testing.assert_allclose(total_f, 0., atol=2e-6, rtol=0)
      np.testing.assert_allclose(total_t, 0., atol=2e-6, rtol=0)

  @unittest.skipUnless(wp.is_cuda_available(), 'CUDA graph capture requires a CUDA device')
  def test_releasing_one_world_changes_its_captured_step(self):
    xml = _CHAIN.format(sleep='disable').replace(
      '</mujoco>', '<equality><connect body1="root" anchor="0 0 0"/></equality></mujoco>'
    ).replace('<body pos=".1 .2 .3"', '<body name="root" pos=".1 .2 .3"', 1)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    d.qpos[7:] = [.06, -.03, .04]
    d.qvel[:] = _SPIN
    x0, p0, l0, _ = _centroidal(m, d, 1)
    h = m.opt.timestep
    mass = m.body_subtreemass[1]
    with wp.ScopedDevice('cuda:0'):
      model = mjw.put_model(m)
      data = mjw.put_data(m, d, nworld=2, nconmax=0, njmax=16)
      with wp.ScopedCapture(force_module_load=True) as cap:
        mjw.step(model, data)
      wp.capture_launch(cap.graph)
      attached_qpos = data.qpos.numpy()[0]
      attached_qvel = data.qvel.numpy()[0]
      data.qpos.assign(np.stack((d.qpos, d.qpos)).astype(np.float32))
      data.qvel.assign(np.stack((_SPIN, _SPIN)))
      data.qacc_warmstart.zero_()
      data.qacc_constraint.zero_()
      data.eq_active.assign(np.array([[True], [False]]))
      wp.capture_launch(cap.graph)
      qpos, qvel = data.qpos.numpy(), data.qvel.numpy()
      np.testing.assert_allclose(qpos[0], attached_qpos, atol=2e-7, rtol=0)
      np.testing.assert_allclose(qvel[0], attached_qvel, atol=2e-6, rtol=0)
      d.qpos[:], d.qvel[:] = qpos[1], qvel[1]
      x, p, l, _ = _centroidal(m, d, 1)
      np.testing.assert_allclose(x, x0 + h * p0 / mass + .5 * h**2 * m.opt.gravity, atol=1e-7, rtol=0)
      np.testing.assert_allclose(p, p0 + h * mass * m.opt.gravity, atol=1e-6, rtol=0)
      np.testing.assert_allclose(l, l0, atol=1e-6, rtol=0)
      self.assertGreater(np.linalg.norm(qvel[1] - attached_qvel), .01)

  @unittest.skipUnless(wp.is_cuda_available(), 'CUDA graph capture requires a CUDA device')
  def test_two_worlds_captured_sleep_and_selective_reset(self):
    m = mujoco.MjModel.from_xml_string(_CHAIN.format(sleep='enable'))
    d = mujoco.MjData(m)
    with wp.ScopedDevice('cuda:0'):
      model = mjw.put_model(m)
      data = mjw.make_data(m, nworld=2, nconmax=0, njmax=0)
      data.qvel.assign(np.stack((_SPIN, np.zeros(m.nv))))
      asleep = data.tree_asleep.numpy()
      asleep[1, 0] = 0
      data.tree_asleep.assign(asleep)
      sleep.update_sleep(model, data)
      d.qvel[:] = _SPIN
      _, p0, l0, _ = _centroidal(m, d, 1)
      with wp.ScopedCapture(force_module_load=True) as cap:
        mjw.step(model, data)
      for _ in range(50):
        wp.capture_launch(cap.graph)
      qs, vs = data.qpos.numpy(), data.qvel.numpy()
      d.qpos[:], d.qvel[:] = qs[0], vs[0]
      _, p1, l1, _ = _centroidal(m, d, 1)
      np.testing.assert_allclose(p1, p0 + .1 * m.body_subtreemass[1] * m.opt.gravity, atol=1e-5, rtol=0)
      np.testing.assert_allclose(l1, l0, atol=1e-5, rtol=0)
      np.testing.assert_array_equal(data.tree_awake.numpy()[:, 0], [1, 0])
      np.testing.assert_array_equal(qs[1], m.qpos0.astype(np.float32))
      np.testing.assert_array_equal(vs[1], 0.)
      mjw.reset_data(model, data, reset=wp.array([True, False], dtype=bool))
      data.qvel.assign(np.stack((_SPIN, np.zeros(m.nv))))
      for _ in range(50):
        wp.capture_launch(cap.graph)
      np.testing.assert_array_equal(data.qpos.numpy(), qs)
      np.testing.assert_array_equal(data.qvel.numpy(), vs)
      np.testing.assert_array_equal(data.overflow.numpy(), 0)

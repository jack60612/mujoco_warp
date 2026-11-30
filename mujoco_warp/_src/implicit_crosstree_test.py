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

"""Opt-in implicitfast damping couplings outside the kinematic-tree sparsity of M."""

import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import derivative
from mujoco_warp._src import forward
from mujoco_warp._src import smooth
from mujoco_warp._src.types import mat66

# Two kinematic trees: a hinge parent with two sibling branches, and a FREE child held to it by a
# CONNECT. Site/refsite actuators and a spatial tendon damp the child against the parent (cross-tree
# pairs); a fixed tendon damps the two siblings (same tree, but outside M's ancestor sparsity).
_TWO_TREE_XML = """
<mujoco>
  <option integrator="implicitfast" timestep="0.002"/>
  <default><geom type="capsule" size=".02" contype="0" conaffinity="0"/></default>
  <worldbody>
    <body name="parent">
      <joint name="parent_x" type="hinge" axis="1 0 0"/>
      <joint name="parent_y" type="hinge" axis="0 1 0"/>
      <geom fromto="0 0 0 0 0 .4"/>
      <site name="parent_tip" pos="0 0 .4"/>
      <site name="parent_side" pos=".05 0 .35"/>
      <body name="left" pos="0 0 .2">
        <joint name="left" type="hinge" axis="0 1 0"/>
        <geom fromto="0 0 0 .2 0 .1"/>
      </body>
      <body name="right" pos="0 0 .2">
        <joint name="right" type="hinge" axis="1 0 0"/>
        <geom fromto="0 0 0 -.2 0 .1"/>
      </body>
    </body>
    <body name="child" pos="0 0 .4">
      <freejoint/>
      <geom fromto="0 0 0 .05 0 .3"/>
      <site name="child_base"/>
      <site name="child_side" pos=".08 .02 .1"/>
    </body>
  </worldbody>
  <equality>
    <connect body1="child" body2="parent" anchor="0 0 0"/>
  </equality>
  <tendon>
    <fixed name="siblings" damping="3">
      <joint joint="left" coef="1"/>
      <joint joint="right" coef="-.5"/>
    </fixed>
    <spatial name="trees" damping="4">
      <site site="parent_side"/>
      <site site="child_side"/>
    </spatial>
  </tendon>
  <actuator>
    <general site="child_base" refsite="parent_tip" gear="0 0 0 1 0 0" biastype="affine" biasprm="0 -5 -2"/>
    <general site="child_base" refsite="parent_tip" gear="0 0 0 0 1 0" biastype="affine" biasprm="0 -5 -3"/>
    <general joint="left" biastype="affine" biasprm="0 0 -1"/>
  </actuator>
  <keyframe>
    <key qpos=".1 -.2 .3 -.4 .01 -.02 .41 .995 .05 -.05 .07"
         qvel=".5 -.3 .8 -.6 .2 -.1 .3 1.5 -2 .7"/>
  </keyframe>
</mujoco>
"""

# Three slide bodies in three trees, coupled by one stiffly damped tendon actuator. The native
# tree-block solve treats the cross-tree part explicitly and diverges at this timestep.
_THREE_TREE_XML = """
<mujoco>
  <option integrator="implicitfast" timestep="0.01" gravity="0 0 0"/>
  <worldbody>
    <body><joint name="a" type="slide" axis="1 0 0"/><geom size=".1" mass="1" contype="0" conaffinity="0"/></body>
    <body pos="0 1 0"><joint name="b" type="slide" axis="1 0 0"/><geom size=".1" mass="1" contype="0" conaffinity="0"/></body>
    <body pos="0 2 0"><joint name="c" type="slide" axis="1 0 0"/><geom size=".1" mass="1" contype="0" conaffinity="0"/></body>
  </worldbody>
  <tendon>
    <fixed name="sum"><joint joint="a" coef="1"/><joint joint="b" coef="1"/><joint joint="c" coef="1"/></fixed>
  </tendon>
  <actuator>
    <general tendon="sum" biastype="affine" biasprm="0 0 -1000"/>
  </actuator>
  <keyframe><key qvel="1 -.5 .2"/></keyframe>
</mujoco>
"""


def _lower_mask(m):
  elemid = m.M_elemid.numpy()
  return elemid, (elemid >= 0) | (elemid.T >= 0)


def _dense_m(m, d, world=0):
  elemid, _ = _lower_mask(m)
  M = d.M.numpy()[world].astype(np.float64)
  dense = np.zeros((m.nv, m.nv))
  for i in range(m.nv):
    for j in range(i + 1):
      if elemid[i, j] >= 0:
        dense[i, j] = dense[j, i] = M[elemid[i, j]]
  return dense


def _damping_hessian(mjm, m, d, world=0):
  """Returns dt * B, B = -dforce/dqvel of actuator bias and passive damping (float64, dense)."""
  dt = mjm.opt.timestep
  B = np.diag(mjm.dof_damping.astype(np.float64))

  rownnz = d.moment_rownnz.numpy()[world]
  rowadr = d.moment_rowadr.numpy()[world]
  colind = d.moment_colind.numpy()[world]
  moment = d.actuator_moment.numpy()[world].astype(np.float64)
  for a in range(mjm.nu):
    row = np.zeros(m.nv)
    for k in range(rowadr[a], rowadr[a] + rownnz[a]):
      row[colind[k]] += moment[k]
    B -= mjm.actuator_biasprm[a, 2] * np.outer(row, row)

  ten_J = d.ten_J.numpy()[world].astype(np.float64)
  for t in range(mjm.ntendon):
    row = np.zeros(m.nv)
    for k in range(mjm.ten_J_rowadr[t], mjm.ten_J_rowadr[t] + mjm.ten_J_rownnz[t]):
      row[mjm.ten_J_colind[k]] += ten_J[k]
    B += mjm.tendon_damping[t] * np.outer(row, row)

  return dt * B


def _reference_qvel(mjm, m, d, pattern_only, world=0):
  """Returns qvel + dt * (M + dt B)^-1 Ma in float64, optionally restricted to M's sparsity."""
  A = _dense_m(m, d, world) + _damping_hessian(mjm, m, d, world)
  if pattern_only:
    A = np.where(_lower_mask(m)[1], A, 0.0)
  # The modern implicitfast path replaces each standalone free body's block with
  # mjd_freeMhat, including its complete damping and gyroscopic derivative.
  block = wp.empty((d.nworld, m.body_freeadr.size), dtype=mat66)
  deriv = wp.empty((d.nworld, m.nC), dtype=float)
  mjw.deriv_smooth_vel(m, d, deriv, free_block=block)
  dofadr = m.body_dofadr.numpy()
  for body in m.body_freeadr.numpy():
    start = dofadr[body]
    for j in range(6):
      basis = np.zeros((d.nworld, m.nv), dtype=np.float32)
      basis[:, start + j] = 1.0
      result = wp.zeros((d.nworld, m.nv), dtype=float)
      forward.implicit_free_body(m, d, block, wp.array(basis), result, solve=False)
      A[start : start + 6, start + j] = result.numpy()[world, start : start + 6]
  Ma = d.efc.Ma.numpy()[world].astype(np.float64)
  qvel = d.qvel.numpy()[world].astype(np.float64)
  return qvel + mjm.opt.timestep * np.linalg.solve(A, Ma)


class ImplicitCrossTreeTest(parameterized.TestCase):
  def test_free_body_damping_not_counted_twice(self):
    xml = """
    <mujoco>
      <worldbody>
        <site name="anchor" pos="0 .1 .2"/>
        <body><freejoint/><geom size=".1"/><site name="tip" pos=".1 0 0"/></body>
      </worldbody>
      <tendon><spatial damping="2"><site site="anchor"/><site site="tip"/></spatial></tendon>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml)
    mjw.forward(m, d)
    vec = wp.ones((d.nworld, m.nv), dtype=float)
    result = wp.zeros_like(vec)
    derivative.crosstree_damping_mul(m, d, wp.empty((d.nworld, 0), dtype=float), vec, result)
    np.testing.assert_array_equal(result.numpy(), np.zeros((d.nworld, m.nv)))

  def test_default_disabled(self):
    """The option is off unless requested."""
    _, _, m, _ = test_data.fixture(xml=_TWO_TREE_XML, keyframe=0)
    self.assertEqual(m.opt.implicit_crosstree_iterations, 0)

  def test_mul_matches_dense_omitted_pairs(self):
    """The matrix-free product applies exactly the pairs deriv_smooth_vel leaves out."""
    mjm, _, m, d = test_data.fixture(xml=_TWO_TREE_XML, keyframe=0, nworld=2)
    mjw.forward(m, d)
    out = wp.empty((d.nworld, m.nC), dtype=float)
    vel = wp.empty((d.nworld, m.nu), dtype=float)
    mjw.deriv_smooth_vel(m, d, out, actuator_vel=vel)
    np.testing.assert_allclose(vel.numpy(), np.tile(mjm.actuator_biasprm[:, 2], (2, 1)))

    vec = np.random.default_rng(0).uniform(-1, 1, (d.nworld, m.nv)).astype(np.float32)
    res = wp.zeros((d.nworld, m.nv), dtype=float)
    derivative.crosstree_damping_mul(m, d, vel, wp.array(vec, dtype=float), res)

    _, in_pattern = _lower_mask(m)
    for body in m.body_freeadr.numpy():
      start = m.body_dofadr.numpy()[body]
      in_pattern[start : start + 6, start : start + 6] = True
    for world in range(d.nworld):
      omitted = np.where(in_pattern, 0.0, _damping_hessian(mjm, m, d, world))
      self.assertGreater(np.abs(omitted).max(), 1e-3)  # the model really has omitted pairs
      np.testing.assert_allclose(res.numpy()[world], omitted @ vec[world], rtol=1e-5, atol=1e-5)

      # the in-pattern part is exactly what deriv_smooth_vel stores
      stored = np.where(in_pattern, _dense_m(m, d, world) + _damping_hessian(mjm, m, d, world), 0.0)
      elemid, _ = _lower_mask(m)
      for i in range(m.nv):
        for j in range(i + 1):
          if elemid[i, j] >= 0:
            np.testing.assert_allclose(out.numpy()[world, elemid[i, j]], stored[i, j], rtol=1e-5, atol=1e-5)

  def test_deterministic_omitted_pair_product(self):
    _, _, m, d = test_data.fixture(xml=_TWO_TREE_XML, keyframe=0, nworld=2)
    m.opt.deterministic = True
    mjw.forward(m, d)
    vel = wp.empty((d.nworld, m.nu), dtype=float)
    mjw.deriv_smooth_vel(m, d, wp.empty((d.nworld, m.nC), dtype=float), actuator_vel=vel)
    vec = wp.ones((d.nworld, m.nv), dtype=float)
    results = []
    for _ in range(5):
      result = wp.zeros_like(vec)
      derivative.crosstree_damping_mul(m, d, vel, vec, result)
      results.append(result.numpy())
    for result in results[1:]:
      np.testing.assert_array_equal(result, results[0])

  def test_two_tree_matches_dense_implicit_reference(self):
    """With enough iterations the step equals the dense float64 solve including omitted pairs."""
    mjm, _, m, d = test_data.fixture(xml=_TWO_TREE_XML, keyframe=0)
    mjw.forward(m, d)
    full = _reference_qvel(mjm, m, d, pattern_only=False)
    native = _reference_qvel(mjm, m, d, pattern_only=True)
    self.assertGreater(np.abs(full - native).max(), 1e-3)  # the omitted pairs matter

    m.opt.implicit_crosstree_iterations = m.nv
    mjw.implicit(m, d)
    np.testing.assert_allclose(d.qvel.numpy()[0], full, rtol=1e-4, atol=1e-5)

  def test_two_tree_disabled_matches_native_reference(self):
    """Disabled, the step keeps the native tree-sparse solve."""
    mjm, _, m, d = test_data.fixture(xml=_TWO_TREE_XML, keyframe=0)
    mjw.forward(m, d)
    native = _reference_qvel(mjm, m, d, pattern_only=True)
    mjw.implicit(m, d)
    np.testing.assert_allclose(d.qvel.numpy()[0], native, rtol=1e-4, atol=1e-5)

  def test_disabled_is_the_stock_pipeline(self):
    """Disabled, implicitfast is bitwise the factor-solve of deriv_smooth_vel's matrix."""
    _, _, m, d = test_data.fixture(xml=_TWO_TREE_XML, keyframe=0)
    _, _, m_ref, d_ref = test_data.fixture(xml=_TWO_TREE_XML, keyframe=0)
    mjw.forward(m, d)
    mjw.forward(m_ref, d_ref)

    mjw.implicit(m, d)

    qDeriv = wp.empty((d_ref.nworld, m_ref.nC), dtype=float)
    qLD = wp.empty_like(d_ref.qLD)
    qLDiagInv = wp.empty((d_ref.nworld, m_ref.nv), dtype=float)
    qacc = wp.empty((d_ref.nworld, m_ref.nv), dtype=float)
    block = wp.empty((d_ref.nworld, m_ref.body_freeadr.size), dtype=mat66)
    mjw.deriv_smooth_vel(m_ref, d_ref, qDeriv, free_block=block)
    wp.launch(
      forward._implicit_free_body_reset_m(False),
      dim=(d_ref.nworld, m_ref.body_freeadr.size),
      inputs=[m_ref.body_dofadr, m_ref.body_treeid, m_ref.M_rownnz, m_ref.M_rowadr,
              m_ref.body_freeadr, d_ref.M, d_ref.tree_awake],
      outputs=[qDeriv],
    )
    smooth.factor_solve_i(m_ref, d_ref, qDeriv, qLD, qLDiagInv, qacc, d_ref.efc.Ma, store_factor=False)
    forward.implicit_free_body(m_ref, d_ref, block, d_ref.efc.Ma, qacc, solve=True)
    forward._advance(m_ref, d_ref, qacc)

    np.testing.assert_array_equal(d.qvel.numpy(), d_ref.qvel.numpy())
    np.testing.assert_array_equal(d.qpos.numpy(), d_ref.qpos.numpy())

  def test_two_iterations_reduce_error(self):
    """Each fixed PCG iteration reduces the energy-norm error of the dense reference solve."""
    errors = []
    for iterations in (0, 1, 2):
      mjm, _, m, d = test_data.fixture(xml=_TWO_TREE_XML, keyframe=0)
      mjw.forward(m, d)
      full = _reference_qvel(mjm, m, d, pattern_only=False)
      A = _dense_m(m, d) + _damping_hessian(mjm, m, d)
      m.opt.implicit_crosstree_iterations = iterations
      mjw.implicit(m, d)
      e = d.qvel.numpy()[0] - full
      errors.append(np.sqrt(e @ A @ e))
    self.assertLess(errors[1], errors[0])
    self.assertLess(errors[2], errors[1])

  @parameterized.parameters(0, 2)
  def test_three_tree_damper_stability(self, iterations):
    """A damper across three trees diverges natively and stays stable when enabled."""
    _, _, m, d = test_data.fixture(xml=_THREE_TREE_XML, keyframe=0)
    m.opt.implicit_crosstree_iterations = iterations
    for _ in range(100):
      mjw.step(m, d)
    qvel = d.qvel.numpy()[0]
    if iterations:
      # (1, 1, 1) mode decays; the two orthogonal modes keep their momentum exactly
      self.assertTrue(np.all(np.isfinite(qvel)))
      self.assertLess(abs(qvel.sum()), 1e-3)
      np.testing.assert_allclose(qvel - qvel.mean(), np.array([1, -0.5, 0.2]) - 0.7 / 3, atol=1e-4)
    else:
      self.assertFalse(np.all(np.abs(qvel) < 1e3))

  def test_implicit_integrator_rejected(self):
    _, _, m, d = test_data.fixture(xml=_TWO_TREE_XML, keyframe=0, overrides={"opt.integrator": "IMPLICIT"})
    m.opt.implicit_crosstree_iterations = 2
    with self.assertRaises(NotImplementedError):
      mjw.implicit(m, d)

  def test_override(self):
    _, _, m, _ = test_data.fixture(xml=_TWO_TREE_XML, overrides={"opt.implicit_crosstree_iterations": "3"})
    self.assertEqual(m.opt.implicit_crosstree_iterations, 3)

  def test_graph_capture(self):
    """The fixed iteration count captures into a CUDA graph and replays like eager steps."""
    if not wp.get_device().is_cuda:
      self.skipTest("CUDA graph capture requires a CUDA device")

    _, _, m, d = test_data.fixture(xml=_TWO_TREE_XML, keyframe=0, nworld=4)
    _, _, m_eager, d_eager = test_data.fixture(xml=_TWO_TREE_XML, keyframe=0, nworld=4)
    m.opt.implicit_crosstree_iterations = 2
    m_eager.opt.implicit_crosstree_iterations = 2

    mjw.step(m, d)  # compile outside capture
    mjw.step(m_eager, d_eager)
    with wp.ScopedCapture() as capture:  # records without executing
      mjw.step(m, d)
    for _ in range(5):
      wp.capture_launch(capture.graph)
      mjw.step(m_eager, d_eager)

    np.testing.assert_allclose(d.qvel.numpy(), d_eager.qvel.numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(d.qpos.numpy(), d_eager.qpos.numpy(), rtol=1e-4, atol=1e-6)


if __name__ == "__main__":
  wp.init()
  absltest.main()

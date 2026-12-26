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

"""Discrete integrator: the metric factored with its tendon and actuator couplings."""

from unittest import mock

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import derivative
from mujoco_warp._src import io
from mujoco_warp._src import mass64
from mujoco_warp._src import smooth
from mujoco_warp._src import solver
from mujoco_warp._src import sparse_newton_cusolver
from mujoco_warp._src import types
from mujoco_warp._src.types import DeterminismType

# A branch (hinge, ball, hinge) with two sibling twigs and two free fruit hung from the twigs by
# stiff, damped spatial tendons: every stem couples a free body to a chain of the branch tree. A
# damped fixed tendon couples the sibling twigs (same tree, outside M's ancestor sparsity) and a
# site actuator with a velocity bias couples the branch tip to a reference site on the other twig.
# `{first}` and `{second}` let a test declare the fruit before the branch (dof order) or after it.
# With `floor`, the fruit collide with a plane that they touch from the first step.
_TREE = """
    <body name="branch" pos="0 0 1">
      <joint name="root" type="hinge" axis="0 1 0" damping=".1"/>
      <geom fromto="0 0 0 .3 0 0" mass=".5"/>
      <body name="mid" pos=".3 0 0">
        <joint name="mid" type="ball" damping=".05"/>
        <geom fromto="0 0 0 .2 0 0" mass=".3"/>
        <body name="twig_a" pos=".2 0 0">
          <joint name="twig_a" type="hinge" axis="0 0 1" damping=".02"/>
          <geom fromto="0 0 0 .1 .05 0" mass=".05"/>
          <site name="spur_a" pos=".1 .05 0"/>
        </body>
        <body name="twig_b" pos=".2 0 0">
          <joint name="twig_b" type="hinge" axis="1 0 0" damping=".02"/>
          <geom fromto="0 0 0 .1 -.05 0" mass=".05"/>
          <site name="spur_b" pos=".1 -.05 0"/>
          <site name="ref_b" pos=".05 -.02 0"/>
        </body>
      </body>
    </body>
"""
_FRUIT = """
    <body name="fruit_a" pos=".6 .05 .9">
      <freejoint/>
      <geom type="sphere" size=".035" mass=".15" contype="{contype}"/>
      <site name="stem_a" pos="0 0 .035"/>
    </body>
    <body name="fruit_b" pos=".6 -.05 .9">
      <freejoint/>
      <geom type="ellipsoid" size=".03 .035 .04" mass=".12" contype="{contype}"/>
      <site name="stem_b" pos=".005 0 .04"/>
    </body>
"""
_FLOOR = '<geom name="floor" type="plane" size="3 3 .1" pos="0 0 .85" contype="0" conaffinity="2"/>'
_XML = """
<mujoco>
  <option integrator="discrete" timestep="{dt}"/>
  <default><geom type="capsule" size=".01" contype="0" conaffinity="0"/></default>
  <worldbody>
    {first}
    {second}
    {floor}
  </worldbody>
  <tendon>
    <spatial stiffness="400" damping="3" springlength="0.06">
      <site site="spur_a"/>
      <site site="stem_a"/>
    </spatial>
    <spatial stiffness="300" damping="2" springlength="0.05">
      <site site="spur_b"/>
      <site site="stem_b"/>
    </spatial>
    <fixed damping=".5">
      <joint joint="twig_a" coef="1"/>
      <joint joint="twig_b" coef="-1"/>
    </fixed>
  </tendon>
  <actuator>
    <general site="spur_a" refsite="ref_b" gear="0 0 1 0 0 0" gainprm="5" biastype="affine" biasprm="0 -5 -.4"/>
    <position joint="root" kp="20" kv="1"/>
  </actuator>
  <keyframe>
    <key qpos="{qpos}" qvel="{qvel}" ctrl=".02 .1"/>
  </keyframe>
</mujoco>
"""
_TREE_QPOS = ".1  .99 .05 .1 .02  .2  -.3"
_TREE_QVEL = ".4  .3 -.2 .5  1.1  -.9"
_FRUIT_QPOS = ".61 .06 .88 1 .1 0 0  .62 -.04 .89 .98 0 .2 0"
_FRUIT_QVEL = ".1 -.2 .3 2 -1 3  -.3 .1 .2 -1 2 1"

# Four free bodies in a row, each pair of neighbours joined by a stiff, damped spatial tendon: a
# chain of couplings (the collars of a branch) whose elimination ancestors reach beyond the dofs
# a row is coupled to.
_CHAIN = """
<mujoco>
  <option integrator="discrete" timestep=".002"/>
  <default><geom type="sphere" size=".03" mass=".2" contype="0" conaffinity="0"/></default>
  <worldbody>
    <body name="a" pos="0 0 1"><freejoint/><geom/><site name="a_next" pos=".05 0 0"/></body>
    <body name="b" pos=".2 0 1">
      <freejoint/><geom/><site name="b_prev" pos="-.05 0 0"/><site name="b_next" pos=".05 0 0"/>
    </body>
    <body name="c" pos=".4 0 1">
      <freejoint/><geom/><site name="c_prev" pos="-.05 0 0"/><site name="c_next" pos=".05 0 0"/>
    </body>
    <body name="d" pos=".6 0 1"><freejoint/><geom/><site name="d_prev" pos="-.05 0 0"/></body>
  </worldbody>
  <tendon>
    <spatial stiffness="300" damping="2" springlength=".12"><site site="a_next"/><site site="b_prev"/></spatial>
    <spatial stiffness="250" damping="3" springlength=".12"><site site="b_next"/><site site="c_prev"/></spatial>
    <spatial stiffness="200" damping="1" springlength=".12"><site site="c_next"/><site site="d_prev"/></spatial>
  </tendon>
  <keyframe>
    <key qpos="0 0 1 1 0 0 0  .2 .01 1 1 .1 0 0  .4 0 .99 .98 0 .2 0  .6 .02 1 1 0 0 .1"
         qvel=".1 .2 -.1 .3 -.2 .1  -.3 .1 .2 .1 .4 -.2  .2 -.1 .1 -.4 .3 .2  .1 .3 -.2 .2 -.1 .5"/>
  </keyframe>
</mujoco>
"""


def _xml(fruit_first: bool, dt: float = 0.002, floor: bool = False) -> str:
  tree_first = not fruit_first
  fruit = _FRUIT.format(contype=2 if floor else 0)
  return _XML.format(
    dt=dt,
    first=_TREE if tree_first else fruit,
    second=fruit if tree_first else _TREE,
    floor=_FLOOR if floor else "",
    qpos=f"{_TREE_QPOS}  {_FRUIT_QPOS}" if tree_first else f"{_FRUIT_QPOS}  {_TREE_QPOS}",
    qvel=f"{_TREE_QVEL}  {_FRUIT_QVEL}" if tree_first else f"{_FRUIT_QVEL}  {_TREE_QVEL}",
  )


def _metric_rhs(m, d):
  """The right-hand side of the discrete smooth solve, M_hat qacc_smooth = rhs."""
  rhs = wp.zeros_like(d.qacc_smooth)
  wp.launch(
    derivative._eff_rhs,
    dim=(d.nworld, m.nv),
    inputs=[m.opt.enableflags, m.dof_treeid, d.tree_awake, d.qfrc_smooth, d.efm_c, d.efm_ca],
    outputs=[rhs],
  )
  return rhs


def _metric_residual(m, d) -> float:
  """|M_hat qacc_smooth - f| / |f| with the matrix-free metric product."""
  rhs = _metric_rhs(m, d)
  prod = wp.zeros_like(d.qacc_smooth)
  derivative.eff_mul_m(m, d, prod, d.qacc_smooth)
  rhs, prod = rhs.numpy(), prod.numpy()
  return float(np.max(np.linalg.norm(prod - rhs, axis=1) / np.linalg.norm(rhs, axis=1)))


def _matrix_free_metric(m, d) -> np.ndarray:
  """The metric of every world (nworld, nv, nv): the matrix-free product of each unit vector."""
  columns = []
  for j in range(m.nv):
    unit = np.zeros((d.nworld, m.nv), dtype=np.float32)
    unit[:, j] = 1.0
    prod = wp.zeros((d.nworld, m.nv), dtype=float)
    derivative.eff_mul_m(m, d, prod, wp.array(unit, dtype=float))
    columns.append(prod.numpy())
  return np.stack(columns, axis=2)


def _assembled_metric(m, d) -> np.ndarray:
  """The metric of every world (nworld, nv, nv) from the assembled efm_qH elements."""
  rownnz, rowadr, colind = (a.numpy() for a in (m.efm_qH_rownnz, m.efm_qH_rowadr, m.efm_qH_colind))
  efm_qH = d.efm_qH64.numpy()
  dense = np.zeros((d.nworld, m.nv, m.nv))
  for i in range(m.nv):
    for adr in range(rowadr[i], rowadr[i] + rownnz[i]):
      dense[:, i, colind[adr]] = dense[:, colind[adr], i] = efm_qH[:, adr]
  return dense


def _arm_xml() -> str:
  """The branch and fruit plus a hinge `arm` and a hinge `link` joined by a stiff fixed tendon.

  Only the arm carries a row (dof friction): {arm, link} is the constrained set of trees, while the
  branch and both fruit (coupled to each other by the stem tendons) carry no row.
  """
  robot = """
    <body name="arm" pos="2 0 1">
      <joint name="arm" type="hinge" axis="0 1 0" frictionloss=".05" damping=".1"/>
      <geom fromto="0 0 0 .3 0 0" mass=".4"/>
    </body>
    <body name="link" pos="3 0 1">
      <joint name="link" type="hinge" axis="0 1 0"/>
      <geom fromto="0 0 0 .2 0 0" mass=".2"/>
    </body>
    """
  return (
    _xml(False)
    .replace("  </worldbody>", robot + "  </worldbody>")
    .replace(
      "  </tendon>",
      '    <fixed stiffness="50" damping="1"><joint joint="arm" coef="1"/><joint joint="link" coef="-1"/></fixed>\n  </tendon>',
    )
    .replace(f'qpos="{_TREE_QPOS}  {_FRUIT_QPOS}"', f'qpos="{_TREE_QPOS}  {_FRUIT_QPOS}  .3 -.2"')
    .replace(f'qvel="{_TREE_QVEL}  {_FRUIT_QVEL}"', f'qvel="{_TREE_QVEL}  {_FRUIT_QVEL}  1.5 -.5"')
  )


class DiscreteCoupledFactorTest(parameterized.TestCase):
  def test_inverse_factor_captured_solve_and_masks(self):
    if not wp.is_cuda_available():
      self.skipTest("CUDA inverse solve")
    with wp.ScopedDevice("cuda:0"):
      lower = np.array([[1, 0, 0, 0], [0.2, 1, 0, 0], [-0.3, 0.4, 1, 0], [0.1, -0.2, 0.3, 1]], dtype=np.float64)
      diag = np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float64)
      rows, cols = np.tril_indices(4)
      colperm = np.argsort(cols, kind="stable")

      def arr(a):
        return wp.array(np.asarray(a, dtype=np.int32), dtype=int)

      m = mock.Mock()
      m.nv = 4
      m.opt = mock.Mock(enableflags=0)
      m.dof_treeid = arr([0, 0, 0, 0])
      m.efm_qH_rowadr = arr([0, 1, 3, 6])
      m.efm_qH_rownnz = arr([1, 2, 3, 4])
      m.efm_qH_colind = arr(cols)
      m.efm_inverse_groups = wp.array(np.array([[0, 1, 2], [3, -1, -1]], dtype=np.int32), dtype=wp.vec3i)
      m.efm_inverse_offsets_host = (0, 1, 2)
      m.efm_inverse_colptr = arr([0, 4, 7, 9, 10])
      m.efm_inverse_colrow = arr(rows[colperm])
      m.efm_inverse_perm = arr(colperm)
      d = mock.Mock()
      d.efm_qHLD64 = wp.array(lower[rows, cols][None, :], dtype=wp.float64)
      d.efm_qHDiagInv64 = wp.array((1 / diag)[None, :], dtype=wp.float64)
      d.efm_inverse64 = wp.empty((1, 10), dtype=wp.float64)
      d.tree_awake = wp.ones((1, 1), dtype=int)
      d.solve_m64_rhs = wp.empty((1, 4), dtype=wp.float64)
      y = wp.array(np.array([[2.0, -1.0, 3.0, 0.5]], dtype=np.float32), dtype=float)
      out = wp.empty((1, 4), dtype=float)
      done = wp.array([False], dtype=bool)
      active = wp.array([1], dtype=int)
      with wp.ScopedCapture() as capture:
        mass64.factor_inverse(m, d)
        mass64.solve_inverse(m, d, out, y, done, active)
      wp.capture_launch(capture.graph)
      np.testing.assert_allclose(
        out.numpy()[0], np.linalg.solve(lower.T @ np.diag(diag) @ lower, y.numpy()[0]), rtol=1e-6, atol=1e-6
      )
      active.assign(np.array([0], dtype=np.int32))
      wp.capture_launch(capture.graph)
      np.testing.assert_array_equal(out.numpy(), np.zeros((1, 4)))
      out.assign(np.ones((1, 4), dtype=np.float32))
      done.assign(np.array([True]))
      wp.capture_launch(capture.graph)
      np.testing.assert_array_equal(out.numpy(), np.ones((1, 4)))

  def test_small_parent_inertia_survives_effective_factor(self):
    """The effective metric must retain inertia below float32's relative precision."""
    xml = """
    <mujoco>
      <option integrator="discrete" gravity="0 0 0"/>
      <worldbody>
        <body>
          <inertial pos="0 0 0" mass="1" diaginertia="1e-9 1e-9 1e-9"/>
          <joint type="hinge" axis="0 0 1"/>
          <body>
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="hinge" axis="0 0 1"/>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)
    mjd.qfrc_applied[:] = [1.0, 0.0]
    mujoco.mj_forward(mjm, mjd)
    d.qfrc_applied.assign(np.array([[1.0, 0.0]], dtype=np.float32))
    mjw.forward(m, d)
    np.testing.assert_allclose(d.qacc_smooth.numpy()[0], mjd.qacc_smooth, rtol=1e-5)

  @parameterized.product(fruit_first=[False, True], nworld=[1, 2])
  def test_qacc_smooth_matches_mujoco_and_pcg(self, fruit_first, nworld):
    """The coupled factor solves the full metric: MuJoCo's PCG solution, without iterating."""
    mjm, mjd, m, d = test_data.fixture(xml=_xml(fruit_first), keyframe=0, nworld=nworld)
    self.assertTrue(m.efm_qH_coupled)
    if nworld == 2:
      qvel = d.qvel.numpy()
      qvel[1] *= -0.5
      d.qvel = wp.array(qvel, dtype=float)

    mjw.forward(m, d)
    self.assertLess(_metric_residual(m, d), 1e-5)
    coupled = d.qacc_smooth.numpy()

    mujoco.mj_forward(mjm, mjd)
    scale = np.max(np.abs(mjd.qacc_smooth))
    np.testing.assert_allclose(coupled[0], mjd.qacc_smooth, rtol=1e-4, atol=1e-5 * scale)

    # the backbone-preconditioned PCG path converges to the same solution
    m.efm_qH_coupled = False
    mjw.forward(m, d)
    np.testing.assert_allclose(coupled, d.qacc_smooth.numpy(), rtol=1e-4, atol=1e-5 * scale)
    if nworld == 2:
      self.assertFalse(np.allclose(coupled[0], coupled[1]))

  @parameterized.parameters(0.001, 0.002, 0.005)
  def test_step_matches_mujoco(self, dt):
    """Ten coupled steps track MuJoCo's discrete integrator."""
    mjm, mjd, m, d = test_data.fixture(xml=_xml(False, dt), keyframe=0)
    self.assertTrue(m.efm_qH_coupled)
    for _ in range(10):
      mujoco.mj_step(mjm, mjd)
      mjw.step(m, d)
    np.testing.assert_allclose(d.qvel.numpy()[0], mjd.qvel, rtol=1e-3, atol=1e-4 * np.max(np.abs(mjd.qvel)))
    np.testing.assert_allclose(d.qpos.numpy()[0], mjd.qpos, rtol=1e-4, atol=1e-5)

  @parameterized.product(fruit_first=[False, True], nworld=[1, 2])
  def test_assembled_metric_matches_matrix_free(self, fruit_first, nworld):
    """The assembled elements are the matrix the matrix-free metric product applies."""
    mjm, _, m, d = test_data.fixture(xml=_xml(fruit_first), keyframe=0, nworld=nworld)
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, mjm.jnt_qposadr[mjm.joint("root").id]] += 0.3  # another branch pose: other moments
      d.qpos = wp.array(qpos, dtype=float)

    mjw.forward(m, d)
    expected = _matrix_free_metric(m, d)
    np.testing.assert_allclose(_assembled_metric(m, d), expected, rtol=1e-5, atol=1e-6 * np.max(np.abs(expected)))
    if nworld == 2:
      self.assertFalse(np.allclose(expected[0], expected[1]))

  def test_assembled_metric_long_chain_tail_matches_matrix_free(self):
    """Rows longer than a lane group retain their trailing entries and couplings."""
    n = 19
    chain = "".join(
      f'<body pos=".2 0 0"><joint name="j{i}" axis="0 1 0"/><geom/>' for i in range(n)
    ) + "</body>" * n
    xml = f"""
    <mujoco>
      <option integrator="discrete" solver="Newton" cone="elliptic" jacobian="sparse" timestep=".002"/>
      <default><geom size=".02" pos=".1 0 0" mass=".2" contype="0" conaffinity="0"/></default>
      <worldbody>{chain}</worldbody>
      <tendon><fixed damping=".4"><joint joint="j1" coef="1"/><joint joint="j{n - 1}" coef="-2"/></fixed></tendon>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml, nworld=2)
    d.qpos.assign(np.linspace(-.2, .3, n * 2, dtype=np.float32).reshape(2, n))
    mjw.forward(m, d)
    expected = _matrix_free_metric(m, d)
    np.testing.assert_allclose(_assembled_metric(m, d), expected, rtol=1e-5, atol=1e-6 * np.max(np.abs(expected)))

  def test_deterministic_atomics(self):
    """Deterministic atomics assemble, factor and solve the same metric, bitwise run to run."""
    _, _, m, d = test_data.fixture(xml=_xml(False), keyframe=0)
    mjw.forward(m, d)
    expected = d.qacc_smooth.numpy()
    m.opt.deterministic = DeterminismType.ATOMICS
    runs = []
    for _ in range(3):
      for field in (d.qacc_smooth, d.efm_qH64, d.efm_qHLD64):
        field.zero_()
      mjw.forward(m, d)
      runs.append([field.numpy() for field in (d.efm_qH64, d.efm_qHLD64, d.qacc_smooth)])
    np.testing.assert_allclose(runs[0][2], expected, rtol=1e-5, atol=1e-6 * np.max(np.abs(expected)))
    for run in runs[1:]:
      for first, other in zip(runs[0], run):
        np.testing.assert_array_equal(first, other)

  def test_warp_config_deterministic_metric_solve(self):
    """Warp's global deterministic mode must not defer in-kernel factor updates."""
    _, _, m, d = test_data.fixture(xml=_xml(False), keyframe=0, nworld=2)
    mjw.forward(m, d)
    matrix = _matrix_free_metric(m, d)
    rhs_values = np.random.default_rng(7).normal(size=(d.nworld, m.nv)).astype(np.float32)
    rhs = wp.array(rhs_values, dtype=float)
    result = wp.zeros_like(rhs)
    saved = wp.config.deterministic
    try:
      wp.config.deterministic = wp.DeterministicMode.RUN_TO_RUN
      runs = []
      for _ in range(2):
        mjw.crb(m, d)
        smooth.tendon_armature(m, d)
        derivative.eff_actuation(m, d)
        derivative.eff_solve_qH(m, d, result, rhs)
        runs.append(result.numpy().copy())
      np.testing.assert_array_equal(*runs)
      for w in range(d.nworld):
        np.testing.assert_allclose(runs[0][w], np.linalg.solve(matrix[w], rhs_values[w]), rtol=2e-4, atol=2e-4)
    finally:
      wp.config.deterministic = saved

  def test_coupled_metric_solve_masks_sleeping_trees_per_world(self):
    """Sleeping trees contribute neither rows nor columns to an awake world's metric solve."""
    _, _, m, d = test_data.fixture(xml=_xml(False), keyframe=0, nworld=2)
    mjw.forward(m, d)
    matrix = _matrix_free_metric(m, d)
    awake = np.array([[1, 0, 1], [0, 1, 1]], dtype=np.int32)
    dof_tree = m.dof_treeid.numpy()
    rhs_values = np.random.default_rng(9).normal(size=(d.nworld, m.nv)).astype(np.float32)
    rhs = wp.array(rhs_values, dtype=float)
    result = wp.empty_like(rhs)
    m.opt.enableflags |= types.EnableBit.SLEEP
    d.tree_awake.assign(awake)
    derivative.eff_actuation(m, d)
    derivative.eff_solve_qH(m, d, result, rhs)
    actual = result.numpy()
    for w in range(d.nworld):
      active = np.flatnonzero(awake[w, dof_tree])
      expected = np.zeros(m.nv)
      expected[active] = np.linalg.solve(matrix[w][np.ix_(active, active)], rhs_values[w, active])
      np.testing.assert_allclose(actual[w], expected, rtol=2e-4, atol=2e-4)

  def test_per_level_factor(self):
    """Both factor schedules reconstruct the full coupled metric."""
    _, _, m, d = test_data.fixture(xml=_xml(False), keyframe=0)
    for mode in (DeterminismType.NONE, DeterminismType.ATOMICS):
      m.opt.deterministic = mode
      mjw.forward(m, d)
      rownnz, rowadr, colind = (a.numpy() for a in (m.efm_qH_rownnz, m.efm_qH_rowadr, m.efm_qH_colind))
      factor = d.efm_qHLD64.numpy()[0]
      lower = np.eye(m.nv)
      diagonal = np.empty(m.nv)
      for i in range(m.nv):
        start, end = rowadr[i], rowadr[i] + rownnz[i]
        lower[i, colind[start : end - 1]] = factor[start : end - 1]
        diagonal[i] = factor[end - 1]
      np.testing.assert_allclose(lower.T @ np.diag(diagonal) @ lower, _assembled_metric(m, d)[0], rtol=1e-8, atol=1e-10)
      self.assertLess(_metric_residual(m, d), 1e-5)

  def test_layout(self):
    """The exact symbolic fill reflects the declared dof order."""
    tree_first = mujoco.MjModel.from_xml_string(_xml(False))
    fruit_first = mujoco.MjModel.from_xml_string(_xml(True))
    layout = io._efm_layout(tree_first)
    reordered = io._efm_layout(fruit_first)
    self.assertTrue(layout["active"])
    self.assertEqual(int(layout["rownnz"].sum()), len(layout["colind"]))
    self.assertGreater(len(reordered["colind"]), len(layout["colind"]))

  def test_layout_is_the_symbolic_cholesky_structure(self):
    """Rows of a chain of coupled pairs hold the couplings and their fill, not every ancestor."""
    mjm, mjd, m, d = test_data.fixture(xml=_CHAIN, keyframe=0)
    self.assertTrue(m.efm_qH_coupled)
    # the dense symbolic factorization of M's pattern plus the coupled dof sets, last dof first
    pattern = np.zeros((mjm.nv, mjm.nv), dtype=bool)
    for i in range(mjm.nv):
      cols = mjm.M_colind[mjm.M_rowadr[i] : mjm.M_rowadr[i] + mjm.M_rownnz[i]]
      pattern[i, cols] = pattern[cols, i] = True
    for t in range(mjm.ntendon):
      start = mjm.ten_J_rowadr[t]
      dofs = mjm.ten_J_colind[start : start + mjm.ten_J_rownnz[t]]
      pattern[np.ix_(dofs, dofs)] = True
    for k in reversed(range(mjm.nv)):
      lower = np.flatnonzero(pattern[k, :k])
      pattern[np.ix_(lower, lower)] = True

    rownnz, rowadr, colind = (a.numpy() for a in (m.efm_qH_rownnz, m.efm_qH_rowadr, m.efm_qH_colind))
    for i in range(mjm.nv):
      np.testing.assert_array_equal(colind[rowadr[i] : rowadr[i] + rownnz[i]], np.flatnonzero(pattern[i, : i + 1]))
    layout = io._efm_layout(mjm)
    self.assertIsNone(io._efm_inverse_parents(layout))
    self.assertEqual(len(colind), len(layout["colind"]))
    self.assertEqual(set(colind[rowadr[-1] : rowadr[-1] + rownnz[-1]]), set(range(12, 24)))

    # the exact layout solves the same metric: MuJoCo's qacc_smooth, and a zero residual
    mjw.forward(m, d)
    self.assertLess(_metric_residual(m, d), 1e-5)
    mujoco.mj_forward(mjm, mjd)
    np.testing.assert_allclose(
      d.qacc_smooth.numpy()[0], mjd.qacc_smooth, rtol=1e-4, atol=1e-5 * np.max(np.abs(mjd.qacc_smooth))
    )
    # the per-level factorization reads the same schedule
    self.assertEqual(d.efm_qHLD64.shape[1], len(colind))

  @staticmethod
  def _serial_level_terms(layout, level):
    rowadr, rownnz, colind = (layout[key] for key in ("rowadr", "rownnz", "colind"))
    start, end = layout["level_offsets"][level : level + 2]
    for i, k, ki in layout["all_updates"][start:end]:
      for src in range(rowadr[k], ki + 1):
        dst = rowadr[i] + np.searchsorted(colind[rowadr[i] : rowadr[i] + rownnz[i]], colind[src])
        yield (dst, src, ki, rowadr[k] + rownnz[k] - 1)

  def test_deep_factor_layout_serial_oracle(self):
    """The grouped schedule preserves each destination's original serial subtraction order."""
    body = "".join(f'<body><joint name="j{i}"/><geom size=".1"/>' for i in range(140)) + "</body>" * 140
    tendon = '<tendon><fixed damping="1"><joint joint="j0" coef="1"/><joint joint="j139" coef="1"/></fixed></tendon>'
    mjm = mujoco.MjModel.from_xml_string(
      f'<mujoco><option integrator="discrete"/><worldbody>{body}</worldbody>{tendon}</mujoco>'
    )
    layout = io._efm_layout(mjm)
    groups = layout["factor_groups"]
    terms = layout["factor_terms"]
    group_terms = layout["factor_group_terms"]
    for level, (start, end) in enumerate(zip(layout["factor_offsets"], layout["factor_offsets"][1:])):
      expected = list(self._serial_level_terms(layout, level))
      begin, stop = groups[start, 1], groups[end, 1]
      np.testing.assert_array_equal(terms[begin:stop], expected)
      np.testing.assert_array_equal(terms[group_terms[begin:stop]], sorted(expected, key=lambda term: term[0]))
    self.assertGreater(len(terms), 262144)

  def test_grouped_factor_matches_serial_and_capture(self):
    mjm, _, m, d = test_data.fixture(xml=_xml(True), keyframe=0, nworld=3)
    layout = io._efm_layout(mjm)
    groups = np.diff(layout["factor_groups"][:, 1])
    self.assertTrue(np.any(groups >= 2), "the oracle must exercise multiple updates to one matrix entry")
    rowadr, rownnz = layout["rowadr"], layout["rownnz"]
    diagonals = rowadr + rownnz - 1
    # Unequal, positive definite sparse matrices using the model's coupled pattern.
    rng = np.random.default_rng(716)
    values = rng.uniform(-0.1, 0.1, (d.nworld, len(layout["colind"])))
    values[:, diagonals] = rng.uniform(5, 20, (d.nworld, m.nv))
    matrix = wp.array(values, dtype=wp.float64)
    factor = wp.empty_like(matrix)
    diag = wp.empty((d.nworld, m.nv), dtype=wp.float64)
    m.opt.deterministic = DeterminismType.ALL

    def serial(a):
      result = a.copy()
      offsets = layout["level_offsets"]
      for level in reversed(range(len(offsets) - 1)):
        for dst, src, ki, pivot in self._serial_level_terms(layout, level):
          result[:, dst] -= result[:, src] * result[:, ki] / result[:, pivot]
        for _, row, ki in layout["all_updates"][offsets[level] : offsets[level + 1]]:
          result[:, ki] /= result[:, diagonals[row]]
      return result, 1.0 / result[:, diagonals]

    def launch():
      mass64.factor_general(m, d, matrix, factor, diag, "efm_qH_")

    launch()  # compile before capture
    for actual, expected in zip((factor, diag), serial(values)):
      np.testing.assert_allclose(actual.numpy(), expected, atol=1e-16, rtol=2e-14)
    if wp.get_device().is_cuda:
      with wp.ScopedCapture() as capture:
        launch()
      for scale in (0.5, 2.0):
        matrix.assign(values * scale)
        wp.capture_launch(capture.graph)
        replayed = (factor.numpy(), diag.numpy())
        launch()
        for replay, eager, expected in zip(replayed, (factor.numpy(), diag.numpy()), serial(values * scale)):
          np.testing.assert_array_equal(replay, eager)
          np.testing.assert_allclose(replay, expected, atol=1e-16, rtol=2e-14)

  def test_layout_matches_m_without_couplings(self):
    """An uncoupled metric uses the native mass rows and their addresses."""
    xml = """
    <mujoco>
      <option integrator="discrete"/>
      <worldbody><body><joint/><geom size=".1"/><body><joint/><geom size=".1"/></body></body></worldbody>
    </mujoco>
    """
    mjm = mujoco.MjModel.from_xml_string(xml)
    with mock.patch.object(sparse_newton_cusolver, "MIN_ROW_NEWTON_NV", 0):
      layout = io._efm_layout(mjm)
    self.assertTrue(layout["active"])
    np.testing.assert_array_equal(layout["rownnz"], mjm.M_rownnz)
    np.testing.assert_array_equal(layout["rowadr"], mjm.M_rowadr)
    np.testing.assert_array_equal(layout["colind"], mjm.M_colind)
    np.testing.assert_array_equal(layout["madr"], np.arange(mjm.nC))

  def test_couplings_compare_enums_by_value(self):
    """Ball and free joint actuators, gain and bias types are read from the integer fields."""
    mjm = mujoco.MjModel.from_xml_string(
      """
      <mujoco>
        <option integrator="discrete"/>
        <worldbody>
          <body name="ball"><joint name="ball" type="ball"/><geom size=".1" mass="1"/></body>
          <body name="free" pos="1 0 0"><freejoint name="free"/><geom size=".1" mass="1"/></body>
          <body name="slider" pos="2 0 0"><joint name="slide" type="slide"/><geom size=".1" mass="1"/></body>
        </worldbody>
        <actuator>
          <general joint="ball" gear="1 0 0" biastype="affine" biasprm="0 -1 0"/>
          <general joint="free" gear="1 0 0 0 0 0" gaintype="affine" gainprm="1 .5 0"/>
          <motor joint="slide"/>
        </actuator>
      </mujoco>
      """
    )
    layout = io._efm_layout(mjm)
    pairs = layout["act_pair"][: layout["act_adr"][-1]]
    ball = pairs[pairs[:, 0] == 0, 1:]
    free = pairs[pairs[:, 0] == 1, 1:]
    self.assertEqual(set(ball.flat), {0, 1, 2})
    self.assertEqual(set(free.flat), {3, 4, 5, 6, 7, 8})
    self.assertNotIn(2, pairs[:, 0])

  def test_backbone_without_couplings(self):
    """Non-discrete models do not use the discrete effective factor."""
    implicitfast = mujoco.MjModel.from_xml_string(_xml(False).replace('integrator="discrete"', 'integrator="implicitfast"'))
    self.assertFalse(io._efm_layout(implicitfast)["active"])
    self.assertFalse(mjw.put_model(implicitfast).efm_qH_coupled)

  @parameterized.product(
    solver_=(mujoco.mjtSolver.mjSOL_CG, mujoco.mjtSolver.mjSOL_NEWTON),
    coupled=(True, False),
  )
  def test_row_free_coupled_trees_start_at_qacc_smooth(self, solver_, coupled):
    """Trees the metric couples start together, at qacc_smooth when no active row touches them."""
    # the branch and both fruit carry no rows; {arm, link} is the constrained set (see _arm_xml)
    xml = _arm_xml()
    mjm = mujoco.MjModel.from_xml_string(xml)
    mjm.opt.solver = solver_
    plant = [0, 1, 2]  # branch, fruit_a, fruit_b
    arm, link = mjm.ntree - 2, mjm.ntree - 1

    mjd = mujoco.MjData(mjm)
    mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
    mujoco.mj_forward(mjm, mjd)
    mjd.qacc_warmstart[:] = 1.0  # far from the solution in every tree
    free = np.isin(mjm.dof_treeid, plant)
    rowset = np.isin(mjm.dof_treeid, [arm, link])

    # no iterations: the start itself
    mjm.opt.iterations = 0
    m = mjw.put_model(mjm)
    m.efm_qH_coupled = coupled and m.efm_qH_coupled
    d = mjw.put_data(mjm, mjd)
    qacc_constraint = np.linspace(0.5, 2.0, mjm.nv, dtype=np.float32)[None]  # the previous step's constraint acceleration
    d.qacc_constraint.assign(qacc_constraint)
    d.solver_niter.fill_(1)  # the previous solve iterated: a friction-only world after an idle one holds its qacc
    mjw.forward(m, d)
    self.assertEqual(int(d.nefc.numpy()[0]), 1)
    qacc, qacc_smooth = d.qacc.numpy()[0], d.qacc_smooth.numpy()[0]
    np.testing.assert_array_equal(qacc[free], qacc_smooth[free])
    # the constrained set starts at qacc_smooth + the previous constraint acceleration
    np.testing.assert_allclose(qacc[rowset], qacc_smooth[rowset] + qacc_constraint[0][rowset], rtol=1e-5, atol=1e-5)
    self.assertFalse(np.allclose(qacc[rowset], 1.0))

    # converged, the solve matches MuJoCo
    mjm.opt.iterations = 100
    mjm.opt.ls_iterations = 50
    m = mjw.put_model(mjm)
    m.efm_qH_coupled = coupled and m.efm_qH_coupled
    d = mjw.put_data(mjm, mjd)
    mjw.forward(m, d)
    mujoco.mj_forward(mjm, mjd)
    scale = np.max(np.abs(mjd.qacc))
    np.testing.assert_allclose(d.qacc.numpy()[0], mjd.qacc, rtol=1e-3, atol=1e-4 * scale)

  def test_qacc_constraint_is_the_previous_constraint_acceleration(self):
    """A discrete step stores qacc - qacc_smooth for the next start; reset_data zeroes it."""
    xml = _xml(False, floor=True)
    _, _, m, d = test_data.fixture(xml=xml, keyframe=0, nworld=2, nconmax=64, njmax=256)
    self.assertEqual(float(np.abs(d.qacc_constraint.numpy()).max()), 0.0)  # a cold first step
    for _ in range(3):
      mjw.step(m, d)
    qacc_constraint = d.qacc_constraint.numpy()
    np.testing.assert_array_equal(qacc_constraint, d.qacc.numpy() - d.qacc_smooth.numpy())
    self.assertGreater(np.abs(qacc_constraint).max(), 0.0)  # the floor holds the fruit

    # only the discrete integrator keeps it
    _, _, m_fast, d_fast = test_data.fixture(
      xml=xml.replace('integrator="discrete"', 'integrator="implicitfast"'), keyframe=0, nconmax=64, njmax=256
    )
    for _ in range(3):
      mjw.step(m_fast, d_fast)
    self.assertEqual(float(np.abs(d_fast.qacc_constraint.numpy()).max()), 0.0)

    # a reset world forgets it, the other keeps it
    mjw.reset_data(m, d, reset=wp.array([True, False], dtype=bool))
    after = d.qacc_constraint.numpy()
    np.testing.assert_array_equal(after[0], 0.0)
    np.testing.assert_array_equal(after[1], qacc_constraint[1])


class SparseNewtonTest(parameterized.TestCase):
  """Compare the row-space Newton direction with the native dense Hessian."""

  def _contexts(self):
    _, _, m, d = test_data.fixture(
      xml=_xml(False, floor=True),
      keyframe=0,
      nworld=1,
      nconmax=64,
      njmax=128,
      overrides={
        "opt.solver": types.SolverType.NEWTON,
        "opt.cone": types.ConeType.ELLIPTIC,
        "opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE,
      },
    )
    self.assertTrue(m.is_sparse)
    self.assertTrue(m.efm_qH_coupled)
    # Capacity variations in these tests are explicit limits, not automatic workspaces.
    d.newton_row_capacity_auto = False
    # Generate the actual contact Jacobian, constraint groups and coupled metric factor.
    with mock.patch.object(sparse_newton_cusolver, "use_row_newton", return_value=False):
      mjw.forward(m, d)
      dense = solver.create_solver_context(m, d)
      solver.init_context(m, d, dense, grad=False)
    with mock.patch.object(sparse_newton_cusolver, "use_row_newton", return_value=True):
      sparse = solver.create_solver_context(m, d)
      solver.init_context(m, d, sparse, grad=False)
    n = int(d.nefc.numpy()[0])
    self.assertGreater(n, 0)
    self.assertLess(n, d.njmax)
    return m, d, dense, sparse, n

  def _set_contact_state(self, d, dense, sparse, state):
    n = int(d.nefc.numpy()[0])
    row_type = d.efc.type.numpy()[0]
    ids = d.efc.id.numpy()[0]
    addresses = d.contact.efc_address.numpy()
    dims = d.contact.dim.numpy()
    residual = dense.Jaref.numpy()
    states = d.efc.state.numpy()
    contacts = set()
    for row in range(n):
      if row_type[row] == int(types.ConstraintType.CONTACT_ELLIPTIC):
        contacts.add(int(ids[row]))
    self.assertNotEmpty(contacts)
    for contact in contacts:
      rows = addresses[contact, : dims[contact]]
      self.assertTrue(np.all((rows >= 0) & (rows < n)))
      states[0, rows] = int(state)
      # A nonzero tangent gives a well-defined cone curvature, with anisotropic friction.
      residual[0, rows] = 0.0
      residual[0, rows[0]] = -0.25
      residual[0, rows[1:]] = np.linspace(0.3, 0.7, len(rows) - 1)
    d.efc.state.assign(states)
    dense.Jaref.assign(residual)
    sparse.Jaref.assign(residual)

  def _directions(self, m, d, dense, sparse):
    with mock.patch.object(sparse_newton_cusolver, "use_row_newton", return_value=False):
      solver._update_gradient(m, d, dense)
    with mock.patch.object(sparse_newton_cusolver, "use_row_newton", return_value=True):
      solver._update_gradient(m, d, sparse)
    np.testing.assert_allclose(sparse.search.numpy(), dense.search.numpy(), rtol=3e-3, atol=3e-4)
    np.testing.assert_allclose(sparse.newton_decrement.numpy(), dense.newton_decrement.numpy(), rtol=3e-3, atol=3e-4)
    np.testing.assert_allclose(sparse.search_dot.numpy(), dense.search_dot.numpy(), rtol=5e-3, atol=3e-4)

  @parameterized.parameters(types.ConstraintState.CONE, types.ConstraintState.QUADRATIC, types.ConstraintState.SATISFIED)
  def test_contact_curvature_matches_dense(self, state):
    m, d, dense, sparse, _ = self._contexts()
    self._set_contact_state(d, dense, sparse, state)
    self._directions(m, d, dense, sparse)

  def test_direction_uses_double_precision_metric_factor(self):
    m, d, dense, sparse, _ = self._contexts()
    self._set_contact_state(d, dense, sparse, types.ConstraintState.CONE)
    # The float32 mirror is not the authoritative factor for the coupled metric.
    d.qHLD.zero_()
    d.qHDiagInv.zero_()
    with mock.patch.object(sparse_newton_cusolver, "use_row_newton", return_value=True):
      solver._sparse_newton_prepare(m, d, sparse)
    self._directions(m, d, dense, sparse)

  def test_row_capacity_preserves_forward_result(self):
    m, d, _, _, n = self._contexts()
    results = []
    with mock.patch.object(sparse_newton_cusolver, "use_row_newton", return_value=True):
      for capacity in (min(d.njmax, m.nv), n):
        d.newton_row_capacity = capacity
        mjw.forward(m, d)
        self.assertFalse(int(d.overflow.numpy()[0]) & int(types.OverflowType.NEWTON_ROWS))
        results.append((d.qacc.numpy().copy(), d.qfrc_constraint.numpy().copy()))
    for original, bounded in zip(*results):
      np.testing.assert_array_equal(original, bounded)

  def test_row_overflow_only_stops_affected_world(self):
    nefc = wp.array([3, 5], dtype=int)
    done = wp.zeros(2, dtype=bool)
    nsolving = wp.array([2], dtype=int)
    overflow = wp.zeros(2, dtype=int)
    wp.launch(solver._sparse_newton_overflow, dim=2, inputs=[nefc, 4], outputs=[done, nsolving, overflow])
    np.testing.assert_array_equal(done.numpy(), [False, True])
    np.testing.assert_array_equal(nsolving.numpy(), [1])
    np.testing.assert_array_equal(overflow.numpy(), [0, int(types.OverflowType.NEWTON_ROWS)])

  def test_row_capacity_overflow_flags_world(self):
    m, d, _, _, n = self._contexts()
    d.newton_row_capacity = max(1, n - 1)
    d.newton_row_capacity_auto = False
    self.assertLess(d.newton_row_capacity, n)
    with mock.patch.object(sparse_newton_cusolver, "use_row_newton", return_value=True):
      mjw.forward(m, d)
    self.assertTrue(int(d.overflow.numpy()[0]) & int(types.OverflowType.NEWTON_ROWS))

  def test_row_capacity_overflow_survives_graph_replay(self):
    if not wp.get_device().is_cuda:
      self.skipTest("CUDA graph capture needs a CUDA device")
    m, d, _, _, n = self._contexts()
    d.newton_row_capacity = n - 1
    d.newton_row_capacity_auto = False
    with mock.patch.object(sparse_newton_cusolver, "use_row_newton", return_value=True):
      mjw.forward(m, d)
      self.assertTrue(int(d.overflow.numpy()[0]) & int(types.OverflowType.NEWTON_ROWS))
      d.overflow.zero_()
      with wp.ScopedCapture() as capture:
        mjw.forward(m, d)
      wp.capture_launch(capture.graph)
    self.assertTrue(int(d.overflow.numpy()[0]) & int(types.OverflowType.NEWTON_ROWS))

  def test_more_rows_than_dofs_use_row_capacity_or_overflow(self):
    equalities = "<equality>" + '<joint joint1="root"/>' * 24 + "</equality>"
    xml = _xml(False, floor=True).replace("  <actuator>", equalities + "\n  <actuator>")
    _, _, m, d = test_data.fixture(
      xml=xml,
      keyframe=0,
      nworld=1,
      nconmax=64,
      njmax=128,
      overrides={
        "opt.solver": types.SolverType.NEWTON,
        "opt.cone": types.ConeType.ELLIPTIC,
        "opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE,
      },
    )
    self.assertGreater(int(d.nefc.numpy()[0]), m.nv)
    d.newton_row_capacity_auto = False
    with mock.patch.object(sparse_newton_cusolver, "use_row_newton", return_value=False):
      mjw.forward(m, d)
    reference = d.qacc.numpy().copy()

    with mock.patch.object(sparse_newton_cusolver, "use_row_newton", return_value=True):
      d.newton_row_capacity = m.nv
      d.newton_row_capacity_auto = False
      mjw.forward(m, d)
      self.assertTrue(int(d.overflow.numpy()[0]) & int(types.OverflowType.NEWTON_ROWS))

      d.overflow.zero_()
      d.newton_row_capacity = d.njmax
      mjw.forward(m, d)
      self.assertFalse(int(d.overflow.numpy()[0]) & int(types.OverflowType.NEWTON_ROWS))
      np.testing.assert_allclose(d.qacc.numpy(), reference, rtol=3e-3, atol=3e-4)
      if wp.get_device().is_cuda:
        with wp.ScopedCapture() as capture:
          mjw.forward(m, d)
        wp.capture_launch(capture.graph)
        self.assertFalse(int(d.overflow.numpy()[0]) & int(types.OverflowType.NEWTON_ROWS))
        np.testing.assert_allclose(d.qacc.numpy(), reference, rtol=3e-3, atol=3e-4)

  def test_full_solve_matches_dense(self):
    results = []
    for sparse in (False, True):
      _, _, m, d = test_data.fixture(
        xml=_xml(False, floor=True),
        keyframe=0,
        nworld=1,
        nconmax=64,
        njmax=128,
        overrides={
          "opt.solver": types.SolverType.NEWTON,
          "opt.cone": types.ConeType.ELLIPTIC,
          "opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE,
        },
      )
      with mock.patch.object(sparse_newton_cusolver, "use_row_newton", return_value=sparse):
        mjw.forward(m, d)
      self.assertGreater(int(d.nefc.numpy()[0]), 0)
      results.append((d.qacc.numpy(), d.qfrc_constraint.numpy()))
    for dense, sparse in zip(*results):
      np.testing.assert_allclose(sparse, dense, rtol=3e-3, atol=3e-4)

  def test_capture_replay_with_changing_row_count(self):
    if not wp.get_device().is_cuda:
      self.skipTest("CUDA graph capture needs a CUDA device")
    m, d, dense, sparse, n = self._contexts()
    self._set_contact_state(d, dense, sparse, types.ConstraintState.CONE)
    # Compile all kernels before capture; the graph must read nefc at replay time.
    self._directions(m, d, dense, sparse)
    with mock.patch.object(sparse_newton_cusolver, "use_row_newton", return_value=True):
      with wp.ScopedCapture() as capture:
        solver._update_gradient(m, d, sparse)
    nblocks = d.efc.jtdaj_nblock.numpy().copy()
    for count in (0, n, 0, n):
      d.nefc.fill_(count)
      d.efc.jtdaj_nblock.assign(nblocks if count else np.zeros_like(nblocks))
      with mock.patch.object(sparse_newton_cusolver, "use_row_newton", return_value=False):
        solver._update_gradient(m, d, dense)
      wp.capture_launch(capture.graph)
      np.testing.assert_allclose(sparse.search.numpy(), dense.search.numpy(), rtol=3e-3, atol=3e-4)
      np.testing.assert_allclose(sparse.newton_decrement.numpy(), dense.newton_decrement.numpy(), rtol=3e-3, atol=3e-4)

  def test_capture_rebuilds_cache_after_jacobian_changes(self):
    if not wp.get_device().is_cuda:
      self.skipTest("CUDA graph capture needs a CUDA device")
    m, d, dense, sparse, _ = self._contexts()
    self._set_contact_state(d, dense, sparse, types.ConstraintState.CONE)
    self._directions(m, d, dense, sparse)
    with mock.patch.object(sparse_newton_cusolver, "use_row_newton", return_value=True):
      with wp.ScopedCapture() as capture:
        solver._sparse_newton_prepare(m, d, sparse)
        solver._update_gradient(m, d, sparse)
    jac = d.efc.J.numpy().copy()
    for scale in (0.7, 1.3, 1.0):
      d.efc.J.assign(jac * scale)
      with mock.patch.object(sparse_newton_cusolver, "use_row_newton", return_value=False):
        solver._update_gradient(m, d, dense)
      wp.capture_launch(capture.graph)
      np.testing.assert_allclose(sparse.search.numpy(), dense.search.numpy(), rtol=3e-3, atol=3e-4)

  def test_two_solves_in_graph_match_eager(self):
    if not wp.get_device().is_cuda:
      self.skipTest("CUDA graph capture needs a CUDA device")

    def run(graph):
      _, _, m, d = test_data.fixture(
        xml=_xml(False, floor=True),
        keyframe=0,
        nworld=1,
        nconmax=64,
        njmax=128,
        overrides={
          "opt.solver": types.SolverType.NEWTON,
          "opt.cone": types.ConeType.ELLIPTIC,
          "opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE,
        },
      )
      with mock.patch.object(sparse_newton_cusolver, "use_row_newton", return_value=True):
        mjw.step(m, d)
        if graph:
          with wp.ScopedCapture() as capture:
            mjw.step(m, d)
            mjw.step(m, d)
          wp.capture_launch(capture.graph)
        else:
          mjw.step(m, d)
          mjw.step(m, d)
      return d.qpos.numpy(), d.qvel.numpy(), d.qacc.numpy()

    for eager, captured in zip(run(False), run(True)):
      np.testing.assert_allclose(captured, eager, rtol=3e-3, atol=3e-4)

  def test_fresh_torch_stream_captured_steps_match_eager(self):
    if not wp.get_device().is_cuda:
      self.skipTest("CUDA graph capture needs a CUDA device")
    import torch

    def make():
      _, _, m, d = test_data.fixture(
        xml=_xml(False, floor=True),
        keyframe=0,
        nworld=1,
        nconmax=64,
        njmax=128,
        overrides={
          "opt.solver": types.SolverType.NEWTON,
          "opt.cone": types.ConeType.ELLIPTIC,
          "opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE,
        },
      )
      return m, d

    reference_model, reference = make()
    captured_model, captured = make()
    with mock.patch.object(sparse_newton_cusolver, "use_row_newton", return_value=True):
      mjw.step(reference_model, reference)
      mjw.step(captured_model, captured)
      wp.synchronize()
      for _ in range(2):
        torch_stream = torch.cuda.Stream()
        stream = wp.stream_from_torch(torch_stream)
        with wp.ScopedStream(stream):
          with wp.ScopedCapture(stream=stream, capture_mode=wp.CaptureMode.RELAXED) as capture:
            mjw.step(captured_model, captured)
          for _ in range(3):
            wp.capture_launch(capture.graph, stream=stream)
            wp.synchronize_stream(stream)
            with wp.ScopedDevice("cuda:0"):
              mjw.step(reference_model, reference)
            wp.synchronize()
            for name in ("qpos", "qvel", "qacc"):
              np.testing.assert_allclose(
                getattr(captured, name).numpy(), getattr(reference, name).numpy(), rtol=1e-6, atol=1e-7
              )
        self.assertEqual(int(captured.overflow.numpy()[0]), 0)

  @parameterized.parameters(False, True)
  def test_more_constraints_than_dofs_matches_dense(self, graph):
    if graph and not wp.get_device().is_cuda:
      self.skipTest("CUDA graph capture needs a CUDA device")
    geom = '<geom type="sphere" size=".035" mass=".15" contype="2"/>'
    xml = _xml(False, floor=True).replace(geom, geom * 7)
    results = []
    for sparse in (False, True):
      _, _, m, d = test_data.fixture(
        xml=xml,
        keyframe=0,
        nworld=1,
        nconmax=64,
        njmax=128,
        overrides={
          "opt.solver": types.SolverType.NEWTON,
          "opt.cone": types.ConeType.ELLIPTIC,
          "opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE,
        },
      )
      if sparse:
        d.newton_row_capacity = d.njmax
      with mock.patch.object(sparse_newton_cusolver, "use_row_newton", return_value=sparse):
        if graph:
          mjw.forward(m, d)  # prepare the cuSOLVER handle on this stream before capture
          with wp.ScopedCapture() as capture:
            mjw.forward(m, d)
          wp.capture_launch(capture.graph)
        else:
          mjw.forward(m, d)
      self.assertGreater(int(d.nefc.numpy()[0]), m.nv)
      self.assertFalse(int(d.overflow.numpy()[0]) & int(types.OverflowType.NEWTON_ROWS))
      results.append((d.qacc.numpy(), d.qfrc_constraint.numpy()))
    for dense, sparse in zip(*results):
      np.testing.assert_allclose(sparse, dense, rtol=3e-3, atol=3e-4)


class DiscreteCoupledRolloutTest(parameterized.TestCase):
  """Discrete rollouts of the branch with its floor contacts, deterministic, bitwise run to run."""

  def _rollout(self, solver: str, nstep: int, graph: bool):
    _, _, m, d = test_data.fixture(
      xml=_xml(False, floor=True),
      keyframe=0,
      nworld=2,
      overrides={"opt.solver": solver},
      nconmax=64,
      njmax=256,
    )
    self.assertTrue(m.efm_qH_coupled)
    m.opt.deterministic = DeterminismType.ALL
    qvel = d.qvel.numpy()
    qvel[1] *= -0.5
    d.qvel = wp.array(qvel, dtype=float)

    nefc = []
    mjw.step(m, d)  # compile outside a capture
    nefc.append(d.nefc.numpy().max())
    if graph:
      with wp.ScopedCapture() as capture:  # recorded, not run
        mjw.step(m, d)
      step = lambda: wp.capture_launch(capture.graph)  # noqa: E731
    else:
      step = lambda: mjw.step(m, d)  # noqa: E731
    for _ in range(nstep - 1):
      step()
      nefc.append(d.nefc.numpy().max())
    self.assertGreater(max(nefc), 0)  # the contacts are active: the solver iterates
    return [a.numpy() for a in (d.qpos, d.qvel, d.qacc, d.qacc_warmstart, d.qacc_constraint, d.efm_qHLD64)]

  @parameterized.product(solver=["NEWTON", "CG"], graph=[False, True])
  def test_rollout_bitwise(self, solver, graph):
    """Two rollouts, eager or replayed from a captured graph, agree to the bit."""
    if graph and not wp.get_device().is_cuda:
      self.skipTest("CUDA graph capture needs a CUDA device")
    first, second = (self._rollout(solver, 20, graph) for _ in range(2))
    for a, b in zip(first, second):
      np.testing.assert_array_equal(a, b)
    if graph:  # a replayed graph carries qacc_constraint from step to step like the eager launches
      for a, b in zip(first, self._rollout(solver, 20, False)):
        np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
  wp.init()
  absltest.main()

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
"""Consumer-visible tests of discrete contact regularization."""

from unittest import mock

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp._src import contact_metric
from mujoco_warp._src.types import ConeType
from mujoco_warp._src.types import DeterminismType
from mujoco_warp._src.types import EnableBit
from mujoco_warp._src.types import SolverType


def _model(angle, *, flex=False, cone="elliptic", condim=1, extra_bodies=0):
  c, s = np.cos(angle), np.sin(angle)
  flex_xml = '<flexcomp name="cloth" type="grid" count="2 2 1" spacing=".1 .1 .1" pos="0 0 5" dim="2" mass="1"/>' if flex else ''
  extras = ''.join(
    '<body><joint type="slide" axis="1 0 0"/><geom size=".01" mass=".1" contype="0" conaffinity="0"/></body>'
    for _ in range(extra_bodies)
  )
  return mujoco.MjModel.from_xml_string(f'''
    <mujoco>
      <option integrator="discrete" timestep=".002" gravity="0 0 0" cone="{cone}"/>
      <worldbody>
        <geom type="plane" size="3 3 .1" condim="{condim}" solimp=".95 .95 .001"/>
        <body pos="0 0 .9999">
          <joint name="x" type="slide" axis="{c} 0 {s}" stiffness="100000" damping=".03" armature=".02"/>
          <joint name="z" type="slide" axis="{-s} 0 {c}" stiffness="100000" damping=".03" armature=".01"/>
          <geom type="sphere" size="1" mass=".0021715" condim="{condim}" solimp=".95 .95 .001"/>
        </body>
        {flex_xml}
        {extras}
      </worldbody>
      <tendon><fixed name="spring" stiffness="10000" damping="3"><joint joint="x" coef=".7"/><joint joint="z" coef="1.3"/></fixed></tendon>
      <actuator><position tendon="spring" kp="3000" kv="1"/></actuator>
    </mujoco>
  ''')


@wp.kernel
def _record_normal(
  tick: wp.array[int],
  qpos: wp.array2d[float],
  qvel: wp.array2d[float],
  nacon: wp.array[int],
  s: float,
  c: float,
  out: wp.array2d[float],
):
  i = tick[0]
  out[i, 0] = s * qpos[0, 0] + c * qpos[0, 1]
  out[i, 1] = s * qvel[0, 0] + c * qvel[0, 1]
  out[i, 2] = float(nacon[0])
  tick[0] = i + 1


def _dense_jac(m, d, row):
  if m.is_sparse:
    out = np.zeros(m.nv)
    adr = d.efc.J_rowadr.numpy()[0, row]
    n = d.efc.J_rownnz.numpy()[0, row]
    cols = d.efc.J_colind.numpy()[0, 0, adr:adr+n]
    out[cols] = d.efc.J.numpy()[0, 0, adr:adr+n]
    return out
  return d.efc.J.numpy()[0, row, :m.nv]


class ContactMetricTest(parameterized.TestCase):
  @parameterized.product(
    angle=(0.0, np.pi / 4), sparse=(False, True), nworld=(1, 2),
    cone=("elliptic", "pyramidal"), device=("cpu", "cuda:0"),
  )
  def test_normal_diagonal_matches_full_coupled_metric(self, angle, sparse, nworld, cone, device):
    """The physical contact diagonal includes tendon, actuator and armature terms."""
    if device == "cuda:0" and not wp.is_cuda_available():
      self.skipTest("CUDA is not available")
    mjm = _model(angle, cone=cone, condim=3)
    mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE if sparse else mujoco.mjtJacobian.mjJAC_DENSE
    mjd = mujoco.MjData(mjm)
    with wp.ScopedDevice(device):
      m = mjw.put_model(mjm)
      d = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=16, njmax=32)
      mjw.forward(m, d)
      self.assertGreater(int(d.nacon.numpy()[0]), 0)
      row = int(d.contact.efc_address.numpy()[0, 0])
      self.assertGreaterEqual(row, 0)
      actual = d.efc.D.numpy()[:, row].copy()
      j = _dense_jac(m, d, row)
      if cone == "pyramidal":
        second = int(d.contact.efc_address.numpy()[0, 1])
        j = 0.5 * (j + _dense_jac(m, d, second))
      nnz, adr, col = m.efm_qH_rownnz.numpy(), m.efm_qH_rowadr.numpy(), m.efm_qH_colind.numpy()
      packed = d.efm_qH64.numpy()[0]
      H = np.zeros((m.nv, m.nv))
      for i in range(m.nv):
        for k in range(adr[i], adr[i] + nnz[i]):
          H[i, col[k]] = H[col[k], i] = packed[k]
      normal_mass = j @ np.linalg.solve(H, j)
      pair = d.contact.geom.numpy()[0]
      bodies = m.geom_bodyid.numpy()[pair]
      invweight = m.body_invweight0.numpy()[0, bodies, 0].sum()
      mjw.make_constraint(m, d)
      initial = float(d.efc.D.numpy()[0, row])
      np.testing.assert_allclose(actual, initial * invweight / normal_mass, rtol=2e-5)
      self.assertEqual(int(d.overflow.numpy()[0]), 0)

  @parameterized.product(nworld=(3, 5), sparse=(False, True), cone=("elliptic", "pyramidal"), sleep=(False, True))
  def test_cuda_bounded_contact_workspace_matches_full(self, nworld, sparse, cone, sleep):
    """World batches preserve contact outputs, overflow, and captured replay bit for bit."""
    if not wp.is_cuda_available():
      self.skipTest("CUDA is not available")
    mjm = _model(np.pi / 4, cone=cone, condim=3)
    mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE if sparse else mujoco.mjtJacobian.mjJAC_DENSE
    with wp.ScopedDevice("cuda:0"):
      m = mjw.put_model(mjm)
      m.opt.deterministic = DeterminismType.ALL
      d = mjw.put_data(mjm, mujoco.MjData(mjm), nworld=nworld, nconmax=16, njmax=32)
      qpos = d.qpos.numpy()
      qpos[:, 1] = np.linspace(-0.0002, -0.002, nworld) / np.cos(np.pi / 4)
      qpos[1, 1] = 0.02
      d.qpos.assign(qpos)
      qvel = d.qvel.numpy()
      qvel[:, 0] = np.linspace(0.01, 0.05, nworld)
      d.qvel.assign(qvel)
      mjw.forward(m, d)
      mjw.make_constraint(m, d)
      self.assertGreater(np.count_nonzero(d.nefc.numpy()), 1)

      if sleep:
        m.opt.enableflags |= EnableBit.SLEEP
        awake = d.tree_awake.numpy()
        awake[:] = 1
        awake[2, :] = 0
        d.tree_awake.assign(awake)

      # Exercise the adhesion correction as well as D.
      m.flg_adhesion = True
      d.contact.adhesion.assign(np.full(d.contact.adhesion.shape, 0.5, dtype=np.float32))
      initial_d = d.efc.D.numpy().copy()
      initial_aref = d.efc.aref.numpy().copy()
      original_maxrow = d._contact_metric_workspace[0].shape[2]
      self.assertGreater(original_maxrow, 1)

      for maxrow in (original_maxrow, 1):
        bytes_per_world = d.njmax * maxrow * (4 + 8)
        metric_bytes = nworld * d.njmax * 8
        with mock.patch.object(contact_metric, "_CONTACT_METRIC_BUDGET_BYTES", metric_bytes + nworld * bytes_per_world):
          contact_metric.init_workspace(d, maxrow)
        full = d._contact_metric_workspace
        budget = metric_bytes + 2 * bytes_per_world
        with mock.patch.object(contact_metric, "_CONTACT_METRIC_BUDGET_BYTES", budget):
          contact_metric.init_workspace(d, maxrow)
        bounded = d._contact_metric_workspace
        self.assertEqual(full[0].shape[0], nworld)
        self.assertEqual(bounded[0].shape[0], 2)
        self.assertLessEqual(sum(a.size * wp.types.type_size_in_bytes(a.dtype) for a in bounded), budget)

        def reset():
          d.efc.D.assign(initial_d)
          d.efc.aref.assign(initial_aref)
          d.overflow.zero_()

        def outputs():
          return d.efc.D.numpy().copy(), d.efc.aref.numpy().copy(), d.overflow.numpy().copy()

        d._contact_metric_workspace = full
        reset()
        contact_metric.regularize(m, d)
        expected = outputs()
        if maxrow == 1:
          self.assertTrue(np.any(expected[2]))
        else:
          self.assertFalse(np.any(expected[2]))
          nefc = d.nefc.numpy()
          self.assertTrue(any(np.any(expected[0][w, :nefc[w]] != initial_d[w, :nefc[w]]) for w in range(nworld)))

        d._contact_metric_workspace = bounded
        reset()
        contact_metric.regularize(m, d)
        for actual, reference in zip(outputs(), expected):
          np.testing.assert_array_equal(actual.view(np.uint8), reference.view(np.uint8))

        with wp.ScopedCapture() as capture:
          contact_metric.regularize(m, d)
        for _ in range(2):
          reset()
          wp.capture_launch(capture.graph)
          for actual, reference in zip(outputs(), expected):
            np.testing.assert_array_equal(actual.view(np.uint8), reference.view(np.uint8))

  @parameterized.parameters("elliptic", "pyramidal")
  def test_cuda_single_world_inverse_workspace_budget(self, cone):
    """The one-world minimum retains both inverse-metric paths and graph replay."""
    if not wp.is_cuda_available():
      self.skipTest("CUDA is not available")
    # Allocate the inverse with the eligible elliptic model, then exercise the
    # general inverse path too, as when the live cone changes after capture.
    mjm = _model(np.pi / 4, cone="elliptic", condim=3, extra_bodies=254)
    mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
    with wp.ScopedDevice("cuda:0"):
      m = mjw.put_model(mjm)
      m.opt.deterministic = DeterminismType.ALL
      d = mjw.put_data(mjm, mujoco.MjData(mjm), nconmax=16, njmax=32)
      self.assertGreater(d.efm_inverse64.shape[1], 0)
      m.opt.cone = ConeType.ELLIPTIC if cone == "elliptic" else ConeType.PYRAMIDAL
      mjw.forward(m, d)
      mjw.make_constraint(m, d)
      initial_d = d.efc.D.numpy().copy()
      initial_aref = d.efc.aref.numpy().copy()
      original_maxrow = d._contact_metric_workspace[0].shape[2]
      self.assertGreater(original_maxrow, 1)

      for maxrow in (original_maxrow, 1):
        with mock.patch.object(contact_metric, "_CONTACT_METRIC_BUDGET_BYTES", 1 << 30):
          contact_metric.init_workspace(d, maxrow)
        full = d._contact_metric_workspace
        with mock.patch.object(contact_metric, "_CONTACT_METRIC_BUDGET_BYTES", 1):
          contact_metric.init_workspace(d, maxrow)
        bounded = d._contact_metric_workspace
        self.assertEqual(bounded[0].shape[0], 1)

        def reset():
          d.efc.D.assign(initial_d)
          d.efc.aref.assign(initial_aref)
          d.overflow.zero_()

        def outputs():
          return d.efc.D.numpy().copy(), d.efc.aref.numpy().copy(), d.overflow.numpy().copy()

        d._contact_metric_workspace = full
        reset()
        contact_metric.regularize(m, d)
        expected = outputs()
        if maxrow == 1:
          self.assertTrue(np.any(expected[2]))
        else:
          self.assertFalse(np.any(expected[2]))

        d._contact_metric_workspace = bounded
        reset()
        contact_metric.regularize(m, d)
        for actual, reference in zip(outputs(), expected):
          np.testing.assert_array_equal(actual.view(np.uint8), reference.view(np.uint8))

        with wp.ScopedCapture() as capture:
          contact_metric.regularize(m, d)
        for _ in range(2):
          reset()
          wp.capture_launch(capture.graph)
          for actual, reference in zip(outputs(), expected):
            np.testing.assert_array_equal(actual.view(np.uint8), reference.view(np.uint8))

  def test_make_data_matches_imported_contact_result(self):
    """A freshly constructed Data object supports the same exact contact solve."""
    mjm = _model(np.pi / 4, condim=3)
    mjd = mujoco.MjData(mjm)
    with wp.ScopedDevice("cpu"):
      m = mjw.put_model(mjm)
      created = mjw.make_data(mjm, nconmax=16, njmax=32)
      imported = mjw.put_data(mjm, mjd, nconmax=16, njmax=32)
      mjw.forward(m, created)
      mjw.forward(m, imported)
      row = int(created.contact.efc_address.numpy()[0, 0])
      self.assertGreaterEqual(row, 0)
      self.assertEqual(row, int(imported.contact.efc_address.numpy()[0, 0]))
      np.testing.assert_allclose(created.efc.D.numpy()[0, row], imported.efc.D.numpy()[0, row], rtol=1e-6)
      np.testing.assert_allclose(created.qacc.numpy(), imported.qacc.numpy(), rtol=1e-6, atol=1e-6)

  @parameterized.parameters(False, True)
  def test_cuda_sparse_inverse_contact_matches_coupled_metric(self, use_cg):
    """The accelerated sparse contact row transform preserves the exact metric."""
    if not wp.is_cuda_available():
      self.skipTest("CUDA is not available")
    mjm = _model(np.pi / 4, condim=3, extra_bodies=254)
    mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
    mjd = mujoco.MjData(mjm)
    with wp.ScopedDevice("cuda:0"):
      m = mjw.put_model(mjm)
      m.opt.deterministic = DeterminismType.ALL
      if use_cg:
        m.opt.solver = SolverType.CG
      d = mjw.put_data(mjm, mjd, nconmax=16, njmax=32, newton_row_capacity=1 if use_cg else 32)
      self.assertGreater(d.efm_inverse64.shape[1], 0)
      with wp.ScopedCapture() as capture:
        mjw.forward(m, d)
      wp.capture_launch(capture.graph)
      first_acc = d.qacc.numpy().copy()
      row = int(d.contact.efc_address.numpy()[0, 0])
      self.assertGreaterEqual(row, 0)
      if use_cg:
        self.assertGreater(int(d.nefc.numpy()[0]), d.newton_row_capacity)
      actual = float(d.efc.D.numpy()[0, row])
      j = _dense_jac(m, d, row)
      nnz, adr, col = m.efm_qH_rownnz.numpy(), m.efm_qH_rowadr.numpy(), m.efm_qH_colind.numpy()
      packed = d.efm_qH64.numpy()[0]
      H = np.zeros((m.nv, m.nv))
      for i in range(m.nv):
        for k in range(adr[i], adr[i] + nnz[i]):
          H[i, col[k]] = H[col[k], i] = packed[k]
      normal_mass = j @ np.linalg.solve(H, j)
      pair = d.contact.geom.numpy()[0]
      bodies = m.geom_bodyid.numpy()[pair]
      invweight = m.body_invweight0.numpy()[0, bodies, 0].sum()
      mjw.make_constraint(m, d)
      initial = float(d.efc.D.numpy()[0, row])
      np.testing.assert_allclose(actual, initial * invweight / normal_mass, rtol=2e-5)
      wp.capture_launch(capture.graph)
      np.testing.assert_array_equal(first_acc, d.qacc.numpy())
      self.assertEqual(int(d.overflow.numpy()[0]), 0)

  @parameterized.parameters(0, 15, 30, 45, 60, 75, 90)
  def test_rotated_loaded_contact_settles_on_cuda(self, degrees):
    """A rotated coordinate system must not cause loaded contact chatter."""
    if not wp.is_cuda_available():
      self.skipTest("CUDA is not available")
    angle = np.deg2rad(degrees)
    c, s = float(np.cos(angle)), float(np.sin(angle))
    mjm = mujoco.MjModel.from_xml_string(f'''
      <mujoco>
        <option integrator="discrete" timestep=".002" gravity="0 0 0" solver="Newton"
                iterations="500" tolerance="1e-8" cone="elliptic" impratio="10"/>
        <worldbody>
          <geom type="plane" size="3 3 .01" friction=".505 0 0" condim="1"
                solref=".005714103746 .42" solimp=".95 .95 .00150335626 .5 2"/>
          <body pos="0 0 1">
            <joint type="slide" axis="{c} 0 {s}" stiffness="100000" damping=".03"/>
            <joint type="slide" axis="{-s} 0 {c}" stiffness="100000" damping=".03"/>
            <geom type="sphere" size="1" mass=".0021715266617345057" friction=".505 0 0" condim="1"
                  solref=".006758744312 .42" solimp=".95 .95 .00177819673 .5 2"/>
          </body>
        </worldbody>
      </mujoco>
    ''')
    mjd = mujoco.MjData(mjm)
    mjd.qpos[:] = [-s * .000169389, -c * .000169389]
    mjd.qvel[:] = [.05 * c + .1927467 * s, -.05 * s + .1927467 * c]
    mjd.qfrc_applied[:] = [-57.534451 * s, -57.534451 * c]
    with wp.ScopedDevice("cuda:0"):
      m = mjw.put_model(mjm)
      d = mjw.put_data(mjm, mjd, nconmax=16, njmax=32, newton_row_capacity=32)
      tick = wp.zeros(1, dtype=int)
      trace = wp.zeros((2000, 3), dtype=float)
      with wp.ScopedCapture() as capture:
        mjw.step(m, d)
        wp.launch(_record_normal, 1, [tick, d.qpos, d.qvel, d.nacon, s, c, trace])
      for _ in range(2000):
        wp.capture_launch(capture.graph)
      window = trace.numpy()[-500:]
      self.assertLess(float(np.ptp(window[:, 0])), 1e-6)
      self.assertLess(float(np.max(np.abs(window[:, 1]))), 1e-4)
      self.assertTrue(np.all(window[:, 2] == 1))
      self.assertEqual(int(d.overflow.numpy()[0]), 0)

  def test_captured_contact_replays_after_solver_and_cone_changes(self):
    """Changing solver or cone must not invalidate an existing captured contact solve."""
    if not wp.is_cuda_available():
      self.skipTest("CUDA is not available")
    mjm = _model(np.pi / 4, condim=3, extra_bodies=254)
    mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
    mjd = mujoco.MjData(mjm)
    with wp.ScopedDevice("cuda:0"):
      m = mjw.put_model(mjm)
      m.opt.deterministic = DeterminismType.ALL
      d = mjw.put_data(mjm, mjd, nconmax=16, njmax=32, newton_row_capacity=32)
      with wp.ScopedCapture() as capture:
        mjw.forward(m, d)
      wp.capture_launch(capture.graph)
      initial_acc = d.qacc.numpy().copy()

      m.opt.solver = SolverType.CG
      m.opt.cone = ConeType.PYRAMIDAL
      mjw.forward(m, d)
      row = int(d.contact.efc_address.numpy()[0, 0])
      second = int(d.contact.efc_address.numpy()[0, 1])
      self.assertGreaterEqual(row, 0)
      self.assertGreaterEqual(second, 0)
      actual = float(d.efc.D.numpy()[0, row])
      j = 0.5 * (_dense_jac(m, d, row) + _dense_jac(m, d, second))
      nnz, adr, col = m.efm_qH_rownnz.numpy(), m.efm_qH_rowadr.numpy(), m.efm_qH_colind.numpy()
      packed = d.efm_qH64.numpy()[0]
      H = np.zeros((m.nv, m.nv))
      for i in range(m.nv):
        for k in range(adr[i], adr[i] + nnz[i]):
          H[i, col[k]] = H[col[k], i] = packed[k]
      normal_mass = j @ np.linalg.solve(H, j)
      bodies = m.geom_bodyid.numpy()[d.contact.geom.numpy()[0]]
      invweight = m.body_invweight0.numpy()[0, bodies, 0].sum()
      mjw.make_constraint(m, d)
      initial = float(d.efc.D.numpy()[0, row])
      np.testing.assert_allclose(actual, initial * invweight / normal_mass, rtol=2e-5)

      m.opt.solver = SolverType.NEWTON
      m.opt.cone = ConeType.ELLIPTIC
      wp.capture_launch(capture.graph)
      np.testing.assert_array_equal(initial_acc, d.qacc.numpy())
      self.assertEqual(int(d.overflow.numpy()[0]), 0)

  @parameterized.parameters("cpu", "cuda:0")
  def test_flex_keeps_existing_diagonal(self, device):
    """A model containing flex retains the existing backbone regularization."""
    if device == "cuda:0" and not wp.is_cuda_available():
      self.skipTest("CUDA is not available")
    mjm = _model(np.pi / 4, flex=True)
    mjd = mujoco.MjData(mjm)
    with wp.ScopedDevice(device):
      m = mjw.put_model(mjm)
      d = mjw.put_data(mjm, mjd, nconmax=64, njmax=256)
      mjw.forward(m, d)
      row = int(d.contact.efc_address.numpy()[0, 0])
      self.assertGreaterEqual(row, 0)
      actual = float(d.efc.D.numpy()[0, row])
      j = _dense_jac(m, d, row)
      adr, nnz = m.M_rowadr.numpy(), m.M_rownnz.numpy()
      diagonal = adr + nnz - 1
      M = d.M.numpy()[0, diagonal]
      qH = d.qH.numpy()[0, diagonal]
      scale = np.sum(j*j/qH) / np.sum(j*j/M)
      mjw.make_constraint(m, d)
      initial = float(d.efc.D.numpy()[0, row])
      np.testing.assert_allclose(actual, initial / scale, rtol=2e-5)


if __name__ == "__main__":
  absltest.main()

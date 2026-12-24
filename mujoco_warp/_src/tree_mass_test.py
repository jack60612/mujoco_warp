# Copyright 2026 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

"""Consumer-visible checks for the graph-captured effective metric solve."""

import dataclasses

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from scipy import sparse
from scipy.sparse.linalg import splu

import mujoco_warp as mjw
from mujoco_warp._src import derivative
from mujoco_warp._src import mass64
from mujoco_warp._src import types


def _model(tendons=True, actuators=True):
  bodies = [
    '<body pos="0 0 0"><freejoint name="first"/><geom/><site name="a" pos=".02 0 0"/></body>',
    '<body pos=".2 .1 0"><freejoint/><geom/><site name="b" pos="-.02 0 0"/></body>',
    '''<body pos="1 0 0"><joint name="root"/><geom/>
         <body pos=".1 0 0"><joint name="left"/><geom/></body>
         <body pos="-.1 0 0"><joint name="right"/><geom/></body>
       </body>''',
  ]
  bodies.extend(f'<body pos="{2 + i * .2} 0 0"><freejoint/><geom/></body>' for i in range(170))
  tendon_xml = '''
    <tendon>
      <spatial name="stem" stiffness="20" damping=".4" armature=".02"><site site="a"/><site site="b"/></spatial>
      <fixed name="branch_tendon" damping=".3" armature=".000001"><joint joint="root" coef=".5"/>
        <joint joint="left" coef="1"/><joint joint="right" coef="-1"/></fixed>
    </tendon>
  ''' if tendons else ''
  actuator_xml = '''
    <actuator>
      <general joint="first" gear="1 1 0 0 0 1" gainprm="5" biastype="affine" biasprm="0 -5 -.4" armature=".03"/>
  ''' + ('<motor tendon="stem" gear="2" armature=".04"/>' if tendons else '') + '''
      <motor joint="root" gear="-2" armature=".005"/>
      <pid joint="root" input="pos vel" kp="2" kv=".4" armature=".01"/>
    </actuator>
  ''' if actuators else ''
  xml = f'''
  <mujoco>
    <option integrator="discrete" solver="Newton" cone="elliptic" jacobian="sparse" timestep=".002" gravity="0 0 0"/>
    <default><geom type="sphere" size=".03" mass=".2" contype="0" conaffinity="0"/></default>
    <worldbody>{''.join(bodies)}</worldbody>
    {tendon_xml}
    {actuator_xml}
  </mujoco>
  '''
  return mujoco.MjModel.from_xml_string(xml)


def _metric(m, d, world=0):
  rownnz, col = (x.numpy() for x in (m.efm_qH_rownnz, m.efm_qH_colind))
  rows = np.repeat(np.arange(m.nv), rownnz)
  lower = sparse.coo_matrix((d.efm_qH64.numpy()[world], (rows, col)), shape=(m.nv, m.nv)).tocsc()
  return lower + lower.T - sparse.diags(lower.diagonal())


class TreeMassTest(absltest.TestCase):
  """Checks for the captured articulated factor and structurally ineligible paths."""

  def test_captured_factor_tracks_metric_and_armature_changes(self):
    """Compare captured updates with the native f64 factor and an independent solve."""
    if not wp.is_cuda_available():
      self.skipTest("CUDA articulated factor")
    with wp.ScopedDevice("cuda:0"):
      model = _model()
      self.assertGreater(model.nu, model.nactuator)
      cpu = mujoco.MjData(model)
      mujoco.mj_forward(model, cpu)
      m = mjw.put_model(model)
      d = mjw.put_data(model, cpu, njmax=16, nconmax=16)
      self.assertIsNotNone(d._tree_mass_workspace)
      self.assertTrue(m.efm_inverse_offsets_host)
      mjw.forward(m, d)
      rhs_np = np.random.default_rng(14).standard_normal((1, model.nv)).astype(np.float32)
      rhs = wp.array(rhs_np, dtype=float)
      result = wp.empty_like(rhs)
      done = wp.zeros(1, dtype=bool)
      active = wp.ones(1, dtype=int)
      with wp.ScopedCapture() as capture:
        ready = mass64.factor_effective(m, d, d.efm_qH64, d.efm_qHLD64, d.efm_qHDiagInv64)
        mass64.solve_inverse(m, d, result, rhs, done, active)
      self.assertTrue(ready)
      reference = wp.empty_like(d.efm_qHLD64)
      reference_diag = wp.empty_like(d.efm_qHDiagInv64)
      reference_inverse = wp.empty_like(d.efm_inverse64)
      baseline = dataclasses.replace(d, efm_qHLD64=reference, efm_qHDiagInv64=reference_diag,
                                     efm_inverse64=reference_inverse)
      for armature in (.02, .08):
        m.tendon_armature.assign(np.array([[armature, 0.00005 * armature]], dtype=np.float32))
        actuator_armature = m.actuator_armature.numpy()
        actuator_armature[0] = [.03 + armature, .04 + armature, .005 + armature, .01 + armature]
        gear = m.actuator_gear.numpy()
        gear[0, 1, 0] = 1 + 3 * armature
        gear[0, 2, 0] = -2 + armature
        m.actuator_gear.assign(gear)
        m.actuator_armature.assign(actuator_armature)
        dof_armature = m.dof_armature.numpy()
        dof_armature[0, model.jnt_dofadr[model.joint("root").id]] = .001 + armature
        m.dof_armature.assign(dof_armature)
        body_ipos = m.body_ipos.numpy()
        body_ipos[0, model.jnt_bodyid[model.joint("first").id]] = [.01 + armature, -.015, .02]
        m.body_ipos.assign(body_ipos)
        mjw.forward(m, d)
        wp.capture_launch(capture.graph)
        mass64.factor_general(m, d, d.efm_qH64, reference, reference_diag, "efm_qH_")
        mass64.factor_inverse(m, baseline)
        wp.synchronize()
        np.testing.assert_array_equal(d._tree_mass_workspace.bad_body.numpy(), 0)
        np.testing.assert_array_equal(d._tree_mass_workspace.bad_rank.numpy(), 0)
        factor, baseline_factor = d.efm_qHLD64.numpy(), reference.numpy()
        diagonal, baseline_diagonal = d.efm_qHDiagInv64.numpy(), reference_diag.numpy()
        inverse, baseline_inverse = d.efm_inverse64.numpy(), reference_inverse.numpy()
        np.testing.assert_allclose(factor, baseline_factor, rtol=2e-9, atol=2e-10)
        np.testing.assert_allclose(diagonal, baseline_diagonal, rtol=2e-9, atol=2e-10)
        np.testing.assert_allclose(inverse, baseline_inverse, rtol=2e-9, atol=2e-10)
        expected = splu(_metric(m, d).tocsc()).solve(rhs_np[0].astype(np.float64))
        error = np.max(np.abs(result.numpy()[0] - expected)) / np.max(np.abs(expected))
        self.assertLess(error, 1e-6)
        print(f"armature={armature:g} factor_max_abs={np.max(np.abs(factor - baseline_factor)):.3e} "
              f"diag_max_abs={np.max(np.abs(diagonal - baseline_diagonal)):.3e} "
              f"inverse_max_abs={np.max(np.abs(inverse - baseline_inverse)):.3e} solve_max_relative_error={error:.3e}")

      active.assign(np.array([0], dtype=np.int32))
      wp.capture_launch(capture.graph)
      np.testing.assert_array_equal(result.numpy(), np.zeros_like(rhs_np))
      result.fill_(7.0)
      done.assign(np.array([True]))
      wp.capture_launch(capture.graph)
      np.testing.assert_array_equal(result.numpy(), np.full_like(rhs_np, 7.0))

  def test_captured_factor_with_optional_sources(self):
    """Absent tendon or actuator arrays do not affect a valid captured factor."""
    if not wp.is_cuda_available():
      self.skipTest("CUDA articulated factor")
    with wp.ScopedDevice("cuda:0"):
      for tendons, actuators in ((True, False), (False, True)):
        with self.subTest(tendons=tendons, actuators=actuators):
          model = _model(tendons=tendons, actuators=actuators)
          cpu = mujoco.MjData(model)
          mujoco.mj_forward(model, cpu)
          m = mjw.put_model(model)
          d = mjw.put_data(model, cpu, njmax=16, nconmax=16)
          self.assertIsNotNone(d._tree_mass_workspace)
          if not actuators:
            for array in (d.efm_as, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind):
              self.assertEqual(array.size, 0)
          else:
            for array in (d.ten_J, d.efm_ts, m.tendon_armature, d._tree_mass_workspace.tendon_armature):
              self.assertEqual(array.size, 0)
          mjw.forward(m, d)
          rhs_np = np.random.default_rng(31).standard_normal((1, model.nv)).astype(np.float32)
          rhs = wp.array(rhs_np, dtype=float)
          result = wp.empty_like(rhs)
          with wp.ScopedCapture() as capture:
            ready = mass64.factor_effective(m, d, d.efm_qH64, d.efm_qHLD64, d.efm_qHDiagInv64)
            mass64.solve_inverse(m, d, result, rhs)
          self.assertTrue(ready)
          reference = wp.empty_like(d.efm_qHLD64)
          reference_diag = wp.empty_like(d.efm_qHDiagInv64)
          reference_inverse = wp.empty_like(d.efm_inverse64)
          baseline = dataclasses.replace(
            d, efm_qHLD64=reference, efm_qHDiagInv64=reference_diag, efm_inverse64=reference_inverse,
          )
          for armature in (.02, .08):
            array = m.tendon_armature if tendons else m.actuator_armature
            values = array.numpy()
            values[0, 0] = armature
            array.assign(values)
            mjw.forward(m, d)
            wp.capture_launch(capture.graph)
            mass64.factor_general(m, d, d.efm_qH64, reference, reference_diag, "efm_qH_")
            mass64.factor_inverse(m, baseline)
            np.testing.assert_array_equal(d._tree_mass_workspace.bad_body.numpy(), 0)
            np.testing.assert_array_equal(d._tree_mass_workspace.bad_rank.numpy(), 0)
            np.testing.assert_allclose(d.efm_qHLD64.numpy(), reference.numpy(), rtol=2e-9, atol=2e-10)
            np.testing.assert_allclose(d.efm_qHDiagInv64.numpy(), reference_diag.numpy(), rtol=2e-9, atol=2e-10)
            np.testing.assert_allclose(d.efm_inverse64.numpy(), reference_inverse.numpy(), rtol=2e-9, atol=2e-10)
            expected = splu(_metric(m, d).tocsc()).solve(rhs_np[0].astype(np.float64))
            np.testing.assert_allclose(result.numpy()[0], expected, rtol=2e-6, atol=2e-6)

  def test_runtime_sleep_wake_and_non_newton_fallback(self):
    """Runtime mode changes use the native exact factor for the current awake rows."""
    if not wp.is_cuda_available():
      self.skipTest("CUDA articulated factor")
    with wp.ScopedDevice("cuda:0"):
      model = _model()
      cpu = mujoco.MjData(model)
      mujoco.mj_forward(model, cpu)
      m = mjw.put_model(model)
      d = mjw.put_data(model, cpu, njmax=16, nconmax=16)
      self.assertIsNotNone(d._tree_mass_workspace)
      mjw.forward(m, d)
      rhs_np = np.random.default_rng(17).standard_normal((1, model.nv)).astype(np.float32)
      rhs = wp.array(rhs_np, dtype=float)
      out = wp.empty_like(rhs)
      awake = np.ones((1, model.ntree), dtype=np.int32)
      sleeping = model.body_treeid[model.site_bodyid[model.site("b").id]]
      isolated = int(model.body_treeid[-1])
      local_columns = m.efm_inverse_same_tree_col.numpy().copy()
      self.assertTrue(np.any(local_columns == 0))
      self.assertTrue(np.any(local_columns != 0))
      rhs64 = wp.array(rhs_np.astype(np.float64), dtype=wp.float64)
      out64 = wp.empty_like(rhs64)
      m.opt.enableflags |= types.EnableBit.SLEEP
      d.nbody_awake.fill_(1)
      derivative.eff_actuation(m, d)
      with wp.ScopedCapture() as capture:
        ready = mass64.factor_effective(m, d, d.efm_qH64, d.efm_qHLD64, d.efm_qHDiagInv64)
        mass64.solve_inverse(m, d, out, rhs)
      self.assertTrue(ready)
      # Reuse one captured graph across wake and sleep transitions.  The two
      # free trees share a spatial tendon, so stale sleeping coefficients can
      # corrupt an awake solve and stale sleeping state can reappear on wake.
      awake_result = None
      for asleep in (False, True, False, True, False):
        awake[0, sleeping] = not asleep
        awake[0, isolated] = not asleep
        d.tree_awake.assign(awake)
        derivative.eff_actuation(m, d)
        wp.capture_launch(capture.graph)
        active = awake[0, model.dof_treeid] != 0
        expected_rhs = rhs_np[0].astype(np.float64).copy()
        expected_rhs[~active] = 0
        expected = splu(_metric(m, d).tocsc()).solve(expected_rhs)
        actual = out.numpy()[0]
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
        np.testing.assert_array_equal(actual[~active], 0)
        if asleep:
          mass64.solve_inverse64(m, d, out64, rhs64)
          actual64 = out64.numpy().copy()
          m.efm_inverse_same_tree_col.zero_()
          mass64.solve_inverse(m, d, out, rhs)
          mass64.solve_inverse64(m, d, out64, rhs64)
          np.testing.assert_array_equal(out.numpy()[0].view(np.uint8), actual.view(np.uint8))
          np.testing.assert_array_equal(out64.numpy().view(np.uint8), actual64.view(np.uint8))
          m.efm_inverse_same_tree_col.assign(local_columns)
        if not asleep:
          if awake_result is None:
            awake_result = actual.copy()
          else:
            np.testing.assert_array_equal(actual, awake_result)

      m.opt.enableflags &= ~types.EnableBit.SLEEP
      m.opt.solver = types.SolverType.CG
      derivative.eff_actuation(m, d)
      self.assertFalse(mass64.factor_effective(m, d, d.efm_qH64, d.efm_qHLD64, d.efm_qHDiagInv64))
      mass64.factor_inverse(m, d)
      mass64.solve_inverse(m, d, out, rhs)
      expected = splu(_metric(m, d).tocsc()).solve(rhs_np[0].astype(np.float64))
      np.testing.assert_allclose(out.numpy()[0], expected, rtol=2e-6, atol=2e-6)

      model.opt.solver = mujoco.mjtSolver.mjSOL_CG
      non_newton = mjw.make_data(model, njmax=16, nconmax=16)
      self.assertIsNone(non_newton._tree_mass_workspace)

      model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
      m.opt.solver = types.SolverType.NEWTON
      multiple = mjw.make_data(model, nworld=2, njmax=16, nconmax=16)
      self.assertIsNone(multiple._tree_mass_workspace)
      qpos = multiple.qpos.numpy()
      qpos[1, 0] += .01
      multiple.qpos.assign(qpos)
      mjw.fwd_position(m, multiple)
      mjw.fwd_velocity(m, multiple)
      mjw.fwd_actuation(m, multiple)
      self.assertFalse(mass64.factor_effective(
        m, multiple, multiple.efm_qH64, multiple.efm_qHLD64, multiple.efm_qHDiagInv64,
      ))
      rhs2_np = np.repeat(rhs_np, 2, axis=0)
      rhs2 = wp.array(rhs2_np, dtype=float)
      out2 = wp.empty_like(rhs2)
      mass64.solve_general(m, multiple, multiple.efm_qHLD64, multiple.efm_qHDiagInv64, out2, rhs2, "efm_qH_")
      actual = out2.numpy()
      for world in range(2):
        expected = splu(_metric(m, multiple, world).tocsc()).solve(rhs2_np[world].astype(np.float64))
        np.testing.assert_allclose(actual[world], expected, rtol=2e-6, atol=2e-6)

  def test_fused_levels_match_individual_levels_exactly(self):
    """Captured level fusion and sleeping rank dispatch preserve the exact factor."""
    if not wp.is_cuda_available():
      self.skipTest("CUDA articulated factor")
    with wp.ScopedDevice("cuda:0"):
      model = _model()
      cpu = mujoco.MjData(model)
      mujoco.mj_forward(model, cpu)
      m = mjw.put_model(model)
      d = mjw.put_data(model, cpu, njmax=16, nconmax=16)
      mjw.forward(m, d)
      m.opt.enableflags |= types.EnableBit.SLEEP
      d.nbody_awake.fill_(1)
      awake = np.ones((1, model.ntree), dtype=np.int32)
      tree = model.body_treeid[model.site_bodyid[model.site("b").id]]
      rank_trees = model.dof_treeid[d._tree_mass_workspace.active.numpy()]
      self.assertLess(len(np.unique(rank_trees)), model.ntree)
      with wp.ScopedCapture() as capture:
        mass64.factor_effective(m, d, d.efm_qH64, d.efm_qHLD64, d.efm_qHDiagInv64)
      for sleeping in ((), (tree,), rank_trees, ()):
        awake.fill(1)
        awake[0, list(sleeping)] = 0
        d.tree_awake.assign(awake)
        wp.capture_launch(capture.graph)
        actual = [x.numpy() for x in (d.efm_qHLD64, d.efm_qHDiagInv64, d.efm_inverse64)]
        m.opt.graph_conditional = False
        mass64.factor_effective(m, d, d.efm_qH64, d.efm_qHLD64, d.efm_qHDiagInv64)
        m.opt.graph_conditional = True
        expected = [x.numpy() for x in (d.efm_qHLD64, d.efm_qHDiagInv64, d.efm_inverse64)]
        for a, b in zip(actual, expected):
          np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8))

  def test_pivot_failure_sets_overflow_under_capture(self):
    """Captured pivot failures set bad flags, overflow bit, and finite fallback outputs."""
    if not wp.is_cuda_available():
      self.skipTest("CUDA articulated factor")
    with wp.ScopedDevice("cuda:0"):
      model = _model()
      cpu = mujoco.MjData(model)
      mujoco.mj_forward(model, cpu)
      m = mjw.put_model(model)
      d = mjw.put_data(model, cpu, njmax=16, nconmax=16)
      self.assertIsNotNone(d._tree_mass_workspace)
      m.opt.warn_overflow &= ~types.OverflowType.NEWTON_REFINEMENT
      mjw.forward(m, d)
      with wp.ScopedCapture() as capture:
        ready = mass64.factor_effective(m, d, d.efm_qH64, d.efm_qHLD64, d.efm_qHDiagInv64)
      self.assertTrue(ready)

      d.overflow.zero_()
      wp.capture_launch(capture.graph)
      wp.synchronize()
      self.assertEqual(int(d.overflow.numpy()[0]) & int(types.OverflowType.NEWTON_REFINEMENT), 0)

      efm_diag = d.efm_diag.numpy()
      efm_diag[0, model.jnt_dofadr[model.joint("root").id]] = -1e6
      d.efm_diag.assign(efm_diag)
      d.overflow.zero_()
      wp.capture_launch(capture.graph)
      wp.synchronize()
      self.assertTrue(np.any(d._tree_mass_workspace.bad_body.numpy() != 0))
      self.assertTrue(bool(int(d.overflow.numpy()[0]) & int(types.OverflowType.NEWTON_REFINEMENT)))
      self.assertTrue(np.all(np.isfinite(d.efm_qHDiagInv64.numpy())))
      self.assertTrue(np.all(np.isfinite(d.efm_qHLD64.numpy())))

      mjw.forward(m, d)
      efm_ts = d.efm_ts.numpy()
      efm_ts[0, 0] = -1e6
      d.efm_ts.assign(efm_ts)
      d.overflow.zero_()
      wp.capture_launch(capture.graph)
      wp.synchronize()
      self.assertTrue(np.any(d._tree_mass_workspace.bad_rank.numpy() != 0))
      self.assertTrue(bool(int(d.overflow.numpy()[0]) & int(types.OverflowType.NEWTON_REFINEMENT)))
      self.assertTrue(np.all(np.isfinite(d.efm_qHDiagInv64.numpy())))
      self.assertTrue(np.all(np.isfinite(d.efm_qHLD64.numpy())))

  def test_rank_zero_dormant_tree_matches_sparse_factor(self):
    """Rank-zero dormant tree matches the native f64 sparse factor and inverse under capture."""
    if not wp.is_cuda_available():
      self.skipTest("CUDA articulated factor")
    with wp.ScopedDevice("cuda:0"):
      model = _model(tendons=False, actuators=False)
      cpu = mujoco.MjData(model)
      mujoco.mj_forward(model, cpu)
      m = mjw.put_model(model)
      d = mjw.put_data(model, cpu, njmax=16, nconmax=16)
      self.assertIsNotNone(d._tree_mass_workspace)
      self.assertEqual(d._tree_mass_workspace.rank, 0)
      self.assertEqual(d._tree_mass_workspace.active_count, 0)
      mjw.forward(m, d)
      rhs_np = np.random.default_rng(42).standard_normal((1, model.nv)).astype(np.float32)
      rhs = wp.array(rhs_np, dtype=float)
      result = wp.empty_like(rhs)
      with wp.ScopedCapture() as capture:
        ready = mass64.factor_effective(m, d, d.efm_qH64, d.efm_qHLD64, d.efm_qHDiagInv64)
        mass64.solve_inverse(m, d, result, rhs)
      self.assertTrue(ready)
      reference = wp.empty_like(d.efm_qHLD64)
      reference_diag = wp.empty_like(d.efm_qHDiagInv64)
      reference_inverse = wp.empty_like(d.efm_inverse64)
      baseline = dataclasses.replace(
        d, efm_qHLD64=reference, efm_qHDiagInv64=reference_diag, efm_inverse64=reference_inverse,
      )
      d.overflow.zero_()
      wp.capture_launch(capture.graph)
      mass64.factor_general(m, d, d.efm_qH64, reference, reference_diag, "efm_qH_")
      mass64.factor_inverse(m, baseline)
      wp.synchronize()
      np.testing.assert_allclose(d.efm_qHLD64.numpy(), reference.numpy(), rtol=2e-9, atol=2e-10)
      np.testing.assert_allclose(d.efm_qHDiagInv64.numpy(), reference_diag.numpy(), rtol=2e-9, atol=2e-10)
      np.testing.assert_allclose(d.efm_inverse64.numpy(), reference_inverse.numpy(), rtol=2e-9, atol=2e-10)
      expected = splu(_metric(m, d).tocsc()).solve(rhs_np[0].astype(np.float64))
      np.testing.assert_allclose(result.numpy()[0], expected, rtol=2e-6, atol=2e-6)
      self.assertEqual(int(d.overflow.numpy()[0]), 0)
      self.assertTrue(np.all(d._tree_mass_workspace.bad_body.numpy() == 0))

  def test_deferred_factor_matches_with_and_without_contacts(self):
    """Deferred factor build skips zero-constraint steps and matches when contacts activate."""
    if not wp.is_cuda_available():
      self.skipTest("CUDA articulated factor")
    with wp.ScopedDevice("cuda:0"):
      model = _model(tendons=True, actuators=True)
      cpu = mujoco.MjData(model)
      mujoco.mj_forward(model, cpu)
      m = mjw.put_model(model)
      d_def = mjw.put_data(model, cpu, njmax=16, nconmax=16)
      d_ref = mjw.put_data(model, cpu, njmax=16, nconmax=16)
      m_ref = mjw.put_model(model)
      m_ref.opt.graph_conditional = False
      d_def.efm_qHLD64.fill_(7.0)
      mjw.forward(m, d_def)
      mjw.forward(m_ref, d_ref)
      np.testing.assert_array_equal(d_def.qacc.numpy(), d_ref.qacc.numpy())
      np.testing.assert_array_equal(d_def.efm_qHLD64.numpy(), 7.0)

      bodies = ['<geom type="plane" size="5 5 .1"/>']
      bodies.append('<body pos="0 0 .02"><freejoint/><geom type="sphere" size=".03" mass=".2"/></body>')
      bodies.extend(
        f'<body pos="{2 + i * .2} 0 1"><freejoint/><geom type="sphere" size=".03" mass=".2" contype="0" conaffinity="0"/></body>'
        for i in range(60)
      )
      xml = f"""
      <mujoco>
        <option integrator="discrete" solver="Newton" cone="elliptic" jacobian="sparse" timestep=".002"/>
        <worldbody>{''.join(bodies)}</worldbody>
        <tendon><spatial name="s" stiffness="10" damping=".2" armature=".01"><site site="a"/><site site="b"/></spatial></tendon>
      </mujoco>
      """.replace(
        '<body pos="0 0 .02">',
        '<body pos="0 0 .02"><site name="a" pos="0 0 0"/>',
      ).replace(
        '<body pos="2.0 0 1">',
        '<body pos="2.0 0 1"><site name="b" pos="0 0 0"/>',
      )
      c_model = mujoco.MjModel.from_xml_string(xml)
      c_cpu = mujoco.MjData(c_model)
      mujoco.mj_forward(c_model, c_cpu)
      cm_def = mjw.put_model(c_model)
      cd_def = mjw.put_data(c_model, c_cpu, njmax=32, nconmax=16)
      cm_ref = mjw.put_model(c_model)
      cm_ref.opt.graph_conditional = False
      cd_ref = mjw.put_data(c_model, c_cpu, njmax=32, nconmax=16)
      mjw.step(cm_def, cd_def)
      mjw.step(cm_ref, cd_ref)
      self.assertGreater(int(cd_def.nefc.numpy()[0]), 0)
      np.testing.assert_array_equal(cd_def.efm_inverse64.numpy(), cd_ref.efm_inverse64.numpy())
      np.testing.assert_array_equal(cd_def.efm_qHDiagInv64.numpy(), cd_ref.efm_qHDiagInv64.numpy())
      built = wp.empty_like(cd_def.efm_qHLD64)
      from mujoco_warp._src import tree_mass

      tree_mass.factor_from_inverse(cm_def, cd_def, built, cd_def.efm_qHDiagInv64)
      np.testing.assert_array_equal(built.numpy(), cd_ref.efm_qHLD64.numpy())
      np.testing.assert_array_equal(cd_def.qacc.numpy(), cd_ref.qacc.numpy())
      np.testing.assert_array_equal(cd_def.qvel.numpy(), cd_ref.qvel.numpy())

      # Verify CUDA graph replay updates both branches dynamically when nefc flips 0 <-> >0.
      qpos0 = cd_def.qpos.numpy().copy()
      with wp.ScopedCapture() as capture:
        mjw.step(cm_def, cd_def)
      qpos_air = qpos0.copy()
      qpos_air[0, 2] = 0.5
      for d_pair in (cd_def, cd_ref):
        d_pair.qpos.assign(qpos_air)
        d_pair.qvel.zero_()
      wp.capture_launch(capture.graph)
      mjw.step(cm_ref, cd_ref)
      self.assertEqual(int(cd_def.nefc.numpy()[0]), 0)
      for d_pair in (cd_def, cd_ref):
        d_pair.qpos.assign(qpos0)
        d_pair.qvel.zero_()
      wp.capture_launch(capture.graph)
      mjw.step(cm_ref, cd_ref)
      self.assertGreater(int(cd_def.nefc.numpy()[0]), 0)
      np.testing.assert_array_equal(cd_def.efm_inverse64.numpy(), cd_ref.efm_inverse64.numpy())
      np.testing.assert_array_equal(cd_def.efm_qHDiagInv64.numpy(), cd_ref.efm_qHDiagInv64.numpy())
      built = wp.empty_like(cd_def.efm_qHLD64)
      from mujoco_warp._src import tree_mass

      tree_mass.factor_from_inverse(cm_def, cd_def, built, cd_def.efm_qHDiagInv64)
      np.testing.assert_array_equal(built.numpy(), cd_ref.efm_qHLD64.numpy())
      np.testing.assert_array_equal(cd_def.qacc.numpy(), cd_ref.qacc.numpy())


if __name__ == "__main__":
  absltest.main()

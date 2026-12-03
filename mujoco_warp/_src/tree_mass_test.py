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

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from scipy import sparse
from scipy.sparse.linalg import splu

import mujoco_warp as mjw
from mujoco_warp._src import mass64
from mujoco_warp._src import smooth


def _model():
  bodies = [
    '<body pos="0 0 0"><freejoint name="first"/><geom/><site name="a" pos=".02 0 0"/></body>',
    '<body pos=".2 .1 0"><freejoint/><geom/><site name="b" pos="-.02 0 0"/></body>',
    '''<body pos="1 0 0"><joint name="root"/><geom/>
         <body pos=".1 0 0"><joint name="left"/><geom/></body>
         <body pos="-.1 0 0"><joint name="right"/><geom/></body>
       </body>''',
  ]
  bodies.extend(f'<body pos="{2 + i * .2} 0 0"><freejoint/><geom/></body>' for i in range(170))
  xml = f'''
  <mujoco>
    <option integrator="discrete" solver="Newton" cone="elliptic" jacobian="sparse" timestep=".002" gravity="0 0 0"/>
    <default><geom type="sphere" size=".03" mass=".2" contype="0" conaffinity="0"/></default>
    <worldbody>{''.join(bodies)}</worldbody>
    <tendon>
      <spatial stiffness="20" damping=".4" armature=".02"><site site="a"/><site site="b"/></spatial>
      <fixed damping=".3" armature=".000001"><joint joint="root" coef=".5"/>
        <joint joint="left" coef="1"/><joint joint="right" coef="-1"/></fixed>
    </tendon>
    <actuator><general joint="first" gear="1 1 0 0 0 1" gainprm="5" biastype="affine" biasprm="0 -5 -.4"/></actuator>
  </mujoco>
  '''
  return mujoco.MjModel.from_xml_string(xml)


class TreeMassTest(absltest.TestCase):
  def test_captured_factor_tracks_metric_and_armature_changes(self):
    if not wp.is_cuda_available():
      self.skipTest("CUDA articulated factor")
    with wp.ScopedDevice("cuda:0"):
      model = _model()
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
      layout = smooth._sparse_layout(m, True)
      with wp.ScopedCapture() as capture:
        ready = mass64.factor_effective(m, d, d.efm_qH64, d.efm_qHLD64, d.qHDiagInv64, layout)
        mass64.solve_inverse(m, d, result, rhs, None, None)
      self.assertTrue(ready)
      reference = wp.empty_like(d.efm_qHLD64)
      reference_diag = wp.empty_like(d.qHDiagInv64)
      for armature in (.02, .08):
        m.tendon_armature.assign(np.array([[armature, 0.00005 * armature]], dtype=np.float32))
        mjw.forward(m, d)
        wp.capture_launch(capture.graph)
        mass64.factor_sparse(m, d, d.efm_qH64, reference, reference_diag, layout)
        wp.synchronize()
        np.testing.assert_allclose(d.efm_qHLD64.numpy(), reference.numpy(), rtol=2e-9, atol=2e-10)
        np.testing.assert_allclose(d.qHDiagInv64.numpy(), reference_diag.numpy(), rtol=2e-9, atol=2e-10)
        rowadr, rownnz, col = (x.numpy() for x in (m.efm_qH_rowadr, m.efm_qH_rownnz, m.efm_qH_colind))
        rows = np.repeat(np.arange(model.nv), rownnz)
        lower = sparse.coo_matrix((d.efm_qH64.numpy()[0], (rows, col)), shape=(model.nv, model.nv)).tocsc()
        metric = lower + lower.T - sparse.diags(lower.diagonal())
        expected = splu(metric.tocsc()).solve(rhs_np[0].astype(np.float64))
        error = np.max(np.abs(result.numpy()[0] - expected)) / np.max(np.abs(expected))
        self.assertLess(error, 1e-6)


if __name__ == "__main__":
  absltest.main()

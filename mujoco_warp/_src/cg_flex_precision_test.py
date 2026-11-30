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

"""Direct precision coverage for the flex effective-metric operators."""

from absl.testing import absltest, parameterized
import numpy as np
import warp as wp

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import derivative, passive
from mujoco_warp._src.flex_test import _ROD_ARTICULATED_XML, _ROD_XML


_CLOTH_XML = """
<mujoco>
  <option solver="CG" integrator="discrete"/>
  <worldbody>
    <flexcomp name="cloth" type="grid" count="4 4 1" spacing="0.05 0.05 0.05"
              radius=".005" dim="2" mass="0.5" pos="0 0 1" dof="full">
      <contact selfcollide="none" contype="0" conaffinity="0"/>
      <elasticity young="1e3" poisson="0.2" damping="0.1" elastic2d="both" thickness="0.01"/>
    </flexcomp>
  </worldbody>
</mujoco>
"""


class CgFlexPrecisionTest(parameterized.TestCase):
  @parameterized.product(
    case=[
      ("bend", _ROD_XML),
      ("rod", _ROD_XML),
      ("rod", _ROD_ARTICULATED_XML),
      ("stretch", _CLOTH_XML),
      ("metric", _CLOTH_XML),
      ("metric", _ROD_ARTICULATED_XML),
    ],
    nworld=[1, 2],
  )
  def test_flex_operator_float64(self, case, nworld):
    name, xml = case
    _, _, m, d = test_data.fixture(xml=xml, qpos_noise=0.01, nworld=nworld)
    mjw.forward(m, d)
    rng = np.random.default_rng(42)
    vector = rng.uniform(-1.0, 1.0, (nworld, m.nv)).astype(np.float32)

    def apply(values, dtype):
      vec = wp.array(values, dtype=dtype, device=d.qpos.device)
      result = wp.zeros((nworld, m.nv), dtype=dtype, device=d.qpos.device)
      if name == "stretch":
        scratch = passive.flex_stretch_scratch(m, d, dtype=dtype)
        self.assertEqual(scratch[0].dtype, wp.vec3d if dtype == wp.float64 else wp.vec3)
        self.assertEqual(scratch[1].dtype, scratch[0].dtype)
        passive.flex_stretch_mul(m, d, result, vec, use_timestep=False, scratch=scratch)
      elif name == "metric":
        contact, scratch = derivative.eff_mul_m_scratch(m, d, dtype=dtype)
        self.assertIsNotNone(scratch)
        self.assertEqual(scratch[0].dtype, wp.vec3d if dtype == wp.float64 else wp.vec3)
        self.assertEqual(scratch[1].dtype, scratch[0].dtype)
        derivative.eff_mul_m(m, d, result, vec, efm_con=contact, flex_scratch=scratch)
      elif name == "bend":
        passive.flex_bend_mul(m, d, result, vec, use_timestep=False)
      else:
        passive.flex_rod_mul(m, d, result, vec, use_timestep=False)
      self.assertEqual(result.dtype, dtype)
      return result.numpy()

    reference = apply(vector, wp.float32)
    result = apply(vector.astype(np.float64), wp.float64)
    scale = np.max(np.abs(result))
    self.assertGreater(scale, 0.0)
    np.testing.assert_allclose(result, reference, rtol=2e-4, atol=2e-5 * scale)

    # A sub-float32 perturbation must survive every gather, multiply and scatter.
    epsilon = 2.0**-28
    perturbed = apply(vector.astype(np.float64) * (1.0 + epsilon), wp.float64)
    np.testing.assert_allclose((perturbed - result) / epsilon, result, rtol=2e-5, atol=2e-6 * scale)


if __name__ == "__main__":
  absltest.main()

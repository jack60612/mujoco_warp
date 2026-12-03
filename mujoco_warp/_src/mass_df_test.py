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

"""Range and graph-captured solve coverage for the two-float mass factor."""

import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import mass64, mass_df, smooth
from mujoco_warp._src.discrete_coupled_test import _CHAIN
from mujoco_warp._src.types import OverflowType


@wp.kernel
def _arithmetic(out: wp.array[wp.vec2]):
  out[0] = mass_df._mul(wp.vec2(2.0, 0.0), wp.vec2(3.0, 0.0))
  out[1] = mass_df._mul(wp.vec2(7.888609052210118e-31, 0.0), wp.vec2(7.888609052210118e-31, 0.0))
  out[2] = mass_df._div(wp.vec2(7.888609052210118e-31, 0.0), wp.vec2(1.2676506002282294e30, 0.0))
  out[3] = mass_df._mul(wp.vec2(1.2676506002282294e30, 0.0), wp.vec2(1.2676506002282294e30, 0.0))
  out[4] = mass_df._div(wp.vec2(0.0, 0.0), wp.vec2(2.0, 0.0))


class DoubleFloatMassFactorTest(parameterized.TestCase):
  @parameterized.parameters("cpu", "cuda:0")
  def test_arithmetic_and_input_range(self, device):
    if device.startswith("cuda") and not wp.is_cuda_available():
      self.skipTest("CUDA unavailable")
    with wp.ScopedDevice(device):
      result = wp.empty(5, dtype=wp.vec2)
      wp.launch(_arithmetic, 1, outputs=[result])
      values = result.numpy()
      np.testing.assert_array_equal(values[[0, 4]], [[6.0, 0.0], [0.0, 0.0]])
      self.assertTrue(np.isnan(values[1:4, 0]).all())
      inputs = wp.array([[1.0, 0.0, 1e-100, 1e50, 2.0**-160 + 2.0**-210]], dtype=wp.float64)
      pair = wp.empty((1, 5), dtype=wp.vec2)
      wp.launch(mass_df._split, pair.shape, inputs=[inputs], outputs=[pair])
      values = pair.numpy()[0, :, 0]
      np.testing.assert_array_equal(values[:2], [2.0**64, 0.0])
      self.assertTrue(np.isnan(values[2:]).all())

  def test_cuda_captured_factor_and_solve(self):
    if not wp.is_cuda_available():
      self.skipTest("CUDA unavailable")
    with wp.ScopedDevice("cuda:0"):
      _, _, m, d = test_data.fixture(xml=_CHAIN, keyframe=0)
      mjw.forward(m, d)
      self.assertTrue(m.efm_qH_coupled)
      layout = smooth._sparse_layout(m, True)
      # A diagonally dominant metric in the real coupled sparsity layout keeps
      # this graph test inside the documented two-float numeric range.
      matrix = np.full(d.efm_qH64.shape, 2.0**-9, dtype=np.float64)
      matrix[0, m.efm_qH_rowadr.numpy() + m.efm_qH_rownnz.numpy() - 1] = 1.0
      d.efm_qH64.assign(matrix)
      reference = wp.empty_like(d.efm_qHLD64)
      reference_diag = wp.empty_like(d.qHDiagInv64)
      mass64.factor_sparse(m, d, d.efm_qH64, reference, reference_diag, layout)
      rhs = wp.array(np.arange(1, m.nv + 1, dtype=np.float64)[None, :], dtype=wp.float64)
      expected = wp.empty_like(rhs)
      mass64._launch_sparse(m, d, reference, reference_diag, rhs, expected, layout, None, None)
      with wp.ScopedCapture() as capture:
        mass_df.factor_sparse(m, d, d.efm_qH64, d.efm_qHLD64, d.qHDiagInv64, layout)
        mass64._launch_sparse(m, d, d.efm_qHLD64, d.qHDiagInv64, rhs, d.solve_m64_x, layout, None, None)
      wp.capture_launch(capture.graph)
      np.testing.assert_allclose(d.efm_qHLD64.numpy(), reference.numpy(), rtol=1e-7, atol=1e-15)
      np.testing.assert_allclose(d.solve_m64_x.numpy()[:, :m.nv], expected.numpy(), rtol=1e-7, atol=1e-12)
      self.assertEqual(int(d.overflow.numpy()[0]) & int(OverflowType.MASS_FACTOR_RANGE), 0)

      # Scaling the whole metric must scale D and the solve, but not L.
      matrix *= 2.0**-100
      d.efm_qH64.assign(matrix)
      mass64.factor_sparse(m, d, d.efm_qH64, reference, reference_diag, layout)
      mass64._launch_sparse(m, d, reference, reference_diag, rhs, expected, layout, None, None)
      wp.capture_launch(capture.graph)
      np.testing.assert_allclose(d.efm_qHLD64.numpy(), reference.numpy(), rtol=1e-7, atol=0)
      np.testing.assert_allclose(d.solve_m64_x.numpy()[:, :m.nv], expected.numpy(), rtol=1e-7, atol=0)
      self.assertEqual(int(d.overflow.numpy()[0]) & int(OverflowType.MASS_FACTOR_RANGE), 0)

      # A failed conversion must remain visible after captured replay.
      matrix = d.efm_qH64.numpy()
      matrix[0, 0] = 1e-100
      d.efm_qH64.assign(matrix)
      wp.capture_launch(capture.graph)
      self.assertTrue(int(d.overflow.numpy()[0]) & int(OverflowType.MASS_FACTOR_RANGE))
      self.assertFalse(np.isfinite(d.efm_qHLD64.numpy()).all())

      # A finite but non-positive pivot is also a reported factor failure.
      d.overflow.zero_()
      matrix.fill(0.0)
      diagonals = m.efm_qH_rowadr.numpy() + m.efm_qH_rownnz.numpy() - 1
      matrix[0, diagonals] = 1.0
      matrix[0, diagonals[0]] = -1.0
      d.efm_qH64.assign(matrix)
      wp.capture_launch(capture.graph)
      self.assertTrue(int(d.overflow.numpy()[0]) & int(OverflowType.MASS_FACTOR_RANGE))


if __name__ == "__main__":
  absltest.main()

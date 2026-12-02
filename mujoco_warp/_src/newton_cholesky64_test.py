# Copyright 2025 The Newton Developers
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
import numpy as np
import pytest
import warp as wp

from mujoco_warp._src import newton_cholesky64


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('dof', [False, True])
def test_factor_solve_variable_size(device, dof):
  if device.startswith('cuda') and not wp.is_cuda_available():
    pytest.skip('CUDA unavailable')
  with wp.ScopedDevice(device):
    capacity = 70
    sizes = [0, 1, 31, 32, 33, 69, 70, 71]
    rng = np.random.default_rng(37)
    matrix = []
    vectors = []
    for _ in sizes:
      a = rng.normal(size=(capacity, capacity))
      matrix.append(a.T @ a + np.eye(capacity))
      vectors.append(rng.normal(size=capacity))
    matrix = np.array(matrix)
    vectors = np.array(vectors)
    h = wp.array(matrix, dtype=wp.float64)
    rhs = wp.array(vectors, dtype=wp.float64)
    nefc = wp.array(sizes, dtype=int)
    done = wp.array([False, False, False, False, False, True, False, False], dtype=bool)
    pos, active = wp.empty(1, dtype=int), wp.empty(1, dtype=int)
    if device.startswith('cuda'):
      source_h = wp.clone(h)
      source_rhs = wp.clone(rhs)
      with wp.ScopedCapture() as capture:
        wp.copy(h, source_h)
        wp.copy(rhs, source_rhs)
        newton_cholesky64.factor_solve(nefc, done, h, rhs, pos, active, dof=dof)
      wp.capture_launch(capture.graph)
    else:
      newton_cholesky64.factor_solve(nefc, done, h, rhs, pos, active, dof=dof)
    actual = rhs.numpy()
    for w, count in enumerate(sizes):
      n = capacity if dof and count > capacity else count if not dof and count <= capacity else 0
      if w == 5:
        n = 0
      if n:
        expected = np.linalg.solve(matrix[w, :n, :n], vectors[w, :n])
        np.testing.assert_allclose(actual[w, :n], expected, rtol=1e-11, atol=1e-11)
      else:
        np.testing.assert_array_equal(actual[w], vectors[w])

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

from mujoco_warp._src import newton_refinement
from mujoco_warp._src.types import OverflowType


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_refinement_and_failure_latch(device):
  if device.startswith('cuda') and not wp.is_cuda_available():
    pytest.skip('CUDA unavailable')
  with wp.ScopedDevice(device):
    n = 67
    rng = np.random.default_rng(59)
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    h = (q * np.geomspace(1, 1500, n)) @ q.T
    b = rng.normal(size=n)
    matrices = np.stack([h, np.eye(n), np.eye(n)])
    # Positive definite in f64, singular when rounded to f32: refinement must flag it.
    matrices[1, :2, :2] = [[1, 1], [1, 1 + 1e-9]]
    rhs = np.stack([b, np.r_[1., 0., np.zeros(n-2)], b])
    H = wp.array(matrices, dtype=wp.float64)
    x = wp.array(rhs, dtype=wp.float64)
    nefc = wp.array([n, n, n+1], dtype=int)
    done = wp.array([False, False, False], dtype=bool)
    H32 = wp.empty((3, n, n), dtype=wp.float32)
    work = wp.empty((3, n), dtype=wp.float32)
    b64 = wp.empty((3, n), dtype=wp.float64)
    pos, active = wp.empty(1, dtype=int), wp.empty(1, dtype=int)
    overflow = wp.zeros(3, dtype=int)
    if device.startswith('cuda'):
      with wp.ScopedCapture() as graph:
        newton_refinement.solve(nefc, done, H, x, H32, work, b64, pos, active, overflow)
      wp.capture_launch(graph.graph)
    else:
      newton_refinement.solve(nefc, done, H, x, H32, work, b64, pos, active, overflow)
    result = x.numpy()
    assert np.linalg.norm(h @ result[0] - b) / np.linalg.norm(b) <= 1e-12
    flags = overflow.numpy()
    assert flags[0] == 0
    assert flags[1] & int(OverflowType.NEWTON_REFINEMENT)
    np.testing.assert_array_equal(result[2], rhs[2])

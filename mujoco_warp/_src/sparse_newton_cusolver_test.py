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

from mujoco_warp._src import solver as newton_solver
from mujoco_warp._src import sparse_newton_cusolver
from mujoco_warp._src.types import OverflowType

@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires cuSOLVER")
def test_dense_direction_capture_with_padding():
  with wp.ScopedDevice("cuda:0"):
    nv, n = 257, 272
    rng = np.random.default_rng(19)
    a = rng.standard_normal((nv, nv)).astype(np.float32)
    matrix = a.T @ a + 10.0 * np.eye(nv, dtype=np.float32)
    stored = np.full((1, n, n), np.nan, dtype=np.float32)
    stored[0, :nv, :nv] = np.triu(matrix)
    grad_cpu = rng.standard_normal((1, n)).astype(np.float32)
    h = wp.array(stored, dtype=float)
    grad = wp.array(grad_cpu, dtype=float)
    done = wp.array([False], dtype=bool)
    changed = wp.array([1], dtype=int)
    h64 = wp.empty((1, n, n), dtype=wp.float64)
    x = wp.empty((1, n), dtype=wp.float64)
    size = wp.empty(1, dtype=int)
    dense_done = wp.empty(1, dtype=bool)
    search = wp.empty((1, nv), dtype=float)
    search_dot = wp.empty(1, dtype=float)
    decrement = wp.empty(1, dtype=float)
    overflow = wp.zeros(1, dtype=int)
    cusolver = sparse_newton_cusolver.Solver(1, n, need_dof=False)

    def solve():
      wp.launch(newton_solver._dense_cusolver_prepare, dim=(1, n, n),
                inputs=[nv, False, done, changed, h, grad],
                outputs=[h64, x, size, dense_done])
      cusolver.row_solve(size, dense_done, h64, x, overflow)
      wp.launch_tiled(newton_solver._dense_cusolver_finish, dim=1,
                      inputs=[nv, dense_done, grad, x], outputs=[search, search_dot, decrement],
                      block_dim=256)

    with wp.ScopedCapture() as capture:
      solve()
    wp.capture_launch(capture.graph)
    expected = np.linalg.solve(matrix.astype(np.float64), grad_cpu[0, :nv].astype(np.float64))
    np.testing.assert_allclose(search.numpy()[0], -expected, rtol=2e-6, atol=1e-7)
    np.testing.assert_allclose(search_dot.numpy()[0], expected @ expected, rtol=2e-6)
    np.testing.assert_allclose(decrement.numpy()[0], grad_cpu[0, :nv] @ expected, rtol=2e-6)
    assert overflow.numpy()[0] == 0

@wp.kernel
def _serial_residual(nefc: wp.array[int], h: wp.array3d[wp.float64], b: wp.array2d[wp.float64],
                     x: wp.array2d[wp.float64], out: wp.array2d[wp.float64]):
  row = wp.tid()
  value = b[0, row]
  for col in range(nefc[0]):
    value -= h[0, row, col] * x[0, col]
  out[0, row] = value


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_transposed_schur_and_serial_residual():
  with wp.ScopedDevice("cuda:0"):
    n = 65
    rng = np.random.default_rng(12)
    gram_host = rng.standard_normal((n, n))
    indices_host = np.full((1, n, 6), -1, dtype=np.int32)
    indices_host[0, :, 0] = np.arange(n)
    weights_host = np.zeros((1, n, 6), dtype=np.float32)
    weights_host[0, :, 0] = 1.0
    nefc = wp.array([n], dtype=int)
    done = wp.array([False], dtype=bool)
    gram = wp.array(gram_host[None], dtype=wp.float64)
    schur = wp.empty((1, n, n), dtype=wp.float64)
    coeff = wp.empty((1, n), dtype=wp.float64)
    jz = wp.array(np.ones((1, n), dtype=np.float32), dtype=float)
    wp.launch(newton_solver._sparse_newton_schur, dim=(1, n, n),
              inputs=[nefc, done, wp.array(indices_host, dtype=int), wp.array(weights_host, dtype=float), gram, jz],
              outputs=[schur, coeff])
    logical = gram_host.copy()
    logical[np.diag_indices(n)] += 1.0
    np.testing.assert_array_equal(schur.numpy()[0], logical.T)
    original = wp.array(logical[None], dtype=wp.float64)
    b = wp.array(rng.standard_normal((1, n)), dtype=wp.float64)
    x = wp.array(rng.standard_normal((1, n)), dtype=wp.float64)
    expected = wp.empty((1, n), dtype=wp.float64)
    actual = wp.empty((1, n), dtype=wp.float64)
    rhs = wp.empty((1, n), dtype=wp.float32)
    wp.launch(_serial_residual, dim=n, inputs=[nefc, original, b, x], outputs=[expected])
    wp.launch(sparse_newton_cusolver._residual, dim=n, inputs=[0, nefc, schur, b, x], outputs=[rhs, actual])
    np.testing.assert_array_equal(actual.numpy(), expected.numpy())


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires cuSOLVER")
def test_gpu_factor_uses_original_upper_triangle():
  with wp.ScopedDevice("cuda:0"):
    logical = np.array([[4., .2], [.2001, 3.]])
    h = wp.array(logical.T[None].copy(), dtype=wp.float64)
    x = wp.array([[1., 2.]], dtype=wp.float64)
    nefc = wp.array([2], dtype=int)
    done = wp.array([False], dtype=bool)
    overflow = wp.zeros(1, dtype=int)
    solver = sparse_newton_cusolver.Solver(1, 2)
    solver.row_solve(nefc, done, h, x, overflow)
    np.testing.assert_allclose(x.numpy()[0], np.linalg.solve(logical, [1., 2.]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(solver.matrix.numpy().reshape(2, 2)[0, 1], .1, rtol=1e-6)
    assert overflow.numpy()[0] == 0


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires cuSOLVER")
def test_row_solve_graph_switch_and_failure():
  with wp.ScopedDevice("cuda:0"):
    capacity = 1030
    h_cpu = np.eye(capacity, dtype=np.float64)[None]
    h_cpu[0, :3, :3] = [[3.0, 0.2, 0.1], [0.2, 2.0, 0.3], [0.1, 0.3, 1.0]]
    b_cpu = np.ones((1, capacity), dtype=np.float64)
    h = wp.array(h_cpu, dtype=wp.float64)
    x = wp.array(b_cpu, dtype=wp.float64)
    nefc = wp.array([3], dtype=int)
    done = wp.array([False], dtype=bool)
    overflow = wp.zeros(1, dtype=int)
    solver = sparse_newton_cusolver.Solver(1, capacity)
    with wp.ScopedCapture() as capture:
      solver.row_solve(nefc, done, h, x, overflow)
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(x.numpy()[0, :3], np.linalg.solve(h_cpu[0, :3, :3], b_cpu[0, :3]), rtol=1e-12, atol=1e-12)
    assert overflow.numpy()[0] == 0
    nefc.assign(np.array([capacity], dtype=np.int32))
    x.assign(b_cpu)
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(x.numpy()[0], np.linalg.solve(h_cpu[0], b_cpu[0]), rtol=1e-12, atol=1e-12)
    assert overflow.numpy()[0] == 0
    nefc.assign(np.array([3], dtype=np.int32))
    x.assign(b_cpu)
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(x.numpy()[0, :3], np.linalg.solve(h_cpu[0, :3, :3], b_cpu[0, :3]), rtol=1e-12, atol=1e-12)
    assert overflow.numpy()[0] == 0
    nefc.assign(np.array([capacity], dtype=np.int32))
    h_cpu[0, 0, 0] = -1.0
    h.assign(h_cpu)
    x.assign(b_cpu)
    wp.capture_launch(capture.graph)
    assert overflow.numpy()[0] & OverflowType.NEWTON_REFINEMENT


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires cuSOLVER")
def test_first_solve_inside_capture():
  with wp.ScopedDevice("cuda:0"):
    h = wp.array(np.eye(3, dtype=np.float64)[None], dtype=wp.float64)
    x = wp.array([[1., 2., 3.]], dtype=wp.float64)
    nefc = wp.array([3], dtype=int)
    done = wp.array([False], dtype=bool)
    overflow = wp.zeros(1, dtype=int)
    backend = sparse_newton_cusolver.Backend()
    with wp.ScopedCapture() as capture:
      solver = sparse_newton_cusolver.Solver(1, 3, backend)
      solver.row_solve(nefc, done, h, x, overflow)
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(x.numpy(), [[1., 2., 3.]])
    assert overflow.numpy()[0] == 0


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires cuSOLVER")
def test_relaxed_fresh_torch_stream_capture():
  import torch

  with wp.ScopedDevice("cuda:0"):
    matrix = np.array([[3., .2], [.2, 2.]])
    h = wp.array(matrix[None], dtype=wp.float64)
    b = np.array([[1., 2.]])
    x = wp.array(b, dtype=wp.float64)
    nefc = wp.array([2], dtype=int)
    done = wp.array([False], dtype=bool)
    overflow = wp.zeros(1, dtype=int)
    solver = sparse_newton_cusolver.Solver(1, 2)
    solver.row_solve(nefc, done, h, x, overflow)
    eager = x.numpy().copy()
    for _ in range(2):
      torch_stream = torch.cuda.Stream()
      stream = wp.stream_from_torch(torch_stream)
      x.assign(b)
      wp.synchronize()
      with wp.ScopedStream(stream):
        with wp.ScopedCapture(stream=stream, capture_mode=wp.CaptureMode.RELAXED) as capture:
          solver.row_solve(nefc, done, h, x, overflow)
        for _ in range(3):
          x.assign(b)
          wp.capture_launch(capture.graph, stream=stream)
        wp.synchronize_stream(stream)
      np.testing.assert_array_equal(x.numpy(), eager)
      assert overflow.numpy()[0] == 0


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires cuSOLVER")
def test_backend_must_be_prepared_before_capture():
  with wp.ScopedDevice("cuda:0"):
    with pytest.raises(RuntimeError, match="backend must be created before CUDA graph capture"):
      with wp.ScopedCapture():
        sparse_newton_cusolver.Backend()


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_residual_failure_latches_flag():
  with wp.ScopedDevice("cuda:0"):
    h = wp.array(np.eye(2, dtype=np.float64)[None], dtype=wp.float64)
    b = wp.array([[1., 1.]], dtype=wp.float64)
    x = wp.array([[1., 1.0001]], dtype=wp.float64)
    nefc = wp.array([2], dtype=int)
    info = wp.zeros((1, 4), dtype=int)
    overflow = wp.zeros(1, dtype=int)
    rhs = wp.empty((1, 2), dtype=wp.float32)
    residual64 = wp.empty((1, 2), dtype=wp.float64)
    count = wp.array([8], dtype=int)
    active = wp.zeros(1, dtype=int)
    wp.launch(sparse_newton_cusolver._residual, dim=2, inputs=[0, nefc, h, b, x],
              outputs=[rhs, residual64])
    wp.launch_tiled(sparse_newton_cusolver._refinement_state, dim=1,
                    inputs=[0, False, nefc, residual64, b, info], outputs=[count, active, overflow], block_dim=256)
    assert overflow.numpy()[0] & OverflowType.NEWTON_REFINEMENT


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires cuSOLVER")
def test_adaptive_refinement_and_stream_handles():
  with wp.ScopedDevice("cuda:0"):
    matrix = np.array([[1., 1. - 1e-5], [1. - 1e-5, 1.]])
    h = wp.array(matrix[None], dtype=wp.float64)
    b = np.array([[1., -1.]])
    x = wp.array(b, dtype=wp.float64)
    nefc = wp.array([2], dtype=int)
    done = wp.array([False], dtype=bool)
    overflow = wp.zeros(1, dtype=int)
    solver = sparse_newton_cusolver.Solver(1, 2)
    stream = wp.Stream()
    with wp.ScopedStream(stream):
      with wp.ScopedCapture() as capture:
        solver.row_solve(nefc, done, h, x, overflow)
      wp.capture_launch(capture.graph)
      np.testing.assert_allclose(matrix @ x.numpy()[0], b[0], rtol=1e-12, atol=1e-12)
      assert solver.refine_count.numpy()[0] > 2
      assert overflow.numpy()[0] == 0


def test_cpu_factor_failure_latches_flag():
  with wp.ScopedDevice("cpu"):
    h = wp.array(np.array([[[1., 2.], [2., 1.]]]), dtype=wp.float64)
    x = wp.array([[1., 1.]], dtype=wp.float64)
    nefc = wp.array([2], dtype=int)
    done = wp.array([False], dtype=bool)
    overflow = wp.zeros(1, dtype=int)
    wp.launch(newton_solver._sparse_newton_factor, dim=1, inputs=[nefc, done, h, x, overflow])
    assert overflow.numpy()[0] & OverflowType.NEWTON_REFINEMENT


def test_cpu_factor_uses_original_lower_triangle():
  with wp.ScopedDevice("cpu"):
    # The logical matrix is nonsymmetric to distinguish its two triangles.
    logical = np.array([[4., .9], [.2, 3.]])
    h = wp.array(logical.T[None].copy(), dtype=wp.float64)
    x = wp.array([[1., 2.]], dtype=wp.float64)
    nefc = wp.array([2], dtype=int)
    done = wp.array([False], dtype=bool)
    overflow = wp.zeros(1, dtype=int)
    wp.launch(newton_solver._sparse_newton_factor, dim=1, inputs=[nefc, done, h, x, overflow])
    np.testing.assert_allclose(x.numpy()[0], np.linalg.solve([[4., .2], [.2, 3.]], [1., 2.]))
    assert overflow.numpy()[0] == 0

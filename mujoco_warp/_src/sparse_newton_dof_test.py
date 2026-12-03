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
import types

import numpy as np
import pytest
import warp as wp

from unittest import mock

from mujoco_warp._src import discrete_coupled_test
from mujoco_warp._src import solver
from mujoco_warp._src import types as mjw_types
from mujoco_warp._src import sparse_newton_cusolver
from mujoco_warp._src import sparse_newton_dof


@wp.kernel
def _reference_beta(
  nefc: wp.array[int], indices: wp.array3d[int], weights: wp.array3d[float],
  coeff: wp.array2d[wp.float64], beta: wp.array2d[wp.float64],
):
  world, col = wp.tid()
  value = wp.float64(0.0)
  for row in range(nefc[world]):
    for slot in range(6):
      if indices[world, row, slot] == col:
        value += wp.float64(weights[world, row, slot]) * coeff[world, row]
  beta[world, col] = value


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_sparse_beta_matches_original_with_contact_rows(device):
  if device.startswith("cuda") and not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  with wp.ScopedDevice(device):
    indices = np.full((1, 5, 6), -1, dtype=np.int32)
    indices[0, 0, 0] = 0
    indices[0, 1:4, :3] = np.arange(1, 4)
    indices[0, 4, 0] = 4
    weights = np.arange(30, dtype=np.float32).reshape(1, 5, 6) / 7
    nefc = wp.array([5], dtype=int)
    done = wp.array([False], dtype=bool)
    indices = wp.array(indices, dtype=int)
    weights = wp.array(weights, dtype=float)
    coeff = wp.array([[0.1, 0.2, -0.3, 0.4, -0.5]], dtype=wp.float64)
    row_type = wp.array([[0, 7, 7, 7, 0]], dtype=int)
    ids = wp.array([[0, 0, 0, 0, 0]], dtype=int)
    dim = wp.array([3], dtype=int)
    address = wp.array([[1, 2, 3, -1, -1, -1]], dtype=int)
    actual = wp.empty((1, 5), dtype=wp.float64)
    expected = wp.empty_like(actual)
    wp.launch(solver._sparse_newton_beta, dim=(1, 5),
              inputs=[nefc, done, indices, weights, coeff, row_type, ids, dim, address], outputs=[actual])
    wp.launch(_reference_beta, dim=(1, 5), inputs=[nefc, indices, weights, coeff], outputs=[expected])
    np.testing.assert_array_equal(actual.numpy(), expected.numpy())


@wp.kernel
def _reference_jtb(
  nefc: wp.array[int], rownnz: wp.array2d[int], rowadr: wp.array2d[int],
  colind: wp.array3d[int], jac: wp.array3d[float], beta: wp.array2d[wp.float64],
  out: wp.array2d[float],
):
  world, dof = wp.tid()
  total = wp.float64(0.0)
  for row in range(nefc[world]):
    adr = rowadr[world, row]
    for j in range(rownnz[world, row]):
      if colind[world, 0, adr + j] == dof:
        total += wp.float64(jac[world, 0, adr + j]) * beta[world, row]
  out[world, dof] = float(total)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_sparse_jtb_matches_original_with_duplicate_dofs(device):
  if device.startswith("cuda") and not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  with wp.ScopedDevice(device):
    nefc = wp.array([3], dtype=int)
    rownnz = wp.array([[3, 2, 3]], dtype=int)
    rowadr = wp.array([[0, 3, 5]], dtype=int)
    colind = wp.array([[[2, 0, 2, 1, 0, 2, 1, 0]]], dtype=int)
    jac = wp.array([[[1.0, -3.0, 0.5, 0.125, 4.0, -2.0, 8.0, 0.25]]], dtype=float)
    beta = wp.array([[0.3, -0.2, 0.1]], dtype=wp.float64)
    done = wp.array([False], dtype=bool)
    lookup = wp.empty((1, 3, 4), dtype=int)
    count = wp.empty((1, 4), dtype=int)
    offset = wp.empty((1, 4), dtype=int)
    entries = wp.empty((1, 8), dtype=wp.vec2i)
    actual = wp.empty((1, 4), dtype=float)
    expected = wp.empty_like(actual)
    wp.launch(solver._sparse_newton_jac_lookup_clear, dim=lookup.shape, inputs=[nefc], outputs=[lookup])
    wp.launch(solver._sparse_newton_jac_lookup, dim=(1, 3),
              inputs=[nefc, rownnz, rowadr, colind], outputs=[lookup])
    wp.launch(solver._sparse_newton_csc_count, dim=count.shape, inputs=[nefc, lookup], outputs=[count])
    wp.utils.array_scan(count[0], offset[0], False)
    wp.launch(solver._sparse_newton_csc_compact, dim=count.shape,
              inputs=[nefc, lookup, offset], outputs=[entries])
    np.testing.assert_array_equal(lookup.numpy(), np.zeros((1, 3, 4), dtype=np.int32))
    wp.launch(solver._sparse_newton_jtb, dim=(1, 4),
              inputs=[nefc, done, rownnz, rowadr, colind, jac, beta, count, offset, entries], outputs=[actual])
    wp.launch(_reference_jtb, dim=(1, 4), inputs=[nefc, rownnz, rowadr, colind, jac, beta], outputs=[expected])
    np.testing.assert_array_equal(actual.numpy(), expected.numpy())
    # A captured update can see fewer rows than the cached transpose.
    nefc.assign([2])
    wp.launch(solver._sparse_newton_jtb, dim=(1, 4),
              inputs=[nefc, done, rownnz, rowadr, colind, jac, beta, count, offset, entries], outputs=[actual])
    wp.launch(_reference_jtb, dim=(1, 4), inputs=[nefc, rownnz, rowadr, colind, jac, beta], outputs=[expected])
    np.testing.assert_array_equal(actual.numpy(), expected.numpy())


def test_sparse_support_warp_preserves_duplicate_dofs_and_scan_boundaries():
  if not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  with wp.ScopedDevice("cuda:0"):
    nefc = wp.array([1], dtype=int)
    rownnz = wp.array([[4]], dtype=int)
    rowadr = wp.array([[0]], dtype=int)
    colind = wp.array([[[64, 0, 32, 64]]], dtype=int)
    jac = wp.array([[[1.0, 2.0, 3.0, 4.0]]], dtype=float)
    factor_nnz = wp.array(np.ones(65, dtype=np.int32), dtype=int)
    factor_adr = wp.array(np.arange(65, dtype=np.int32), dtype=int)
    factor_col = wp.array(np.arange(65, dtype=np.int32), dtype=int)
    factor = wp.zeros((1, 65), dtype=wp.float64)
    args = [nefc, rownnz, rowadr, colind, jac, factor_nnz, factor_adr, factor_col, factor]
    results = []
    for kernel, dim, block in (
      (solver._sparse_newton_support, (1, 1), 256),
      (solver._sparse_newton_support_warp, (1, 1, 32), 32),
    ):
      columns = wp.zeros((1, 1, 65), dtype=int)
      values = wp.zeros((1, 1, 65), dtype=wp.float64)
      counts = wp.zeros((1, 1), dtype=int)
      overflow = wp.zeros(1, dtype=int)
      marks = wp.zeros((1, 1, 65), dtype=int)
      wp.launch(kernel, dim=dim, inputs=args, outputs=[columns, values, counts, overflow, marks], block_dim=block)
      results.append((columns.numpy()[0, 0, :3], values.numpy()[0, 0, :3], counts.numpy(), overflow.numpy()))
    for reference, actual in zip(*results):
      np.testing.assert_array_equal(actual, reference)
    np.testing.assert_array_equal(results[1][0], [0, 32, 64])
    np.testing.assert_array_equal(results[1][1], [2.0, 3.0, 4.0])


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_dof_direction_and_world_guard(device):
  if device.startswith("cuda") and not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  with wp.ScopedDevice(device):
    n, rows = 3, 5
    mass = np.array([[4.0, 0.2, 3.0, -0.1, 0.4, 2.0]])
    jac = np.array([[1.0, 0.2, -0.3], [0.0, 1.0, 0.5], [0.4, -0.2, 1.0],
                    [0.7, 0.1, 0.2], [-0.1, 0.5, 0.9]], dtype=np.float32)
    # A non-diagonal curvature factor exercises the cone-block contraction.
    c = np.array([[1, 0, 0, 0, 0], [0.2, 0.8, 0, 0, 0], [0, -0.3, 0.7, 0, 0],
                  [0, 0, 0, 1.2, 0], [0, 0, 0, 0, 0.6]], dtype=np.float32)
    ids = np.full((2, rows, 6), -1, dtype=np.int32)
    weights = np.zeros((2, rows, 6), dtype=np.float32)
    for row in range(rows):
      ids[:, row, :rows] = np.arange(rows)
      weights[:, row, :rows] = c[row]
    arr = wp.array
    d = types.SimpleNamespace(
      nworld=2, njmax=rows, nefc=arr([rows, n], dtype=int), efm_qH64=arr(np.repeat(mass, 2, axis=0), dtype=wp.float64),
      efc=types.SimpleNamespace(
        J_rowadr=arr(np.tile(np.arange(rows, dtype=np.int32) * n, (2, 1)), dtype=int),
        J_rownnz=arr(np.full((2, rows), n, dtype=np.int32), dtype=int),
        J_colind=arr(np.tile(np.arange(n, dtype=np.int32), (2, 1, rows)), dtype=int),
        J=arr(np.tile(jac.reshape(1, 1, -1), (2, 1, 1)), dtype=float),
      ),
    )
    m = types.SimpleNamespace(
      nv=n, efm_qH_rowadr=arr([0, 1, 3], dtype=int), efm_qH_rownnz=arr([1, 2, 3], dtype=int),
      efm_qH_colind=arr([0, 0, 1, 0, 1, 2], dtype=int),
      block_dim=types.SimpleNamespace(update_gradient_grad=32),
    )
    grad = np.array([[0.8, -1.1, 0.3], [1.0, 2.0, 3.0]], dtype=np.float32)
    ctx = types.SimpleNamespace(
      done=arr([False, False], dtype=bool), sparse_schur=wp.zeros((2, n, n), dtype=wp.float64),
      dof_cj=wp.empty((2, 128, n), dtype=wp.float64),
      dof_batch=wp.empty(1, dtype=int), dof_batch_active=wp.empty(1, dtype=int),
      sparse_indices=arr(ids, dtype=int), sparse_weights=arr(weights, dtype=float),
      grad=arr(grad, dtype=float), sparse_coeff=wp.zeros((2, n), dtype=wp.float64),
      search=arr(np.full((2, n), 7, dtype=np.float32), dtype=float),
      search_dot=arr([7.0, 7.0], dtype=float), newton_decrement=arr([7.0, 7.0], dtype=float),
    )
    d.overflow = wp.zeros(2, dtype=int)
    if device.startswith("cuda"):
      ctx.cusolver = sparse_newton_cusolver.Solver(2, n)
    sparse_newton_dof.update(m, d, ctx)
    if device.startswith("cuda"):
      with wp.ScopedCapture() as capture:
        sparse_newton_dof.update(m, d, ctx)
      wp.capture_launch(capture.graph)
      wp.capture_launch(capture.graph)
    M = np.array([[4, .2, -.1], [.2, 3, .4], [-.1, .4, 2]])
    H = M + (c.astype(np.float64) @ jac).T @ (c.astype(np.float64) @ jac)
    x = np.linalg.solve(H, grad[0])
    np.testing.assert_allclose(ctx.search.numpy()[0], -x, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(ctx.search_dot.numpy()[0], x @ x, rtol=1e-6)
    np.testing.assert_allclose(ctx.newton_decrement.numpy()[0], x @ grad[0], rtol=1e-6)
    np.testing.assert_array_equal(ctx.search.numpy()[1], np.full(n, 7))


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_blocked_factor_partial_tile(device):
  if device.startswith("cuda") and not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  with wp.ScopedDevice(device):
    n = 35
    rng = np.random.default_rng(3)
    a = rng.standard_normal((n, n))
    a = a.T @ a + np.eye(n)
    h = wp.array(a[None], dtype=wp.float64)
    nefc = wp.array([n + 1], dtype=int)
    done = wp.array([False], dtype=bool)
    for k in range(0, n, 32):
      wp.launch_tiled(sparse_newton_dof._diagonal(min(32, n - k)), dim=1,
                      inputs=[k, nefc, done, h], block_dim=128)
      panels = (n - k - 1) // 32
      if panels:
        wp.launch_tiled(sparse_newton_dof._panel, dim=(1, panels), inputs=[k, nefc, done, h], block_dim=128)
        wp.launch_tiled(sparse_newton_dof._trailing, dim=(1, panels, panels),
                        inputs=[k, nefc, done, h], block_dim=128)
    factor = np.triu(h.numpy()[0])
    np.testing.assert_allclose(factor.T @ factor, a, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_all_curvature_batches_are_accumulated(device):
  if device.startswith("cuda") and not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  with wp.ScopedDevice(device):
    n, rows = 2, 129
    arr = wp.array
    ids = np.full((1, rows, 6), -1, dtype=np.int32)
    ids[0, :, 0] = np.arange(rows)
    weights = np.zeros((1, rows, 6), dtype=np.float32)
    weights[0, :, 0] = 1
    jac = np.zeros((1, 1, rows * n), dtype=np.float32)
    jac[0, 0, ::2] = 1
    jac[0, 0, -1] = 2
    d = types.SimpleNamespace(
      nworld=1, njmax=rows, nefc=arr([rows], dtype=int), efm_qH64=arr([[2., 0., 3.]], dtype=wp.float64),
      efc=types.SimpleNamespace(
        J_rowadr=arr([np.arange(rows, dtype=np.int32) * n], dtype=int),
        J_rownnz=arr(np.full((1, rows), n, dtype=np.int32), dtype=int),
        J_colind=arr(np.tile(np.arange(n, dtype=np.int32), (1, 1, rows)), dtype=int), J=arr(jac, dtype=float),
      ),
    )
    m = types.SimpleNamespace(
      nv=n, efm_qH_rowadr=arr([0, 1], dtype=int), efm_qH_rownnz=arr([1, 2], dtype=int),
      efm_qH_colind=arr([0, 0, 1], dtype=int), block_dim=types.SimpleNamespace(update_gradient_grad=32),
    )
    ctx = types.SimpleNamespace(
      done=arr([False], dtype=bool), sparse_schur=wp.zeros((1, n, n), dtype=wp.float64),
      dof_cj=wp.empty((1, 128, n), dtype=wp.float64), sparse_indices=arr(ids, dtype=int),
      dof_batch=wp.empty(1, dtype=int), dof_batch_active=wp.empty(1, dtype=int),
      sparse_weights=arr(weights, dtype=float), grad=arr([[1., 2.]], dtype=float),
      sparse_coeff=wp.zeros((1, n), dtype=wp.float64), search=wp.zeros((1, n), dtype=float),
      search_dot=wp.zeros(1, dtype=float), newton_decrement=wp.zeros(1, dtype=float),
    )
    d.overflow = wp.zeros(1, dtype=int)
    if device.startswith("cuda"):
      ctx.cusolver = sparse_newton_cusolver.Solver(1, n)
    sparse_newton_dof.update(m, d, ctx)
    expected = -np.linalg.solve(np.array([[131., 2.], [2., 7.]]), [1., 2.])
    np.testing.assert_allclose(ctx.search.numpy()[0], expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("state", [
  mjw_types.ConstraintState.CONE, mjw_types.ConstraintState.QUADRATIC, mjw_types.ConstraintState.SATISFIED,
])
def test_real_contact_direction_matches_dense_and_row_space(device, state):
  if device.startswith("cuda") and not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  with wp.ScopedDevice(device):
    helper = discrete_coupled_test.SparseNewtonTest()
    m, d, dense, row, active = helper._contexts()
    helper._set_contact_state(d, dense, row, state)
    with mock.patch.object(solver, "_use_sparse_newton", return_value=False):
      solver._update_gradient(m, d, dense)
    with mock.patch.object(solver, "_use_sparse_newton", return_value=True):
      solver._update_gradient(m, d, row)
    dense_search = dense.search.numpy().copy()
    row_search = row.search.numpy().copy()
    indices = wp.full((1, d.njmax, 6), -1, dtype=int)
    weights = wp.zeros((1, d.njmax, 6), dtype=float)
    wp.launch(
      solver._sparse_newton_curvature, dim=(1, d.njmax, 6),
      inputs=[d.nefc, dense.done, m.opt.impratio_invsqrt, d.contact.friction, d.contact.dim,
              d.contact.efc_address, d.efc.id, d.efc.state, d.efc.D, dense.Jaref],
      outputs=[indices, weights],
    )
    # Additional zero-curvature rows trigger DOF space without changing the Hessian.
    assert active <= m.nv < d.njmax
    d.nefc = wp.array([m.nv + 1], dtype=int)
    ctx = types.SimpleNamespace(
      done=dense.done, grad=dense.grad, sparse_schur=wp.empty((1, m.nv, m.nv), dtype=wp.float64),
      dof_cj=wp.empty((1, 128, m.nv), dtype=wp.float64), sparse_indices=indices, sparse_weights=weights,
      dof_batch=wp.empty(1, dtype=int), dof_batch_active=wp.empty(1, dtype=int),
      sparse_coeff=wp.empty((1, m.nv), dtype=wp.float64), search=wp.empty((1, m.nv), dtype=float),
      search_dot=wp.empty(1, dtype=float), newton_decrement=wp.empty(1, dtype=float),
    )
    if device.startswith("cuda"):
      ctx.cusolver = sparse_newton_cusolver.Solver(1, m.nv)
    sparse_newton_dof.update(m, d, ctx)
    np.testing.assert_allclose(ctx.search.numpy(), dense_search, rtol=3e-3, atol=3e-4)
    np.testing.assert_allclose(ctx.search.numpy(), row_search, rtol=3e-3, atol=3e-4)


def test_cpu_dof_factor_failure_latches_flag():
  with wp.ScopedDevice("cpu"):
    h = wp.array([[[1., 0.], [0., float("nan")]]], dtype=wp.float64)
    nefc = wp.array([3], dtype=int)
    done = wp.array([False], dtype=bool)
    grad = wp.array([[1., 1.]], dtype=float)
    x = wp.zeros((1, 2), dtype=wp.float64)
    overflow = wp.zeros(1, dtype=int)
    wp.launch(sparse_newton_dof._solve, dim=1, inputs=[nefc, done, h, grad, x, overflow])
    assert overflow.numpy()[0] & mjw_types.OverflowType.NEWTON_REFINEMENT

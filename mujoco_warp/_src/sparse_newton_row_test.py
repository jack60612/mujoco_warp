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

from mujoco_warp._src import solver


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



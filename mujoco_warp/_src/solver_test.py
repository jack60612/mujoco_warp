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

"""Tests for solver functions."""

import copy
from contextlib import nullcontext
from unittest import mock

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import ConeType
from mujoco_warp import SolverType
from mujoco_warp import test_data
from mujoco_warp._src import island
from mujoco_warp._src import solver
from mujoco_warp._src import types
from mujoco_warp._src import warp_util

# tolerance for difference between MuJoCo and MJWarp solver calculations - mostly
# due to float precision
_TOLERANCE = 5e-3

# tolerance for noslip comparisons against MuJoCo
_NOSLIP_TOLERANCE = 1e-4


def _assert_eq(a, b, name, tol=_TOLERANCE * 20):
  err_msg = f"mismatch: {name}"
  np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)


def _set_inertia_scale(m, d, ctx):
  """Set the inverse trace of M, as init_context does, for tests which skip it."""
  wp.launch_tiled(
    solver._inertia_scale,
    dim=d.nworld,
    inputs=[m.nv, m.M_rownnz, m.M_rowadr, d.M],
    outputs=[ctx.inertia_scale],
    block_dim=m.block_dim.inertia_scale,
  )


def _noslip_model(mjm, noslip_iterations):
  mjm = copy.deepcopy(mjm)
  mjm.opt.noslip_iterations = noslip_iterations
  return mjm


def _noslip_worlds(mjm, mjd, d, nworld, dqvel):
  """Returns MuJoCo data for each world, world 1 has perturbed velocities."""
  mjds = [mjd]
  if nworld == 2:
    mjd1 = copy.copy(mjd)
    mjd1.qvel[:] += dqvel
    mujoco.mj_forward(mjm, mjd1)
    qvel = d.qvel.numpy()
    qvel[1] = mjd1.qvel
    d.qvel.assign(qvel)
    mjds.append(mjd1)
  return mjds


def _noslip_states(efc_type, efc_id, efc_force, efc_state, contact_friction):
  """Returns sorted constraint states, excluding elliptic contacts on the cone boundary.

  The noslip solver projects elliptic contact forces onto the cone, so the state of these
  contacts (SATISFIED or CONE) depends on rounding.
  """
  states = []
  rowid = 0
  while rowid < efc_type.size:
    if efc_type[rowid] != mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC:
      states.append(efc_state[rowid])
      rowid += 1
      continue
    friction = contact_friction[efc_id[rowid]]
    dim = 1
    while rowid + dim < efc_type.size and efc_id[rowid + dim] == efc_id[rowid] and efc_type[rowid + dim] == efc_type[rowid]:
      dim += 1
    force = efc_force[rowid : rowid + dim]
    T = np.linalg.norm(force[1:] / friction[: dim - 1])
    if abs(force[0] - T) > 1e-4 * max(1.0, abs(force[0])):
      states.extend(efc_state[rowid : rowid + dim])
    rowid += dim
  return np.sort(states)


def _mul_m(mjm, mjd, vec):
  res = np.zeros(mjm.nv)
  mujoco.mj_mulM(mjm, mjd, res, vec)
  return res


def _qcqp_reference(A, b, d, r):
  """Port of mju_QCQP: min 0.5 x' A x + x' b s.t. sum (x_i / d_i)^2 <= r^2."""
  n = b.size
  A = A * np.outer(d, d)
  b = b * d
  res = np.zeros(n)
  la = 0.0
  for _ in range(20):
    Ala = A + la * np.eye(n)

    # Cholesky with 1e-10 rank threshold
    L = np.zeros((n, n))
    for j in range(n):
      diag = Ala[j, j] - L[j, :j] @ L[j, :j]
      if diag < 1e-10:
        return np.zeros(n), False
      L[j, j] = np.sqrt(diag)
      for i in range(j + 1, n):
        L[i, j] = (Ala[i, j] - L[i, :j] @ L[j, :j]) / L[j, j]

    res = -np.linalg.solve(Ala, b)
    val = res @ res - r * r
    if val < 1e-10:
      break
    deriv = -2.0 * res @ np.linalg.solve(Ala, res)
    delta = -val / deriv
    if delta < 1e-10:
      break
    la += delta

  return res * d, la != 0.0


@wp.kernel
def _qcqp_kernel(
  # In:
  n: int,
  A_in: wp.array[types.mat55],
  b_in: wp.array[types.vec5],
  d_in: wp.array[types.vec5],
  r_in: wp.array[float],
  # Out:
  res2_out: wp.array[types.vec5],
  active2_out: wp.array[int],
  res3_out: wp.array[types.vec5],
  active3_out: wp.array[int],
  res_out: wp.array[types.vec5],
  active_out: wp.array[int],
):
  tid = wp.tid()
  A = A_in[tid]
  b = b_in[tid]
  d = d_in[tid]
  r = r_in[tid]
  if n == 2:
    res2, active2 = solver._qcqp2(A, b, d, r)
    res2_out[tid] = res2
    active2_out[tid] = int(active2)
  if n == 3:
    res3, active3 = solver._qcqp3(A, b, d, r)
    res3_out[tid] = res3
    active3_out[tid] = int(active3)
  res, active = solver._qcqp(A, b, d, r, n)
  res_out[tid] = res
  active_out[tid] = int(active)


def _elliptic_dense_hessian_reference(m, d, ctx):
  contact_dim = d.contact.dim.numpy()
  contact_dist = d.contact.dist.numpy()
  contact_efc_address = d.contact.efc_address.numpy()
  contact_friction = d.contact.friction.numpy()
  contact_includemargin = d.contact.includemargin.numpy()
  contact_worldid = d.contact.worldid.numpy()
  efc_D = d.efc.D.numpy()
  efc_J = d.efc.J.numpy()
  efc_state = d.efc.state.numpy()
  impratio_invsqrt = m.opt.impratio_invsqrt.numpy()
  jaref = ctx.Jaref.numpy()
  h = np.zeros((d.nworld, m.nv, m.nv), dtype=np.float64)

  for conid in range(d.nacon.numpy()[0]):
    if contact_dist[conid] - contact_includemargin[conid] >= 0.0:
      continue
    worldid = contact_worldid[conid]
    efcid0 = contact_efc_address[conid, 0]
    if efcid0 < 0 or efc_state[worldid, efcid0] != types.ConstraintState.CONE.value:
      continue

    condim = contact_dim[conid]
    friction = contact_friction[conid]
    mu = friction[0] * impratio_invsqrt[worldid % impratio_invsqrt.shape[0]]
    mu2 = mu * mu
    dm = efc_D[worldid, efcid0] / (mu2 * (1.0 + mu2))
    if dm == 0.0:
      continue

    u = np.zeros(condim)
    scale = np.zeros(condim)
    u[0] = jaref[worldid, efcid0] * mu
    scale[0] = mu
    jac = np.zeros((condim, m.nv))
    for dim in range(condim):
      efcid = contact_efc_address[conid, dim]
      if efcid < 0:
        continue
      if dim > 0:
        scale[dim] = friction[dim - 1]
        u[dim] = jaref[worldid, efcid] * scale[dim]
      jac[dim] = efc_J[worldid, efcid, : m.nv]

    t = max(np.linalg.norm(u[1:]), types.MJ_MINVAL)
    inv_t = 1.0 / t
    mu_n_over_t = mu * u[0] * inv_t
    cone = np.zeros((condim, condim))
    for dim1 in range(condim):
      for dim2 in range(dim1 + 1):
        if dim1 == 0 and dim2 == 0:
          value = 1.0
        elif dim2 == 0:
          value = -mu * (u[dim1] * inv_t)
        else:
          value = mu_n_over_t * (u[dim1] * inv_t) * (u[dim2] * inv_t)
          if dim1 == dim2:
            value += mu2 - mu_n_over_t
        value *= dm * scale[dim1] * scale[dim2]
        cone[dim1, dim2] = value
        cone[dim2, dim1] = value

    h[worldid] += np.triu(jac.T @ cone @ jac)

  return h


def _elliptic_sparse_hessian_reference(m, d, ctx):
  contact_dim = d.contact.dim.numpy()
  contact_efc_address = d.contact.efc_address.numpy()
  contact_friction = d.contact.friction.numpy()
  contact_worldid = d.contact.worldid.numpy()
  efc_D = d.efc.D.numpy()
  efc_J = d.efc.J.numpy()
  efc_J_colind = d.efc.J_colind.numpy()
  efc_J_rowadr = d.efc.J_rowadr.numpy()
  efc_J_rownnz = d.efc.J_rownnz.numpy()
  efc_state = d.efc.state.numpy()
  impratio_invsqrt = m.opt.impratio_invsqrt.numpy()
  jaref = ctx.Jaref.numpy()
  h = np.zeros((d.nworld, m.nv, m.nv), dtype=np.float64)

  for conid in range(d.nacon.numpy()[0]):
    worldid = contact_worldid[conid]
    efcid0 = contact_efc_address[conid, 0]
    if efcid0 < 0 or efc_state[worldid, efcid0] != types.ConstraintState.CONE.value:
      continue

    condim = contact_dim[conid]
    friction = contact_friction[conid]
    mu = friction[0] * impratio_invsqrt[worldid % impratio_invsqrt.shape[0]]
    mu2 = mu * mu
    dm = efc_D[worldid, efcid0] / (mu2 * (1.0 + mu2))
    if dm == 0.0:
      continue

    u = np.zeros(condim)
    scale = np.zeros(condim)
    u[0] = jaref[worldid, efcid0] * mu
    scale[0] = mu
    jac = np.zeros((condim, m.nv))
    for dim in range(condim):
      efcid = contact_efc_address[conid, dim]
      if efcid < 0:
        continue
      if dim > 0:
        scale[dim] = friction[dim - 1]
        u[dim] = jaref[worldid, efcid] * scale[dim]
      rowadr = efc_J_rowadr[worldid, efcid]
      rownnz = efc_J_rownnz[worldid, efcid]
      cols = efc_J_colind[worldid, 0, rowadr : rowadr + rownnz]
      jac[dim, cols] = efc_J[worldid, 0, rowadr : rowadr + rownnz]

    t = max(np.linalg.norm(u[1:]), types.MJ_MINVAL)
    inv_t = 1.0 / t
    mu_n_over_t = mu * u[0] * inv_t
    cone = np.zeros((condim, condim))
    for dim1 in range(condim):
      for dim2 in range(dim1 + 1):
        if dim1 == 0 and dim2 == 0:
          value = 1.0
        elif dim2 == 0:
          value = -mu * (u[dim1] * inv_t)
        else:
          value = mu_n_over_t * (u[dim1] * inv_t) * (u[dim2] * inv_t)
          if dim1 == dim2:
            value += mu2 - mu_n_over_t
        value *= dm * scale[dim1] * scale[dim2]
        cone[dim1, dim2] = value
        cone[dim2, dim1] = value

    h[worldid] += np.triu(jac.T @ cone @ jac)

  return h


@wp.kernel
def _eval_elliptic_delta(
  # In:
  alpha: float,
  d_values: wp.array[float],
  frictionloss_values: wp.array[float],
  quad: wp.vec3,
  quad1: wp.vec3,
  quad2: wp.vec3,
  friction: types.vec5,
  # Out:
  result_out: wp.array[wp.vec3],
):
  result_out[0] = solver._compute_efc_eval_pt_elliptic(
    0,
    alpha,
    0,
    0,
    1.0,
    int(types.ConstraintType.CONTACT_ELLIPTIC),
    d_values,
    frictionloss_values,
    0.0,
    0.0,
    quad,
    friction,
    0,
    quad1,
    quad2,
  )


class SolverTest(parameterized.TestCase):
  @parameterized.parameters(False, True)
  def test_linesearch_sparse_jv_warp(self, compact):
    if not wp.get_device().is_cuda:
      self.skipTest("warp-per-row Jacobian multiply requires CUDA")
    rng = np.random.default_rng(92)
    rows, nv, width, warps = 21, 40, 37, 5
    nnz = wp.array(np.full((1, rows), width, dtype=np.int32), dtype=int)
    adr = wp.array((np.arange(rows, dtype=np.int32) * width).reshape(1, -1), dtype=int)
    cols = wp.array(rng.integers(0, nv, size=(1, 1, rows * width), dtype=np.int32), dtype=int)
    jac = wp.array(rng.normal(size=(1, 1, rows * width)).astype(np.float32), dtype=float)
    vec = wp.array(rng.normal(size=(1, nv)).astype(np.float32), dtype=float)
    mapping = np.arange(nv, dtype=np.int32)
    mapping[::7] = -1
    cdof = wp.array(mapping.reshape(1, -1), dtype=int)
    nefc = wp.array([rows], dtype=int)
    skip = wp.zeros(1, dtype=bool)
    inputs = [nefc, nnz, adr, cols, jac, cdof, vec, skip]
    expected = wp.zeros((1, rows), dtype=float)
    actual = wp.zeros_like(expected)
    wp.launch(solver._linesearch_jv_fused_kernel(True, nv, nv, compact), dim=(1, rows, 1), inputs=inputs, outputs=[expected])
    wp.launch(
      solver._linesearch_jv_sparse_warp(compact),
      dim=(1, warps, 32),
      inputs=[*inputs, warps],
      outputs=[actual],
      block_dim=256,
    )
    np.testing.assert_allclose(actual.numpy(), expected.numpy(), atol=2e-5, rtol=2e-5)
    nefc.fill_(rows + 1)
    actual.zero_()
    wp.launch(
      solver._linesearch_jv_sparse_warp(compact),
      dim=(1, warps, 32),
      inputs=[*inputs, warps],
      outputs=[actual],
      block_dim=256,
    )
    np.testing.assert_allclose(actual.numpy(), expected.numpy(), atol=2e-5, rtol=2e-5)
    actual.fill_(3.0)
    skip.fill_(True)
    wp.launch(
      solver._linesearch_jv_sparse_warp(compact),
      dim=(1, warps, 32),
      inputs=[*inputs, warps],
      outputs=[actual],
      block_dim=256,
    )
    np.testing.assert_array_equal(actual.numpy(), np.full((1, rows), 3.0))

  @parameterized.parameters(False, True)
  def test_constraint_sparse_warp_scatter(self, compact):
    if not wp.get_device().is_cuda:
      self.skipTest("warp-per-row scatter requires CUDA")
    rng = np.random.default_rng(83)
    rows, nv, width, warps = 21, 40, 37, 5
    nnz = wp.array(np.full((1, rows), width, dtype=np.int32), dtype=int)
    adr = wp.array((np.arange(rows, dtype=np.int32) * width).reshape(1, -1), dtype=int)
    cols = wp.array(rng.integers(0, nv, size=(1, 1, rows * width), dtype=np.int32), dtype=int)
    jac = wp.array(rng.normal(size=(1, 1, rows * width)).astype(np.float32), dtype=float)
    force = wp.array(rng.normal(size=(1, rows)).astype(np.float32), dtype=float)
    mapping = np.arange(nv, dtype=np.int32)
    mapping[::7] = -1
    cdof = wp.array(mapping.reshape(1, -1), dtype=int)
    nefc = wp.array([rows], dtype=int)
    changed = wp.array([1], dtype=int)
    done = wp.zeros(1, dtype=bool)
    inputs = [nefc, nnz, adr, cols, jac, force, cdof, changed, done]
    expected = wp.zeros((1, nv), dtype=float)
    actual = wp.zeros_like(expected)
    wp.launch(
      solver._update_constraint_init_qfrc_constraint_sparse(compact, 0),
      dim=(1, rows),
      inputs=inputs,
      outputs=[expected],
    )
    wp.launch(
      solver._update_constraint_init_qfrc_constraint_sparse_warp(compact),
      dim=(1, warps, 32),
      inputs=[*inputs, warps],
      outputs=[actual],
      block_dim=256,
    )
    np.testing.assert_allclose(actual.numpy(), expected.numpy(), atol=2e-5, rtol=2e-5)
    nefc.fill_(rows + 1)
    actual.zero_()
    wp.launch(
      solver._update_constraint_init_qfrc_constraint_sparse_warp(compact),
      dim=(1, warps, 32),
      inputs=[*inputs, warps],
      outputs=[actual],
      block_dim=256,
    )
    np.testing.assert_allclose(actual.numpy(), expected.numpy(), atol=2e-5, rtol=2e-5)
    actual.fill_(3.0)
    changed.zero_()
    wp.launch(
      solver._update_constraint_init_qfrc_constraint_sparse_warp(compact),
      dim=(1, warps, 32),
      inputs=[*inputs, warps],
      outputs=[actual],
      block_dim=256,
    )
    np.testing.assert_array_equal(actual.numpy(), np.full((1, nv), 3.0))
    changed.fill_(1)
    done.fill_(True)
    wp.launch(
      solver._update_constraint_init_qfrc_constraint_sparse_warp(compact),
      dim=(1, warps, 32),
      inputs=[*inputs, warps],
      outputs=[actual],
      block_dim=256,
    )
    np.testing.assert_array_equal(actual.numpy(), np.full((1, nv), 3.0))

  def test_newton_decrement_termination(self):
    """Newton stops when only its local model predicts convergence."""
    solver_niter = wp.zeros(1, dtype=int)
    nsolving = wp.ones(1, dtype=int)
    done = wp.zeros(1, dtype=bool)
    overflow = wp.zeros(1, dtype=int)

    wp.launch(
      solver._solve_done(types.OverflowType.NONE),
      dim=1,
      inputs=[
        wp.array([1.0e-6], dtype=float),
        2,
        wp.array([1.0], dtype=float),
        wp.array([4.0e-12], dtype=float),
        wp.array([1.0e-6], dtype=float),
        wp.array([2.0e-6], dtype=float),
        wp.array([1.0], dtype=float),
        done,
      ],
      outputs=[solver_niter, overflow, nsolving, done],
    )

    self.assertTrue(done.numpy()[0])
    self.assertEqual(solver_niter.numpy()[0], 1)
    self.assertEqual(nsolving.numpy()[0], 0)
    self.assertEqual(overflow.numpy()[0], 0)

  def test_solve_done_iterations_overflow(self):
    """Newton records overflow when iteration limit reached without convergence."""
    solver_niter = wp.zeros(1, dtype=int)
    nsolving = wp.ones(1, dtype=int)
    done = wp.zeros(1, dtype=bool)
    overflow = wp.zeros(1, dtype=int)

    wp.launch(
      solver._solve_done(types.OverflowType.NONE),
      dim=1,
      inputs=[
        wp.array([1.0e-6], dtype=float),
        1,
        wp.array([1.0], dtype=float),
        wp.array([1.0], dtype=float),
        wp.array([1.0], dtype=float),
        wp.array([1.0], dtype=float),
        wp.array([1.0], dtype=float),
        done,
      ],
      outputs=[solver_niter, overflow, nsolving, done],
    )

    self.assertTrue(done.numpy()[0])
    self.assertEqual(solver_niter.numpy()[0], 1)
    self.assertEqual(nsolving.numpy()[0], 0)
    self.assertTrue(overflow.numpy()[0] & types.OverflowType.ITERATIONS)

  def test_solve_done_zero_alpha_early_out(self):
    """Newton terminates immediately without overflow when linesearch alpha == 0."""
    solver_niter = wp.zeros(1, dtype=int)
    nsolving = wp.ones(1, dtype=int)
    done = wp.zeros(1, dtype=bool)
    overflow = wp.zeros(1, dtype=int)

    wp.launch(
      solver._solve_done(types.OverflowType.NONE),
      dim=1,
      inputs=[
        wp.array([1.0e-6], dtype=float),
        100,
        wp.array([1.0], dtype=float),
        wp.array([1.0], dtype=float),
        wp.array([1.0], dtype=float),
        wp.array([0.0], dtype=float),
        wp.array([0.0], dtype=float),
        done,
      ],
      outputs=[solver_niter, overflow, nsolving, done],
    )

    self.assertTrue(done.numpy()[0])
    self.assertEqual(solver_niter.numpy()[0], 1)
    self.assertEqual(nsolving.numpy()[0], 0)
    self.assertEqual(overflow.numpy()[0], 0)

  def test_solve_cg_finalize_iterations_overflow(self):
    """CG records overflow when iteration limit reached without convergence."""
    solver_niter = wp.zeros(1, dtype=int)
    nsolving = wp.ones(1, dtype=int)
    done = wp.zeros(1, dtype=bool)
    overflow = wp.zeros(1, dtype=int)
    beta = wp.zeros(1, dtype=float)

    wp.launch(
      solver._solve_beta_finalize_tiled(types.OverflowType.NONE),
      dim=(1, 32),
      inputs=[
        1,
        wp.array([1.0e-6], dtype=float),
        1,
        wp.array([1.0], dtype=float),
        wp.zeros((1, 1), dtype=float),
        wp.zeros((1, 1), dtype=float),
        wp.zeros((1, 1), dtype=float),
        wp.zeros((1, 1), dtype=float),
        wp.array([1.0], dtype=float),
        wp.array([1.0], dtype=float),
        wp.array([1.0], dtype=float),
        done,
      ],
      outputs=[solver_niter, overflow, beta, nsolving, done],
    )

    self.assertTrue(done.numpy()[0])
    self.assertEqual(solver_niter.numpy()[0], 1)
    self.assertEqual(nsolving.numpy()[0], 0)
    self.assertTrue(overflow.numpy()[0] & types.OverflowType.ITERATIONS)

  def test_solve_cg_finalize_zero_alpha_early_out(self):
    """CG terminates immediately without overflow when linesearch alpha == 0."""
    solver_niter = wp.zeros(1, dtype=int)
    nsolving = wp.ones(1, dtype=int)
    done = wp.zeros(1, dtype=bool)
    overflow = wp.zeros(1, dtype=int)
    beta = wp.zeros(1, dtype=float)

    wp.launch(
      solver._solve_beta_finalize_tiled(types.OverflowType.NONE),
      dim=(1, 32),
      inputs=[
        1,
        wp.array([1.0e-6], dtype=float),
        100,
        wp.array([1.0], dtype=float),
        wp.zeros((1, 1), dtype=float),
        wp.zeros((1, 1), dtype=float),
        wp.zeros((1, 1), dtype=float),
        wp.zeros((1, 1), dtype=float),
        wp.array([1.0], dtype=float),
        wp.array([1.0], dtype=float),
        wp.array([0.0], dtype=float),
        done,
      ],
      outputs=[solver_niter, overflow, beta, nsolving, done],
    )

    self.assertTrue(done.numpy()[0])
    self.assertEqual(solver_niter.numpy()[0], 1)
    self.assertEqual(nsolving.numpy()[0], 0)
    self.assertEqual(overflow.numpy()[0], 0)

  def test_cg_initial_gradient_stop(self):
    """The initial test uses the scaled gradient, not the preconditioned cost gap."""
    grad = wp.array([[1.0e-2], [1.0e-7]], dtype=float)
    mgrad = wp.array([[1.0e-5], [1.0e-7]], dtype=float)
    done = wp.zeros(2, dtype=bool)
    nsolving = wp.array([2], dtype=int)
    search = wp.zeros((2, 1), dtype=float)
    search_dot = wp.zeros(2, dtype=float)
    prev_grad = wp.zeros((2, 1), dtype=float)
    prev_mgrad = wp.zeros((2, 1), dtype=float)
    wp.launch_tiled(
      solver._solve_init_search_cg_tiled,
      dim=2,
      inputs=[1, wp.array([1.0e-6], dtype=float), wp.array([1.0, 1.0], dtype=float), grad, mgrad],
      outputs=[search, search_dot, prev_grad, prev_mgrad, done, nsolving],
      block_dim=32,
    )
    np.testing.assert_array_equal(done.numpy(), [False, True])
    self.assertEqual(nsolving.numpy()[0], 1)
    np.testing.assert_allclose(search.numpy(), -mgrad.numpy())

  @parameterized.named_parameters(
    ("zero_alpha", 0.0, 1.0, 1.0, 2, True, False),
    ("no_improvement", 1.0, 0.0, 1.0, 2, True, False),
    ("negative_improvement", 1.0, -1.0, 1.0, 2, True, False),
    ("small_improvement", 1.0, 1.0e-7, 1.0, 2, False, False),
    ("gradient_met", 1.0, 1.0e-7, 1.0e-14, 2, True, False),
    ("cap", 1.0, 1.0e-7, 1.0, 1, True, True),
  )
  def test_cg_stop_termination(self, alpha, improvement, grad_dot, cap, expected, capped):
    """CG ignores a small improvement but stops when the line search makes no progress."""
    niter = wp.zeros(1, dtype=int)
    nsolving = wp.ones(1, dtype=int)
    done = wp.zeros(1, dtype=bool)
    overflow = wp.zeros(1, dtype=int)
    beta = wp.zeros(1, dtype=float)
    wp.launch(
      solver._solve_beta_finalize_tiled(types.OverflowType.NONE),
      dim=(1, 32),
      inputs=[
        1,
        wp.array([1.0e-6], dtype=float),
        cap,
        wp.array([1.0], dtype=float),
        wp.zeros((1, 1), dtype=float),
        wp.zeros((1, 1), dtype=float),
        wp.zeros((1, 1), dtype=float),
        wp.zeros((1, 1), dtype=float),
        wp.array([improvement], dtype=float),
        wp.array([grad_dot], dtype=float),
        wp.array([alpha], dtype=float),
        done,
      ],
      outputs=[niter, overflow, beta, nsolving, done],
    )
    self.assertEqual(bool(done.numpy()[0]), expected)
    self.assertEqual(niter.numpy()[0], 1)
    self.assertEqual(nsolving.numpy()[0], int(not expected))
    self.assertEqual(bool(overflow.numpy()[0] & types.OverflowType.ITERATIONS), capped)

  # Transition cases use powers of two so the exact delta is below the absolute-cost ulp.
  @parameterized.named_parameters(
    ("middle_zone", 1.0e-4, (0.0, 0.0, 0.0), (0.5, 1.0e-4, 1.0), (0.0, 0.0, 1.0e8), (-0.5, -5000.0, 1.0)),
    (
      "quadratic_zone",
      1.0e-4,
      (1.25e7, -5000.0, 0.5),
      (-2.0, 0.0, 1.0),
      (0.0, 0.0, 1.0),
      (-0.5, -5000.0, 1.0),
    ),
    (
      "cone_to_quadratic",
      2.44140625e-4,
      (33546241.0, -8192.0, 33554432.0),
      (-0.999755859375, -1.0, 1.0),
      (-1.0, 1.0, 16777216.0),
      (0.5, 8192.0, 67108864.0),
    ),
    (
      "quadratic_to_cone",
      2.44140625e-4,
      (33546241.0, -8192.0, 33554432.0),
      (-1.0, 1.0, 0.9995117783546448),
      (0.999755859375, 1.0, 16777216.0),
      (-0.5, 0.0, 0.0),
    ),
    (
      "satisfied_to_quadratic",
      2.44140625e-4,
      (1.0, -16384.0, 67108864.0),
      (2.44140625e-4, -2.0, 0.0),
      (0.0, 0.0, 16777216.0),
      (1.0, 16384.0, 134217728.0),
    ),
  )
  def test_elliptic_shifted_cost_preserves_small_delta(self, alpha, quad, quad1, quad2, expected):
    """Elliptic cost deltas remain visible below the absolute-cost ulp."""
    result = wp.empty(1, dtype=wp.vec3)
    wp.launch(
      _eval_elliptic_delta,
      dim=1,
      inputs=[
        alpha,
        wp.zeros(1, dtype=float),
        wp.zeros(1, dtype=float),
        wp.vec3(*quad),
        wp.vec3(*quad1),
        wp.vec3(*quad2),
        types.vec5(1.0, 0.0, 0.0, 0.0, 0.0),
      ],
      outputs=[result],
    )

    np.testing.assert_allclose(result.numpy()[0], expected, rtol=1.0e-6, atol=1.0e-6)

  @parameterized.product(
    cone=tuple(ConeType),
    solver_=tuple(SolverType),
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
  )
  def test_constraint_update(self, cone, solver_, jacobian):
    """Tests _update_constraint function is correct."""
    for keyframe in range(3):
      mjm, mjd, m, d = test_data.fixture(
        "constraints.xml",
        keyframe=keyframe,
        overrides={"opt.solver": solver_, "opt.cone": cone, "opt.jacobian": jacobian, "opt.iterations": 0},
      )

      def update_constraints(qacc):
        jaref = np.zeros(mjd.nefc, dtype=float)
        cost = np.zeros(1)
        mujoco.mj_mulJacVec(mjm, mjd, jaref, qacc)
        mujoco.mj_constraintUpdate(mjm, mjd, jaref - mjd.efc_aref, cost, 0)

      update_constraints(mjd.qacc)

      # solve with 0 iterations just initializes constraints and then exits
      d.efc.force.fill_(wp.inf)
      d.qfrc_constraint.fill_(wp.inf)
      ctx = solver._create_solver_context(m, d)
      solver._solve(m, d, ctx)

      # Get the ordering indices based on efc_force, efc_state for MJWarp
      nefc = d.nefc.numpy()[0]
      efc_force = d.efc.force.numpy()[0, :nefc]
      efc_state = d.efc.state.numpy()[0, :nefc]
      # Get the ordering indices based on efc_force, efc_state for MuJoCo
      mjd_efc_force = mjd.efc_force[:nefc]
      mjd_efc_state = mjd.efc_state[:nefc]

      # Create sorting keys using lexsort (more efficient for multiple keys)
      d_sort_indices = np.lexsort((efc_force, efc_state))
      mjd_sort_indices = np.lexsort((mjd_efc_force, mjd_efc_state))

      solver.init_context(m, d, ctx, grad=False)
      qfrc_constraint = d.qfrc_constraint.numpy()[0]

      efc_sorted_force = efc_force[d_sort_indices]
      efc_sorted_state = efc_state[d_sort_indices]
      mjd_sorted_force = mjd_efc_force[mjd_sort_indices]
      mjd_sorted_state = mjd_efc_state[mjd_sort_indices]

      _assert_eq(efc_sorted_state, mjd_sorted_state, "efc_state")
      _assert_eq(efc_sorted_force, mjd_sorted_force, "efc_force")
      _assert_eq(qfrc_constraint, mjd.qfrc_constraint, "qfrc_constraint")

  @parameterized.product(
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC),
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
  )
  def test_init_linesearch(self, cone, jacobian):
    """Test linesearch initialization."""
    for keyframe in range(3):
      mjm, mjd, m, d = test_data.fixture(
        "constraints.xml",
        keyframe=keyframe,
        overrides={
          "opt.iterations": 0,
          "opt.ls_iterations": 1,
          "opt.cone": cone,
          "opt.jacobian": jacobian,
        },
      )

      # One step to obtain more non-zeros results
      mjw.step(m, d)

      # Create a SolverContext to access internal solver arrays
      ctx = solver._create_solver_context(m, d)
      solver._solve(m, d, ctx)

      # Calculate target values
      nefc = d.nefc.numpy()[0]
      ctx_search_np = ctx.search.numpy()[0]
      if m.is_sparse:
        efc_J_np = np.zeros((nefc, m.nv))
        mujoco.mju_sparse2dense(
          efc_J_np,
          d.efc.J.numpy()[0, 0],
          d.efc.J_rownnz.numpy()[0, :nefc],
          d.efc.J_rowadr.numpy()[0, :nefc],
          d.efc.J_colind.numpy()[0, 0],
        )
      else:
        efc_J_np = d.efc.J.numpy()[0, :nefc, : m.nv]
      efc_Ma_np = d.efc.Ma.numpy()[0]
      ctx_Jaref_np = ctx.Jaref.numpy()[0][:nefc]
      efc_D_np = d.efc.D.numpy()[0][:nefc]
      qfrc_smooth_np = d.qfrc_smooth.numpy()[0]

      target_mv = np.zeros(mjm.nv)
      mujoco.mj_mulM(mjm, mjd, target_mv, ctx_search_np)
      target_jv = efc_J_np @ ctx_search_np
      target_quad_gauss = np.array(
        [
          0.0,
          np.dot(ctx_search_np, efc_Ma_np - qfrc_smooth_np),
          0.5 * np.dot(ctx_search_np, target_mv),
        ]
      )
      target_quad = np.transpose(
        np.vstack(
          [
            0.5 * ctx_Jaref_np * ctx_Jaref_np * efc_D_np,
            target_jv * ctx_Jaref_np * efc_D_np,
            0.5 * target_jv * target_jv * efc_D_np,
          ]
        )
      )

      # Reset and launch linesearch
      ctx.jv.fill_(wp.inf)
      ctx.search_unchanged.fill_(False)
      solver._linesearch(m, d, ctx)

      # mv and jv are always written
      ctx_mv = ctx.mv.numpy()[0]
      ctx_jv = ctx.jv.numpy()[0]
      _assert_eq(ctx_mv, target_mv, "mv")
      _assert_eq(ctx_jv[:nefc], target_jv[:nefc], "jv")

  @parameterized.product(
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC), jacobian=(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE)
  )
  def test_update_gradient_CG(self, cone, jacobian):
    """Test _update_gradient function is correct for the CG solver."""
    mjm, mjd, m, d = test_data.fixture(
      "humanoid/humanoid.xml",
      keyframe=0,
      overrides={"opt.cone": cone, "opt.solver": SolverType.CG, "opt.jacobian": jacobian, "opt.iterations": 0},
    )

    # Create SolverContext and initialize
    ctx = solver._create_solver_context(m, d)
    solver.init_context(m, d, ctx, grad=True)

    # Calculate Mgrad with Mujoco C
    mj_Mgrad = np.zeros(shape=(1, mjm.nv), dtype=float)
    mj_grad = np.tile(ctx.grad.numpy()[:, : mjm.nv], (1, 1))
    mujoco.mj_solveM(mjm, mjd, mj_Mgrad, mj_grad)

    ctx_Mgrad = ctx.Mgrad.numpy()[0, : mjm.nv]
    _assert_eq(ctx_Mgrad, mj_Mgrad[0], name="Mgrad")

  @parameterized.parameters("humanoid/humanoid.xml", "pendula.xml")
  def test_update_gradient_CG_skips_done_worlds(self, path):
    """The CG preconditioner solve leaves the Mgrad of done worlds, whose grad is not updated.

    The other world's Mgrad is solved again: bitwise on the CPU, to rounding on the GPU, where the
    fused sparse back-substitution's colliding atomic adds round in launch order.
    """
    _, _, m, d = test_data.fixture(
      path, nworld=2, qpos_noise=0.2, overrides={"opt.solver": SolverType.CG, "opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE}
    )
    mjw.fwd_position(m, d)
    mjw.fwd_velocity(m, d)
    mjw.fwd_actuation(m, d)
    mjw.fwd_acceleration(m, d)
    ctx = solver._create_solver_context(m, d)
    solver.init_context(m, d, ctx, grad=True)
    expected = ctx.Mgrad.numpy()

    ctx.done.assign(np.array([False, True]))
    ctx.Mgrad.fill_(7.0)
    solver._update_gradient(m, d, ctx)
    mgrad = ctx.Mgrad.numpy()[:, : m.nv]
    if wp.get_device().is_cuda:
      np.testing.assert_allclose(mgrad[0], expected[0, : m.nv], rtol=1e-4, atol=1e-5 * np.abs(expected[0, : m.nv]).max())
    else:
      np.testing.assert_array_equal(mgrad[0].view(np.uint32), expected[0, : m.nv].view(np.uint32))
    np.testing.assert_array_equal(mgrad[1], np.full(m.nv, 7.0, dtype=np.float32))

  @parameterized.parameters(1, 32, 256)
  def test_inertia_scale_is_the_serial_trace(self, block_dim):
    """The block-parallel inverse trace of M adds the diagonal in dof order, bitwise."""
    _, _, m, d = test_data.fixture("humanoid/humanoid.xml", nworld=3, qpos_noise=0.5)
    mjw.fwd_position(m, d)
    M = d.M.numpy()
    diag = m.M_rowadr.numpy() + m.M_rownnz.numpy() - 1
    expected = np.empty(d.nworld, dtype=np.float32)
    for w in range(d.nworld):
      trace = np.float32(0.0)
      for i in range(m.nv):
        trace = np.float32(trace + M[w, diag[i]])
      expected[w] = np.float32(1.0) / np.maximum(np.float32(types.MJ_MINVAL), trace)

    out = wp.zeros(d.nworld, dtype=float)
    wp.launch_tiled(
      solver._inertia_scale, dim=d.nworld, inputs=[m.nv, m.M_rownnz, m.M_rowadr, d.M], outputs=[out], block_dim=block_dim
    )
    np.testing.assert_array_equal(out.numpy().view(np.uint32), expected.view(np.uint32))

  def test_linesearch_accepts_sub_float32_improvement(self):
    """Line search should not lose small improvements on large absolute costs."""
    _, _, m, d = test_data.fixture(
      "constraints.xml",
      overrides={
        "opt.cone": ConeType.PYRAMIDAL,
        "opt.jacobian": mujoco.mjtJacobian.mjJAC_DENSE,
        "opt.iterations": 0,
        "opt.ls_iterations": 50,
      },
    )

    ctx = solver._create_solver_context(m, d)
    _set_inertia_scale(m, d, ctx)

    d.ne = wp.array([0], dtype=int)
    d.nf = wp.array([0], dtype=int)
    d.nefc = wp.array([1], dtype=int)
    d.nacon = wp.array([0], dtype=int)
    d.M = wp.zeros(d.M.shape, dtype=float)
    d.qacc = wp.zeros(d.qacc.shape, dtype=float)
    d.efc.Ma = wp.zeros(d.efc.Ma.shape, dtype=float)
    d.qfrc_smooth = wp.zeros(d.qfrc_smooth.shape, dtype=float)

    efc_j = np.zeros(d.efc.J.shape, dtype=np.float32)
    efc_j[0, 0, 0] = 1.0
    d.efc.J = wp.array(efc_j, dtype=float)

    efc_d = np.zeros(d.efc.D.shape, dtype=np.float32)
    efc_d[0, 0] = 0.004
    d.efc.D = wp.array(efc_d, dtype=float)
    d.efc.frictionloss = wp.zeros(d.efc.frictionloss.shape, dtype=float)

    search = np.zeros(ctx.search.shape, dtype=np.float32)
    search[0, 0] = 1.0
    ctx.search = wp.array(search, dtype=float)
    jaref = np.zeros(ctx.Jaref.shape, dtype=np.float32)
    jaref[0, 0] = -1.0
    ctx.Jaref = wp.array(jaref, dtype=float)
    ctx.search_dot = wp.array([1.0], dtype=float)
    ctx.done = wp.array([False], dtype=bool)
    ctx.search_unchanged.fill_(False)

    solver._linesearch(m, d, ctx)

    self.assertGreater(d.qacc.numpy()[0, 0], 0.5)
    self.assertGreater(ctx.improvement.numpy()[0], 0.001)

    qfrc_smooth = np.zeros(d.qfrc_smooth.shape, dtype=np.float32)
    qfrc_smooth[0, 0] = -0.0005
    d.qfrc_smooth = wp.array(qfrc_smooth, dtype=float)
    d.qacc = wp.zeros(d.qacc.shape, dtype=float)
    d.efc.Ma = wp.zeros(d.efc.Ma.shape, dtype=float)

    search = np.zeros(ctx.search.shape, dtype=np.float32)
    search[0, 0] = -2.0
    ctx.search = wp.array(search, dtype=float)
    jaref = np.zeros(ctx.Jaref.shape, dtype=np.float32)
    jaref[0, 0] = 1.0
    ctx.Jaref = wp.array(jaref, dtype=float)
    ctx.search_dot = wp.array([4.0], dtype=float)
    ctx.done = wp.array([False], dtype=bool)
    ctx.search_unchanged.fill_(False)

    solver._linesearch(m, d, ctx)

    self.assertLess(d.qacc.numpy()[0, 0], -1.0)
    self.assertLess(ctx.improvement.numpy()[0], 0.001)
    self.assertGreater(ctx.improvement.numpy()[0], 0.0004)

  def test_linesearch_requires_cost_improvement_to_converge(self):
    """Line search should not converge at an unimproved bound."""
    _, _, m, d = test_data.fixture(
      "constraints.xml",
      overrides={
        "opt.cone": ConeType.PYRAMIDAL,
        "opt.jacobian": mujoco.mjtJacobian.mjJAC_DENSE,
        "opt.iterations": 0,
        "opt.ls_iterations": 50,
      },
    )
    ctx = solver._create_solver_context(m, d)

    # Exercise derivative convergence with a loose scaled tolerance.
    ctx.inertia_scale.fill_(1.0 / (1.0e9 * m.nv))
    d.ne = wp.array([1], dtype=int)
    d.nf = wp.array([0], dtype=int)
    d.nefc = wp.array([4], dtype=int)
    d.nacon = wp.array([0], dtype=int)
    d.M.zero_()
    d.qacc.zero_()
    d.efc.Ma.zero_()
    d.qfrc_smooth.zero_()

    efc_j = np.zeros(d.efc.J.shape, dtype=np.float32)
    efc_j[0, :4, 0] = [1.0, -1.0, -1.0, 1.0]
    d.efc.J.assign(efc_j)

    efc_d = np.zeros(d.efc.D.shape, dtype=np.float32)
    efc_d[0, :4] = [0.0030866014, 1.7318993, 4555.986, 0.14425136]
    d.efc.D.assign(efc_d)
    d.efc.frictionloss.zero_()

    search = np.zeros(ctx.search.shape, dtype=np.float32)
    search[0, 0] = 1.0
    ctx.search.assign(search)
    jaref = np.zeros(ctx.Jaref.shape, dtype=np.float32)
    jaref[0, :4] = [-4.634305, 1.5213286, 0.03916324, 1.388601]
    ctx.Jaref.assign(jaref)
    ctx.search_dot.fill_(1.0)
    ctx.done.fill_(False)
    ctx.search_unchanged.fill_(False)

    solver._linesearch(m, d, ctx)

    self.assertGreater(d.qacc.numpy()[0, 0], 0.03)
    self.assertGreater(ctx.improvement.numpy()[0], 5.0e-4)

  def test_linesearch_converges_at_stationary_start(self):
    """Line search should converge when its start is already the line minimum."""
    # Captured from a box resting on a plane, warm-started at its float32 solution: the slope at
    # alpha = 0 and every cost change are rounding noise, so no step strictly improves the cost.
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="5 5 0.1"/>
          <body pos="0 0 0.049">
            <freejoint/>
            <geom type="box" size="0.05 0.05 0.05"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    ctx = solver._create_solver_context(m, d)
    _set_inertia_scale(m, d, ctx)

    efc_J = [
      [0.0, 1.0, 1.0, -5.3886324e-05, 0.05, -0.05],
      [0.0, -1.0, 1.0, -0.09994611, 0.05, 0.05],
      [-1.0, 0.0, 1.0, -0.05, 0.09994611, -0.05],
      [1.0, 0.0, 1.0, -0.05, 5.3886324e-05, 0.05],
      [0.0, 1.0, 1.0, -5.3886324e-05, -0.05, 0.05],
      [0.0, -1.0, 1.0, -0.09994611, -0.05, -0.05],
      [-1.0, 0.0, 1.0, -0.05, -5.3886324e-05, -0.05],
      [1.0, 0.0, 1.0, -0.05, -0.09994611, 0.05],
      [0.0, 1.0, 1.0, 0.09994611, 0.05, -0.05],
      [0.0, -1.0, 1.0, 5.3886324e-05, 0.05, 0.05],
      [-1.0, 0.0, 1.0, 0.05, 0.09994611, 0.05],
      [1.0, 0.0, 1.0, 0.05, 5.3886324e-05, -0.05],
      [0.0, 1.0, 1.0, 0.09994611, -0.05, 0.05],
      [0.0, -1.0, 1.0, 5.3886324e-05, -0.05, -0.05],
      [-1.0, 0.0, 1.0, 0.05, -5.3886324e-05, 0.05],
      [1.0, 0.0, 1.0, 0.05, -0.09994611, -0.05],
    ]
    efc_D = 2.27938
    jaref = [
      -0.26898766,
      -0.26898766,
      -0.26898766,
      -0.26898766,
      -0.26898766,
      -0.26898763,
      -0.26898766,
      -0.26898766,
      -0.26898766,
      -0.26898766,
      -0.26898766,
      -0.26898766,
      -0.2689877,
      -0.26898763,
      -0.26898763,
      -0.26898766,
    ]
    search = [-2.6907532e-09, 1.0365673e-08, -8.1853896e-17, -2.0852168e-08, -1.2571091e-07, 9.2155496e-08]
    search_dot = 2.4845367e-14
    efc_Ma = [-3.1322562e-09, -1.57873e-09, -2.102178e-09, -1.3895347e-10, 1.2078877e-10, -7.200439e-11]
    qfrc_smooth = [-1.323489e-23, 0.0, -9.81, 2.3210504e-25, -3.9414281e-25, -6.260127e-30]

    nefc = len(efc_J)
    d.nefc.fill_(nefc)
    d.ne.zero_()
    d.nf.zero_()
    d.efc.frictionloss.zero_()
    J = np.zeros(d.efc.J.shape, dtype=np.float32)
    J[0, :nefc, :6] = efc_J
    d.efc.J.assign(J)
    D = np.zeros(d.efc.D.shape, dtype=np.float32)
    D[0, :nefc] = efc_D
    d.efc.D.assign(D)
    Jaref = np.zeros(ctx.Jaref.shape, dtype=np.float32)
    Jaref[0, :nefc] = jaref
    ctx.Jaref.assign(Jaref)
    ctx.search.assign(np.array([search], dtype=np.float32))
    ctx.search_dot.fill_(search_dot)
    d.efc.Ma.assign(np.array([efc_Ma], dtype=np.float32))
    d.qfrc_smooth.assign(np.array([qfrc_smooth], dtype=np.float32))
    ctx.search_unchanged.zero_()
    ctx.done.fill_(False)
    d.overflow.zero_()
    ctx.alpha.fill_(wp.inf)

    solver._linesearch(m, d, ctx)

    self.assertFalse(d.overflow.numpy()[0] & types.OverflowType.LS_ITERATIONS)
    self.assertEqual(ctx.alpha.numpy()[0], 0.0)

  def _slide_linesearch(self, efc_D, frictionloss, jaref):
    """Line search on friction rows of one slide joint whose slopes cancel exactly at alpha = 0."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option solver="CG" jacobian="dense" iterations="0"/>
        <worldbody>
          <body>
            <joint type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      njmax=5,
    )
    ctx = solver._create_solver_context(m, d)
    _set_inertia_scale(m, d, ctx)
    d.ne.zero_()
    d.nf.fill_(5)
    d.nefc.fill_(5)
    d.nacon.zero_()
    d.M.fill_(1.0)
    d.qacc.zero_()
    d.efc.Ma.zero_()
    d.qfrc_smooth.zero_()
    d.efc.J.fill_(1.0)
    d.efc.D.assign(np.array([efc_D], dtype=np.float32))
    d.efc.frictionloss.assign(np.array([frictionloss], dtype=np.float32))
    ctx.Jaref.assign(np.array([jaref], dtype=np.float32))
    ctx.search.fill_(2.0**-24)
    ctx.search_dot.fill_(2.0**-48)
    ctx.done.fill_(False)
    ctx.search_unchanged.fill_(False)
    d.overflow.zero_()
    ctx.alpha.fill_(wp.inf)

    solver._linesearch(m, d, ctx)
    return d, ctx

  def test_linesearch_converges_when_float32_drops_slope_terms(self):
    """Line search should converge at a minimum whose slope float32 cannot resolve."""
    # from newton-physics/newton#4212: the float32 reduction loses the small slope terms, and no
    # step strictly improves the cost
    stiffness = 2.0**8
    offset = 2.0**28
    large = stiffness * offset
    small = 8.0
    small_offset = 1.5 * 2.0**10
    d, ctx = self._slide_linesearch(
      [stiffness, 1.0, 1.0, 1.0, 1.0],
      [2 * large, small, large, 0.0, small],
      [offset, small_offset, -16 * large, 0.0, -small_offset],
    )

    self.assertFalse(d.overflow.numpy()[0] & types.OverflowType.LS_ITERATIONS)
    self.assertEqual(ctx.alpha.numpy()[0], 0.0)

  def test_linesearch_rejects_rounding_improvement_at_stationary_start(self):
    """Line search should not take a step whose cost improvement is float32 rounding."""
    # the slope at alpha = 0 is exactly zero, but rounding of the ~1e18 costs reports an improvement
    large = 2.0**36
    small = 8.0
    d, ctx = self._slide_linesearch(
      [1.0, 1.0, 1.0, 1.0, 1.0],
      [large, small, large, 0.0, small],
      [1.0e9, 1.0e9, -1.0e9, 1.0e9, -1.0e9],
    )

    self.assertEqual(ctx.alpha.numpy()[0], 0.0)
    self.assertEqual(d.qacc.numpy()[0, 0], 0.0)

  @parameterized.parameters(1, 2)
  def test_linesearch_accepts_converged_newton_point(self, nworld):
    """Linesearch should accept a Newton point at the minimizer whatever its derivative sign."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <joint type="slide"/>
            <geom size="0.1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={
        "opt.cone": ConeType.PYRAMIDAL,
        "opt.jacobian": mujoco.mjtJacobian.mjJAC_DENSE,
        "opt.iterations": 0,
        "opt.ls_iterations": 50,
      },
      nworld=nworld,
      njmax=2,
    )
    ctx = solver._create_solver_context(m, d)
    _set_inertia_scale(m, d, ctx)

    # cost 0.5 * (alpha - target)^2 from an equality row plus 0.5 * (alpha - 1)^2 from an
    # inequality row active for alpha < 1: Newton from 0 undershoots, and the second Newton step
    # lands exactly on the minimizer alpha = target, where the derivative is zero and bracketing
    # alone rejects it
    d.ne.fill_(1)
    d.nf.fill_(0)
    d.nefc.fill_(2)
    d.nacon.fill_(0)
    d.M.zero_()
    d.qacc.zero_()
    d.efc.Ma.zero_()
    d.qfrc_smooth.zero_()

    efc_j = np.zeros(d.efc.J.shape, dtype=np.float32)
    efc_j[:, :2, 0] = 1.0
    d.efc.J.assign(efc_j)

    efc_d = np.zeros(d.efc.D.shape, dtype=np.float32)
    efc_d[:, :2] = 1.0
    d.efc.D.assign(efc_d)
    d.efc.frictionloss.zero_()

    search = np.zeros(ctx.search.shape, dtype=np.float32)
    search[:, 0] = 1.0
    ctx.search.assign(search)

    targets = np.array([4.0, 6.0][:nworld], dtype=np.float32)
    jaref = np.zeros(ctx.Jaref.shape, dtype=np.float32)
    jaref[:, 0] = -targets
    jaref[:, 1] = -1.0
    ctx.Jaref.assign(jaref)
    ctx.search_dot.fill_(1.0)
    ctx.done.fill_(False)
    ctx.search_unchanged.fill_(False)

    solver._linesearch(m, d, ctx)

    np.testing.assert_allclose(d.qacc.numpy()[:, 0], targets, rtol=1e-6)

  def test_linesearch_iterations_overflow(self):
    """Linesearch records overflow when iteration limit reached without convergence."""
    _, _, m, d = test_data.fixture(
      "constraints.xml",
      overrides={
        "opt.cone": ConeType.PYRAMIDAL,
        "opt.jacobian": mujoco.mjtJacobian.mjJAC_DENSE,
        "opt.iterations": 0,
        "opt.ls_iterations": 0,
      },
    )
    ctx = solver._create_solver_context(m, d)

    ctx.inertia_scale.fill_(1.0 / (1.0e9 * m.nv))
    d.ne = wp.array([1], dtype=int)
    d.nf = wp.array([0], dtype=int)
    d.nefc = wp.array([4], dtype=int)
    d.nacon = wp.array([0], dtype=int)
    d.M.zero_()
    d.qacc.zero_()
    d.efc.Ma.zero_()
    d.qfrc_smooth.zero_()

    efc_j = np.zeros(d.efc.J.shape, dtype=np.float32)
    efc_j[0, :4, 0] = [1.0, -1.0, -1.0, 1.0]
    d.efc.J.assign(efc_j)

    efc_d = np.zeros(d.efc.D.shape, dtype=np.float32)
    efc_d[0, :4] = [0.0030866014, 1.7318993, 4555.986, 0.14425136]
    d.efc.D.assign(efc_d)
    d.efc.frictionloss.zero_()

    search = np.zeros(ctx.search.shape, dtype=np.float32)
    search[0, 0] = 1.0
    ctx.search.assign(search)
    jaref = np.zeros(ctx.Jaref.shape, dtype=np.float32)
    jaref[0, :4] = [-4.634305, 1.5213286, 0.03916324, 1.388601]
    ctx.Jaref.assign(jaref)
    ctx.search_dot.fill_(1.0)
    ctx.done.fill_(False)
    ctx.search_unchanged.fill_(False)

    solver._linesearch(m, d, ctx)

    self.assertTrue(d.overflow.numpy()[0] & types.OverflowType.LS_ITERATIONS)

  @parameterized.parameters(
    (ConeType.PYRAMIDAL, SolverType.CG, 10, 5, mujoco.mjtJacobian.mjJAC_DENSE),
    (ConeType.ELLIPTIC, SolverType.CG, 10, 5, mujoco.mjtJacobian.mjJAC_DENSE),
    (ConeType.PYRAMIDAL, SolverType.CG, 10, 5, mujoco.mjtJacobian.mjJAC_SPARSE),
    (ConeType.ELLIPTIC, SolverType.CG, 10, 5, mujoco.mjtJacobian.mjJAC_SPARSE),
    (ConeType.PYRAMIDAL, SolverType.NEWTON, 5, 10, mujoco.mjtJacobian.mjJAC_DENSE),
    (ConeType.ELLIPTIC, SolverType.NEWTON, 5, 10, mujoco.mjtJacobian.mjJAC_DENSE),
    (ConeType.PYRAMIDAL, SolverType.NEWTON, 5, 10, mujoco.mjtJacobian.mjJAC_SPARSE),
    (ConeType.ELLIPTIC, SolverType.NEWTON, 5, 10, mujoco.mjtJacobian.mjJAC_SPARSE),
  )
  def test_solve(self, cone, solver_, iterations, ls_iterations, jacobian):
    """Tests solve."""
    for keyframe in range(3):
      mjm, mjd, m, d = test_data.fixture(
        "constraints.xml",
        keyframe=keyframe,
        overrides={
          "opt.jacobian": jacobian,
          "opt.cone": cone,
          "opt.solver": solver_,
          "opt.iterations": iterations,
          "opt.ls_iterations": ls_iterations,
        },
      )

      mujoco.mj_forward(mjm, mjd)

      d.qacc.fill_(wp.inf)
      d.qfrc_constraint.fill_(wp.inf)
      d.efc.force.fill_(wp.inf)

      if solver_ == mujoco.mjtSolver.mjSOL_CG:
        mjw.factor_m(m, d)
      mjw.solve(m, d)

      def cost(qacc):
        jaref = np.zeros(mjd.nefc, dtype=float)
        cost = np.zeros(1)
        mujoco.mj_mulJacVec(mjm, mjd, jaref, qacc)
        mujoco.mj_constraintUpdate(mjm, mjd, jaref - mjd.efc_aref, cost, 0)
        return cost

      mj_cost = cost(mjd.qacc)
      mjwarp_cost = cost(d.qacc.numpy()[0])
      self.assertLessEqual(mjwarp_cost, mj_cost * 1.025)

      if m.opt.solver == mujoco.mjtSolver.mjSOL_NEWTON:
        _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")
        _assert_eq(d.qfrc_constraint.numpy()[0], mjd.qfrc_constraint, "qfrc_constraint")
        _assert_eq(d.efc.force.numpy()[0, : mjd.nefc], mjd.efc_force, "efc_force")

  @parameterized.named_parameters(
    ("max3", (3,)),
    ("max4_mixed", (3, 4)),
    ("max6_mixed", (3, 4, 6)),
  )
  def test_solve_elliptic_sparse_diagonal_inertia(self, condims):
    """Fused sparse cone blocks match the reference Hessian and solve."""
    n = 12  # 72 dofs -> sparse path
    bodies = "".join(
      f'<body pos="{(i % 4) * 0.25 - 0.4:.3f} {(i // 4) * 0.25 - 0.3:.3f} 0.020">'
      f'<freejoint/><geom type="box" size="0.04 0.05 0.03" mass="0.5" condim="{condims[i % len(condims)]}"/></body>'
      for i in range(n)
    )
    xml = f"""
    <mujoco>
      <option cone="elliptic" solver="Newton" jacobian="sparse" iterations="20" ls_iterations="20" integrator="implicitfast"/>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 .1" friction="1 0.01 0.001" condim="1"/>
        {bodies}
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, _ = test_data.fixture(xml=xml)
    self.assertTrue(m.is_sparse)

    mjd.qvel[0::6] = 1.5  # slide -> cone middle zone
    mujoco.mj_forward(mjm, mjd)
    self.assertGreater(mjd.nefc, 0)
    self.assertEqual(set(mjd.contact.dim[: mjd.ncon]), set(condims))

    d = mjw.put_data(mjm, mjd)
    ctx = solver._create_solver_context(m, d)
    solver.init_context(m, d, ctx, grad=True)
    fused_h = ctx.h.numpy().copy()

    ctx.done.fill_(False)
    wp.launch(
      solver._update_gradient_init_h_sparse(False),
      dim=(d.nworld, m.nv_pad, solver._INIT_H_LANES),
      inputs=[m.nv, m.M_elemid, d.M, d.cdof_dof, ctx.done],
      outputs=[ctx.h],
    )
    jtdaj_kernel = solver._JTDACJ_sparse(False, ConeType.PYRAMIDAL, 3, m.block_dim.update_gradient_JTDAJ_sparse)
    groups_per_world = solver._jtdaj_groups_per_world(d.nworld, d.njmax, jtdaj_kernel)
    wp.launch(
      jtdaj_kernel,
      dim=(d.nworld, groups_per_world, solver._JTDAJ_THREADS_PER_GROUP),
      inputs=[
        m.opt.impratio_invsqrt,
        d.contact.friction,
        d.contact.dim,
        d.efc.id,
        d.efc.jtdaj_adr,
        d.efc.jtdaj_nrow,
        d.efc.jtdaj_nblock,
        d.efc.J_rownnz,
        d.efc.J_rowadr,
        d.efc.J_colind,
        d.efc.J,
        d.efc.D,
        d.efc.state,
        d.dof_cdof,
        ctx.Jaref,
        ctx.done,
        groups_per_world,
      ],
      outputs=[ctx.h],
      block_dim=m.block_dim.update_gradient_JTDAJ_sparse,
    )
    reference_h = ctx.h.numpy()[:, : m.nv, : m.nv] + _elliptic_sparse_hessian_reference(m, d, ctx)
    np.testing.assert_allclose(fused_h[:, : m.nv, : m.nv], reference_h, rtol=1e-5, atol=1e-6)

    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    d.efc.force.fill_(wp.inf)
    mjw.solve(m, d)

    qacc = d.qacc.numpy()[0]
    self.assertTrue(np.all(np.isfinite(qacc)), "Newton solve produced non-finite qacc")
    _assert_eq(qacc, mjd.qacc, "qacc")

  @absltest.skipIf(not wp.get_device().is_cuda, "CUDA occupancy queries are not used on CPU")
  @parameterized.parameters(
    (True, ConeType.ELLIPTIC, 6, 32),
    (False, ConeType.PYRAMIDAL, 3, 128),
  )
  def test_jtdaj_occupancy_reuses_launch_module(self, compact, cone, max_condim, block_dim):
    """The occupancy query and JTDAJ launch must share one compiled module."""
    device = wp.get_device()

    kernel = solver._JTDACJ_sparse(compact, cone, max_condim, block_dim)
    solver._jtdaj_groups_per_world(1, 100, kernel)
    self.assertIn((device.context, block_dim), kernel.module.execs)
    occupancy_module = kernel.module.load(device)
    launch_module = kernel.module.load(device, block_dim=block_dim)
    self.assertIs(occupancy_module, launch_module)
    self.assertEqual(len(kernel.module.execs), 1)

    inc_kernel = solver._update_gradient_h_incremental_sparse(compact)
    solver._jtdaj_groups_per_world(1, 100, inc_kernel)
    occupancy_inc_module = inc_kernel.module.load(device)
    launch_inc_module = inc_kernel.module.load(device, block_dim=inc_kernel.module.options["block_dim"])
    self.assertIs(occupancy_inc_module, launch_inc_module)
    self.assertEqual(len(inc_kernel.module.execs), 1)

  def test_cg_tiled_kernels_are_unique(self):
    """Ensure CG tiled kernels with custom block_dim do not share solver.py's module."""
    shared_module = solver._solve_init_efc.module
    self.assertNotEqual(solver._solve_init_search_cg_tiled.module, shared_module)
    for tree_masked in (False, True):
      self.assertNotEqual(solver._update_gradient_grad_tiled(tree_masked).module, shared_module)
    self.assertNotEqual(solver._solve_search_update_cg_tiled.module, shared_module)

  @parameterized.parameters(False, True)
  def test_elliptic_dense_hessian(self, single_block):
    """Structured dense cone contraction matches the reference Hessian.

    `single_block` is the deterministic layout: one thread per Hessian element sums all contacts.
    """
    condims = (3, 4, 6)
    bodies = "".join(
      f'<body pos="{i * 0.25 - 0.25:.3f} 0 0.020">'
      f'<freejoint/><geom type="box" size="0.04 0.05 0.03" mass="0.5" condim="{condim}"/></body>'
      for i, condim in enumerate(condims)
    )
    xml = f"""
    <mujoco>
      <option cone="elliptic" solver="Newton" jacobian="dense" iterations="20" ls_iterations="20"/>
      <worldbody>
        <geom type="plane" size="5 5 .1" friction="1 0.01 0.001" condim="1"/>
        {bodies}
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, _ = test_data.fixture(xml=xml)
    self.assertFalse(m.is_sparse)

    mjd.qvel[0::6] = 1.5
    mujoco.mj_forward(mjm, mjd)
    self.assertEqual(set(mjd.contact.dim[: mjd.ncon]), set(condims))

    d = mjw.put_data(mjm, mjd)
    ctx = solver._create_solver_context(m, d)
    solver.init_context(m, d, ctx, grad=True)
    ctx.h.zero_()
    ctx.done.fill_(False)

    if wp.get_device().is_cuda and not single_block:
      dim_block = (wp.get_device().sm_count * 6 * 256 + m.dof_tri_row.size - 1) // m.dof_tri_row.size
      nblocks_perblock = (d.naconmax + dim_block - 1) // dim_block
    else:
      dim_block = 1
      nblocks_perblock = d.naconmax
    wp.launch(
      solver._update_gradient_JTCJ_dense(single_block),
      dim=(dim_block, m.dof_tri_row.size),
      inputs=[
        m.opt.impratio_invsqrt,
        m.dof_tri_row,
        m.dof_tri_col,
        d.contact.dist,
        d.contact.includemargin,
        d.contact.friction,
        d.contact.dim,
        d.contact.efc_address,
        d.contact.worldid,
        d.efc.J,
        d.efc.D,
        d.efc.state,
        d.naconmax,
        d.nacon,
        ctx.Jaref,
        ctx.done,
        nblocks_perblock,
        dim_block,
      ],
      outputs=[ctx.h],
    )

    np.testing.assert_allclose(
      ctx.h.numpy()[:, : m.nv, : m.nv],
      _elliptic_dense_hessian_reference(m, d, ctx),
      rtol=1e-5,
      atol=1e-6,
    )

  @parameterized.parameters("dense", "sparse")
  def test_elliptic_hessian_scale_invariance(self, jacobian):
    """Cone curvature is degree-0 homogeneous: scaling Jaref leaves Hessian unchanged."""
    mjm, mjd, m, _ = test_data.fixture(
      xml=f"""
      <mujoco>
        <option cone="elliptic" solver="Newton" jacobian="{jacobian}"/>
        <worldbody>
          <geom type="plane" size="1 1 .1" friction="1 0.01 0.001"/>
          <body pos="0 0 0.02"><freejoint/><geom type="box" size="0.04 0.05 0.03" mass="0.5"/></body>
        </worldbody>
      </mujoco>
      """
    )
    mjd.qvel[0] = 1.5
    mujoco.mj_forward(mjm, mjd)

    d = mjw.put_data(mjm, mjd)
    ctx = solver._create_solver_context(m, d)
    solver.init_context(m, d, ctx, grad=True)
    jaref = ctx.Jaref.numpy().copy()

    def _get_h(scale):
      ctx.Jaref = wp.array(jaref * scale, dtype=float, device=ctx.Jaref.device)
      solver._update_gradient(m, d, ctx)
      return ctx.h.numpy()[:, : m.nv, : m.nv].copy()

    np.testing.assert_allclose(_get_h(1e-8), _get_h(1.0), rtol=1e-5, atol=1e-6)

  @parameterized.parameters(
    (ConeType.PYRAMIDAL, SolverType.CG, 25, 5),
    (ConeType.PYRAMIDAL, SolverType.NEWTON, 2, 4),
  )
  def test_solve_batch(self, cone, solver_, iterations, ls_iterations):
    """Tests solve (batch)."""
    mjm0, mjd0, _, _ = test_data.fixture(
      "humanoid/humanoid.xml",
      keyframe=0,
      overrides={"opt.cone": cone, "opt.solver": solver_, "opt.iterations": iterations, "opt.ls_iterations": ls_iterations},
    )
    qacc_warmstart0 = mjd0.qacc_warmstart.copy()
    mujoco.mj_forward(mjm0, mjd0)
    mjd0.qacc_warmstart = qacc_warmstart0

    mjm1, mjd1, _, _ = test_data.fixture(
      "humanoid/humanoid.xml",
      keyframe=2,
      overrides={"opt.cone": cone, "opt.solver": solver_, "opt.iterations": iterations, "opt.ls_iterations": ls_iterations},
    )
    qacc_warmstart1 = mjd1.qacc_warmstart.copy()
    mujoco.mj_forward(mjm1, mjd1)
    mjd1.qacc_warmstart = qacc_warmstart1

    mjm2, mjd2, _, _ = test_data.fixture(
      "humanoid/humanoid.xml",
      keyframe=1,
      overrides={"opt.cone": cone, "opt.solver": solver_, "opt.iterations": iterations, "opt.ls_iterations": ls_iterations},
    )
    qacc_warmstart2 = mjd2.qacc_warmstart.copy()
    mujoco.mj_forward(mjm2, mjd2)
    mjd2.qacc_warmstart = qacc_warmstart2

    nefc_active = mjd0.nefc + mjd1.nefc + mjd2.nefc
    ne_active = mjd0.ne + mjd1.ne + mjd2.ne

    mjm, mjd, m, _ = test_data.fixture(
      "humanoid/humanoid.xml",
      overrides={"opt.cone": cone, "opt.solver": solver_, "opt.iterations": iterations, "opt.ls_iterations": ls_iterations},
    )
    d = mjw.put_data(mjm, mjd, nworld=3, njmax=2 * nefc_active)

    d.nefc = wp.array([nefc_active, nefc_active, nefc_active], dtype=wp.int32, ndim=1)
    d.ne = wp.array([ne_active, ne_active, ne_active], dtype=wp.int32, ndim=1)

    qacc_warmstart = np.vstack(
      [
        np.expand_dims(qacc_warmstart0, axis=0),
        np.expand_dims(qacc_warmstart1, axis=0),
        np.expand_dims(qacc_warmstart2, axis=0),
      ]
    )

    def _csr_M(mjmw, mjdw):
      return np.asarray(mjdw.M, dtype=np.float32)

    M = np.stack([_csr_M(mjm0, mjd0), _csr_M(mjm1, mjd1), _csr_M(mjm2, mjd2)])
    qacc_smooth = np.vstack(
      [
        np.expand_dims(mjd0.qacc_smooth, axis=0),
        np.expand_dims(mjd1.qacc_smooth, axis=0),
        np.expand_dims(mjd2.qacc_smooth, axis=0),
      ]
    )
    qfrc_smooth = np.vstack(
      [
        np.expand_dims(mjd0.qfrc_smooth, axis=0),
        np.expand_dims(mjd1.qfrc_smooth, axis=0),
        np.expand_dims(mjd2.qfrc_smooth, axis=0),
      ]
    )

    # Reshape the Jacobians
    efc_J0 = mjd0.efc_J.reshape((mjd0.nefc, mjm0.nv))
    efc_J1 = mjd1.efc_J.reshape((mjd1.nefc, mjm1.nv))
    efc_J2 = mjd2.efc_J.reshape((mjd2.nefc, mjm2.nv))

    if m.is_sparse:
      nv = m.nv
      njmax = d.njmax
      J_rownnz = np.zeros((3, njmax), dtype=np.int32)
      J_rowadr = np.zeros((3, njmax), dtype=np.int32)
      J_colind = np.zeros((3, 1, njmax * nv), dtype=np.int32)
      J_vals = np.zeros((3, 1, njmax * nv), dtype=np.float32)

      for w, efc_Jw, nefc_w in [(0, efc_J0, mjd0.nefc), (1, efc_J1, mjd1.nefc), (2, efc_J2, mjd2.nefc)]:
        offset = 0
        for i in range(nefc_w):
          cols = np.nonzero(efc_Jw[i])[0]
          J_rowadr[w, i] = offset
          J_rownnz[w, i] = len(cols)
          J_colind[w, 0, offset : offset + len(cols)] = cols
          J_vals[w, 0, offset : offset + len(cols)] = efc_Jw[i, cols]
          offset += len(cols)

      d.efc.J = wp.from_numpy(J_vals, dtype=wp.float32)
      d.efc.J_rownnz = wp.from_numpy(J_rownnz, dtype=wp.int32)
      d.efc.J_rowadr = wp.from_numpy(J_rowadr, dtype=wp.int32)
      d.efc.J_colind = wp.from_numpy(J_colind, dtype=wp.int32)
    else:
      efc_J_fill = np.zeros((3, d.njmax_pad, m.nv_pad))
      efc_J_fill[0, : mjd0.nefc, : mjm0.nv] = efc_J0
      efc_J_fill[1, : mjd1.nefc, : mjm1.nv] = efc_J1
      efc_J_fill[2, : mjd2.nefc, : mjm2.nv] = efc_J2
      d.efc.J = wp.from_numpy(efc_J_fill, dtype=wp.float32)

    # Similarly for D and aref values
    efc_D0 = mjd0.efc_D[: mjd0.nefc]
    efc_D1 = mjd1.efc_D[: mjd1.nefc]
    efc_D2 = mjd2.efc_D[: mjd2.nefc]

    efc_D_fill = np.zeros((3, d.njmax))
    efc_D_fill[0, : mjd0.nefc] = efc_D0
    efc_D_fill[1, : mjd1.nefc] = efc_D1
    efc_D_fill[2, : mjd2.nefc] = efc_D2

    efc_aref0 = mjd0.efc_aref[: mjd0.nefc]
    efc_aref1 = mjd1.efc_aref[: mjd1.nefc]
    efc_aref2 = mjd2.efc_aref[: mjd2.nefc]

    efc_aref_fill = np.zeros((3, d.njmax))
    efc_aref_fill[0, : mjd0.nefc] = efc_aref0
    efc_aref_fill[1, : mjd1.nefc] = efc_aref1
    efc_aref_fill[2, : mjd2.nefc] = efc_aref2

    d.qacc_warmstart = wp.from_numpy(qacc_warmstart, dtype=wp.float32)
    d.M = wp.from_numpy(M, dtype=wp.float32)
    d.qacc_smooth = wp.from_numpy(qacc_smooth, dtype=wp.float32)
    d.qfrc_smooth = wp.from_numpy(qfrc_smooth, dtype=wp.float32)
    d.efc.D = wp.from_numpy(efc_D_fill, dtype=wp.float32)
    d.efc.aref = wp.from_numpy(efc_aref_fill, dtype=wp.float32)

    if solver_ == SolverType.CG:
      m0 = mjw.put_model(mjm0)
      d0 = mjw.put_data(mjm0, mjd0)
      mjw.factor_m(m0, d0)
      qLD0 = d0.qLD.numpy()

      m1 = mjw.put_model(mjm1)
      d1 = mjw.put_data(mjm1, mjd1)
      mjw.factor_m(m1, d1)
      qLD1 = d1.qLD.numpy()

      m2 = mjw.put_model(mjm2)
      d2 = mjw.put_data(mjm2, mjd2)
      mjw.factor_m(m2, d2)
      qLD2 = d2.qLD.numpy()

      qLD = np.vstack([qLD0, qLD1, qLD2])
      d.qLD = wp.from_numpy(qLD, dtype=wp.float32)

    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    d.efc.force.fill_(wp.inf)
    solver.solve(m, d)

    def cost(m, d, qacc):
      jaref = np.zeros(d.nefc, dtype=float)
      cost = np.zeros(1)
      mujoco.mj_mulJacVec(m, d, jaref, qacc)
      mujoco.mj_constraintUpdate(m, d, jaref - d.efc_aref, cost, 0)
      return cost

    mj_cost0 = cost(mjm0, mjd0, mjd0.qacc)
    mjwarp_cost0 = cost(mjm0, mjd0, d.qacc.numpy()[0])
    self.assertLessEqual(mjwarp_cost0, mj_cost0 * 1.025)

    mj_cost1 = cost(mjm1, mjd1, mjd1.qacc)
    mjwarp_cost1 = cost(mjm1, mjd1, d.qacc.numpy()[1])
    self.assertLessEqual(mjwarp_cost1, mj_cost1 * 1.025)

    mj_cost2 = cost(mjm2, mjd2, mjd2.qacc)
    mjwarp_cost2 = cost(mjm2, mjd2, d.qacc.numpy()[2])
    self.assertLessEqual(mjwarp_cost2, mj_cost2 * 1.025)

    if m.opt.solver == SolverType.NEWTON:
      _assert_eq(d.qacc.numpy()[0], mjd0.qacc, "qacc0")
      _assert_eq(d.qacc.numpy()[1], mjd1.qacc, "qacc1")
      _assert_eq(d.qacc.numpy()[2], mjd2.qacc, "qacc2")

      _assert_eq(d.qfrc_constraint.numpy()[0], mjd0.qfrc_constraint, "qfrc_constraint0")
      _assert_eq(d.qfrc_constraint.numpy()[1], mjd1.qfrc_constraint, "qfrc_constraint1")
      _assert_eq(d.qfrc_constraint.numpy()[2], mjd2.qfrc_constraint, "qfrc_constraint2")

      # Get world 0 forces - equality constraints at start, inequality constraints later
      nieq0 = mjd0.nefc - mjd0.ne
      nieq1 = mjd1.nefc - mjd1.ne
      nieq2 = mjd2.nefc - mjd2.ne
      world0_eq_forces = d.efc.force.numpy()[0, : mjd0.ne]
      world0_ineq_forces = d.efc.force.numpy()[0, ne_active : ne_active + nieq0]
      world0_forces = np.concatenate([world0_eq_forces, world0_ineq_forces])
      _assert_eq(world0_forces, mjd0.efc_force, "efc_force0")

      # Get world 1 forces
      world1_eq_forces = d.efc.force.numpy()[1, : mjd1.ne]
      world1_ineq_forces = d.efc.force.numpy()[1, ne_active : ne_active + nieq1]
      world1_forces = np.concatenate([world1_eq_forces, world1_ineq_forces])
      _assert_eq(world1_forces, mjd1.efc_force, "efc_force1")

      # Get world 2 forces
      world2_eq_forces = d.efc.force.numpy()[2, : mjd2.ne]
      world2_ineq_forces = d.efc.force.numpy()[2, ne_active : ne_active + nieq2]
      world2_forces = np.concatenate([world2_eq_forces, world2_ineq_forces])
      _assert_eq(world2_forces, mjd2.efc_force, "efc_force2")

  @parameterized.product(
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
  )
  def test_frictionloss(self, jacobian):
    """Tests solver with frictionloss."""
    for keyframe in range(3):
      overrides = {"opt.jacobian": jacobian}
      _, mjd, m, d = test_data.fixture(
        "constraints.xml",
        keyframe=keyframe,
        overrides=overrides,
      )
      mjw.solve(m, d)

      _assert_eq(d.nf.numpy()[0], mjd.nf, "nf")
      _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")
      _assert_eq(d.qfrc_constraint.numpy()[0], mjd.qfrc_constraint, "qfrc_constraint")
      _assert_eq(d.efc.force.numpy()[0, : mjd.nefc], mjd.efc_force, "efc_force")

  @parameterized.product(
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC),
    condim=(3, 4, 6),
    jacobian=(
      mujoco.mjtJacobian.mjJAC_DENSE,
      mujoco.mjtJacobian.mjJAC_SPARSE,
    ),
    nworld=(1, 2),
  )
  def test_noslip(self, cone, condim, jacobian, nworld):
    """Tests noslip solver against MuJoCo."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option noslip_iterations="3" noslip_tolerance="0" impratio="3"
                gravity="3 0 -9.81"/>
        <worldbody>
          <geom type="plane" size="5 5 .1" condim="{condim}" friction="1 .05 .01"/>
          <body pos="0 0 .099">
            <freejoint/>
            <geom size=".1" condim="{condim}" friction="1 .05 .01"/>
          </body>
          <body pos="1 0 1">
            <joint axis="0 1 0" frictionloss=".5"/>
            <geom type="capsule" size=".05" fromto="0 0 0 .3 0 0"/>
          </body>
          <body pos="-1 0 1">
            <joint type="slide" frictionloss="2"/>
            <geom size=".05"/>
          </body>
        </worldbody>
        <keyframe>
          <key qvel="0 0 0 0 0 0 2 0"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      overrides={"opt.jacobian": jacobian, "opt.cone": cone},
      nworld=nworld,
    )
    mjds = _noslip_worlds(mjm, mjd, d, nworld, [0.3, -0.2, 0.0, 0.0, 0.0, 0.5, -1.0, 0.5])

    # main solver forces without noslip, used to check that noslip has an effect
    mjm_slip = _noslip_model(mjm, noslip_iterations=0)
    mjd_slip = mujoco.MjData(mjm_slip)
    mujoco.mj_resetDataKeyframe(mjm_slip, mjd_slip, 0)
    mujoco.mj_forward(mjm_slip, mjd_slip)

    self.assertGreater(np.abs(mjd.qacc - mjd_slip.qacc).max(), 1e-6)

    d.nefc.fill_(-1)
    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    d.efc.force.fill_(wp.inf)
    d.efc.Ma.fill_(wp.inf)
    d.efc.state.fill_(-1)
    mjw.forward(m, d)

    for worldid, mjd_world in enumerate(mjds):
      nefc = d.nefc.numpy()[worldid]
      self.assertEqual(nefc, mjd_world.nefc)
      _assert_eq(d.qacc.numpy()[worldid], mjd_world.qacc, f"qacc{worldid}", tol=_NOSLIP_TOLERANCE)
      _assert_eq(
        d.qfrc_constraint.numpy()[worldid],
        mjd_world.qfrc_constraint,
        f"qfrc_constraint{worldid}",
        tol=_NOSLIP_TOLERANCE,
      )
      _assert_eq(
        np.sort(d.efc.force.numpy()[worldid, :nefc]),
        np.sort(mjd_world.efc_force),
        f"efc_force{worldid}",
        tol=_NOSLIP_TOLERANCE,
      )
      _assert_eq(d.efc.Ma.numpy()[worldid], _mul_m(mjm, mjd_world, mjd_world.qacc), f"Ma{worldid}", tol=_NOSLIP_TOLERANCE)
      efc_state = _noslip_states(
        d.efc.type.numpy()[worldid, :nefc],
        d.efc.id.numpy()[worldid, :nefc],
        d.efc.force.numpy()[worldid, :nefc],
        d.efc.state.numpy()[worldid, :nefc],
        d.contact.friction.numpy(),
      )
      mjd_efc_state = _noslip_states(
        mjd_world.efc_type,
        mjd_world.efc_id,
        mjd_world.efc_force,
        mjd_world.efc_state,
        mjd_world.contact.friction,
      )
      np.testing.assert_array_equal(efc_state, mjd_efc_state)

    if nworld == 2:
      self.assertFalse(np.allclose(d.qacc.numpy()[0], d.qacc.numpy()[1]))

  @parameterized.product(
    condim=(3, 4, 6),
    jacobian=(
      mujoco.mjtJacobian.mjJAC_DENSE,
      mujoco.mjtJacobian.mjJAC_SPARSE,
    ),
    nworld=(1, 2),
  )
  def test_noslip_elliptic_singular(self, condim, jacobian, nworld):
    """Tests noslip solver with a singular elliptic friction block against MuJoCo."""
    # the sphere only translates in x and z: the frictional rows other than the x-tangent have
    # zero Jacobian, so their A diagonal is clamped to 1e-10 and the (scaled) friction block fails
    # the SPD check in the QCQP (det or Cholesky pivot < 1e-10), which returns a zero force
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option noslip_iterations="3" noslip_tolerance="0" impratio="3" cone="elliptic"
                gravity="3 0 -9.81"/>
        <worldbody>
          <geom type="plane" size="5 5 .1" condim="{condim}" friction="1 .05 .01"/>
          <body pos="0 0 .099">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide"/>
            <geom size=".1" condim="{condim}" friction="1 .05 .01"/>
          </body>
        </worldbody>
        <keyframe>
          <key qvel="1 0"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      overrides={"opt.jacobian": jacobian},
      nworld=nworld,
    )
    mjds = _noslip_worlds(mjm, mjd, d, nworld, [-0.5, 0.0])

    self.assertEqual(mjd.ncon, 1)
    self.assertEqual(mjd.nefc, condim)
    self.assertGreater(mjd.efc_force[0], 0.0)

    # check that the friction block of A = J M^-1 J' is singular
    if mujoco.mj_isSparse(mjm):
      efc_J = np.zeros((mjd.nefc, mjm.nv))
      mujoco.mju_sparse2dense(efc_J, mjd.efc_J, mjd.efc_J_rownnz, mjd.efc_J_rowadr, mjd.efc_J_colind)
    else:
      efc_J = mjd.efc_J.reshape((mjd.nefc, mjm.nv))
    minv_jt = np.zeros((mjd.nefc, mjm.nv))
    mujoco.mj_solveM(mjm, mjd, minv_jt, efc_J)
    afriction = (efc_J @ minv_jt.T)[1:, 1:]
    self.assertLess(np.abs(np.diag(afriction)).min(), 1e-10)

    d.nefc.fill_(-1)
    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    d.efc.force.fill_(wp.inf)
    d.efc.Ma.fill_(wp.inf)
    mjw.forward(m, d)

    for worldid, mjd_world in enumerate(mjds):
      nefc = d.nefc.numpy()[worldid]
      self.assertEqual(nefc, mjd_world.nefc)
      _assert_eq(d.qacc.numpy()[worldid], mjd_world.qacc, f"qacc{worldid}", tol=_NOSLIP_TOLERANCE)
      _assert_eq(
        d.qfrc_constraint.numpy()[worldid],
        mjd_world.qfrc_constraint,
        f"qfrc_constraint{worldid}",
        tol=_NOSLIP_TOLERANCE,
      )
      _assert_eq(d.efc.force.numpy()[worldid, :nefc], mjd_world.efc_force, f"efc_force{worldid}", tol=_NOSLIP_TOLERANCE)
      _assert_eq(d.efc.Ma.numpy()[worldid], _mul_m(mjm, mjd_world, mjd_world.qacc), f"Ma{worldid}", tol=_NOSLIP_TOLERANCE)

    if nworld == 2:
      self.assertFalse(np.allclose(d.efc.force.numpy()[0, :condim], d.efc.force.numpy()[1, :condim]))

  @parameterized.product(cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC), nworld=(1, 2))
  def test_noslip_converged(self, cone, nworld):
    """Tests noslip solver at convergence with redundant contacts (box on plane)."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option noslip_iterations="200" noslip_tolerance="0" impratio="3"/>
        <worldbody>
          <geom type="plane" size="5 5 .1" condim="4"/>
          <body pos="0 0 .099">
            <freejoint/>
            <geom type="box" size=".1 .1 .1" condim="4"/>
          </body>
        </worldbody>
        <keyframe>
          <key qvel=".5 .2 0 0 0 1"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      overrides={"opt.cone": cone},
      nworld=nworld,
    )
    mjds = _noslip_worlds(mjm, mjd, d, nworld, [-0.3, 0.2, 0.0, 0.0, 0.0, -0.5])

    d.nefc.fill_(-1)
    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    mjw.forward(m, d)

    # contact forces are not unique (4 contacts, 6 dofs), compare joint-space quantities, with
    # a looser tolerance for the slowly converging float32 Gauss-Seidel iterations
    for worldid, mjd_world in enumerate(mjds):
      self.assertEqual(d.nefc.numpy()[worldid], mjd_world.nefc)
      _assert_eq(d.qacc.numpy()[worldid], mjd_world.qacc, f"qacc{worldid}", tol=1e-2)
      _assert_eq(d.qfrc_constraint.numpy()[worldid], mjd_world.qfrc_constraint, f"qfrc_constraint{worldid}", tol=1e-2)

    if nworld == 2:
      self.assertFalse(np.allclose(d.qacc.numpy()[0], d.qacc.numpy()[1]))

  @parameterized.product(
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC),
    solver_=(SolverType.CG, SolverType.NEWTON),
    jacobian=(
      mujoco.mjtJacobian.mjJAC_DENSE,
      mujoco.mjtJacobian.mjJAC_SPARSE,
    ),
  )
  def test_noslip_step_batch(self, cone, solver_, jacobian):
    """Tests stepping with noslip for multiple worlds against MuJoCo."""
    nworld, nstep = 2, 20
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option noslip_iterations="3" noslip_tolerance="0" impratio="3"
                gravity="3 0 -9.81"/>
        <worldbody>
          <geom type="plane" size="5 5 .1" condim="6" friction="1 .05 .01"/>
          <body pos="0 0 .099">
            <freejoint/>
            <geom size=".1" condim="6" friction="1 .05 .01"/>
          </body>
          <body pos="1 0 1">
            <joint axis="0 1 0" frictionloss=".5"/>
            <geom type="capsule" size=".05" fromto="0 0 0 .3 0 0"/>
          </body>
          <body pos="-1 0 1">
            <joint type="slide" frictionloss="2"/>
            <geom size=".05"/>
          </body>
        </worldbody>
        <keyframe>
          <key qvel="0 0 0 0 0 0 2 0"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      overrides={
        "opt.jacobian": jacobian,
        "opt.cone": cone,
        "opt.solver": solver_,
        "opt.integrator": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
      },
      nworld=nworld,
    )

    # different initial velocity per world
    qvel = np.tile(mjd.qvel, (nworld, 1))
    qvel[1] *= 0.5
    d.qvel.assign(qvel)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    for _ in range(nstep):
      wp.capture_launch(capture.graph)

    for worldid in range(nworld):
      mjd_world = mujoco.MjData(mjm)
      mujoco.mj_resetDataKeyframe(mjm, mjd_world, 0)
      mjd_world.qvel[:] = qvel[worldid]
      mujoco.mj_step(mjm, mjd_world, nstep)

      _assert_eq(d.qpos.numpy()[worldid], mjd_world.qpos, f"qpos{worldid}", tol=_NOSLIP_TOLERANCE)
      _assert_eq(d.qvel.numpy()[worldid], mjd_world.qvel, f"qvel{worldid}", tol=_NOSLIP_TOLERANCE)

    self.assertFalse(np.allclose(d.qpos.numpy()[0], d.qpos.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_noslip_sleep(self, nworld):
    """Tests noslip solver with sleeping enabled against MuJoCo."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option noslip_iterations="3" noslip_tolerance="0" impratio="3" cone="elliptic"
                integrator="implicitfast">
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 .1" condim="6"/>
          <body pos="0 0 .099">
            <freejoint/>
            <geom size=".1" condim="6"/>
          </body>
          <body pos="1 0 .099">
            <freejoint/>
            <geom type="box" size=".1 .1 .1"/>
          </body>
        </worldbody>
        <keyframe>
          <key qvel="1 .5 0 0 0 3 0 0 0 0 0 0"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      nworld=nworld,
    )
    mjds = _noslip_worlds(mjm, mjd, d, nworld, [-0.5, 0.0, 0.0, 0.0, 0.0, -1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0])

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    nstep = 50
    for _ in range(nstep):
      wp.capture_launch(capture.graph)

    for worldid, mjd_world in enumerate(mjds):
      mujoco.mj_step(mjm, mjd_world, nstep)
      np.testing.assert_array_equal(d.tree_awake.numpy()[worldid], mjd_world.tree_awake)
      _assert_eq(d.qpos.numpy()[worldid], mjd_world.qpos, f"qpos{worldid}", tol=_NOSLIP_TOLERANCE)
      _assert_eq(d.qvel.numpy()[worldid], mjd_world.qvel, f"qvel{worldid}", tol=_NOSLIP_TOLERANCE)

    if nworld == 2:
      self.assertFalse(np.allclose(d.qpos.numpy()[0], d.qpos.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_noslip_tolerance(self, nworld):
    """Tests noslip solver early termination."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option noslip_iterations="50" noslip_tolerance="1e-4" impratio="3"
                gravity="3 0 -9.81"/>
        <worldbody>
          <geom type="plane" size="5 5 .1" friction="1 .05 .01"/>
          <body pos="0 0 .099">
            <freejoint/>
            <geom size=".1" friction="1 .05 .01"/>
          </body>
          <body pos="1 0 1">
            <joint axis="0 1 0" frictionloss=".5"/>
            <geom type="capsule" size=".05" fromto="0 0 0 .3 0 0"/>
          </body>
          <body pos="-1 0 1">
            <joint type="slide" frictionloss="2"/>
            <geom size=".05"/>
          </body>
        </worldbody>
        <keyframe>
          <key qvel="0 0 0 0 0 0 2 0"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      nworld=nworld,
    )
    mjds = _noslip_worlds(mjm, mjd, d, nworld, [0.3, -0.2, 0.0, 0.0, 0.0, 0.5, -1.0, 0.5])

    d.solver_niter.fill_(-1)
    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)

    mjm_slip = _noslip_model(mjm, noslip_iterations=0)
    mjd_slip = mujoco.MjData(mjm_slip)
    mujoco.mj_resetDataKeyframe(mjm_slip, mjd_slip, 0)
    mujoco.mj_forward(mjm_slip, mjd_slip)
    noslip_niter = mjd.solver_niter[0] - mjd_slip.solver_niter[0]
    self.assertLess(noslip_niter, 50)

    for worldid, mjd_world in enumerate(mjds):
      self.assertEqual(d.solver_niter.numpy()[worldid], mjd_world.solver_niter[0])
      _assert_eq(d.qacc.numpy()[worldid], mjd_world.qacc, f"qacc{worldid}", tol=_NOSLIP_TOLERANCE)

    if nworld == 2:
      self.assertFalse(np.allclose(d.qacc.numpy()[0], d.qacc.numpy()[1]))

  @parameterized.parameters(2, 3, 4, 5)
  def test_qcqp(self, n):
    """Tests the QCQP solvers against a reference implementation of mju_QCQP."""
    rng = np.random.default_rng(n)
    A, b, d, r = [], [], [], []
    expected = []
    for case in range(8):
      An = rng.normal(size=(n, n))
      An = An @ An.T + 0.1 * np.eye(n)
      bn = rng.normal(size=n)
      dn = rng.uniform(0.5, 1.5, size=n)
      xn = -np.linalg.solve(An, bn)
      rn = np.linalg.norm(xn / dn)
      if case == 0:
        # singular: fails the SPD check
        An = np.zeros((n, n))
        An[0, 0] = 1.0
      elif case % 2:
        # unconstrained minimum outside of the constraint set
        rn *= 0.3
      else:
        # unconstrained minimum inside of the constraint set
        rn *= 2.0

      A.append(np.pad(An, (0, 5 - n)))
      b.append(np.pad(bn, (0, 5 - n)))
      d.append(np.pad(dn, (0, 5 - n)))
      r.append(rn)
      expected.append(_qcqp_reference(An, bn, dn, rn))

    ncase = len(expected)
    A_in = wp.array(np.array(A), dtype=types.mat55)
    b_in = wp.array(np.array(b), dtype=types.vec5)
    d_in = wp.array(np.array(d), dtype=types.vec5)
    r_in = wp.array(np.array(r), dtype=float)
    res_out = [wp.zeros(ncase, dtype=types.vec5) for _ in range(3)]
    active_out = [wp.full(ncase, -1, dtype=int) for _ in range(3)]
    wp.launch(
      _qcqp_kernel,
      dim=ncase,
      inputs=[n, A_in, b_in, d_in, r_in],
      outputs=[res_out[0], active_out[0], res_out[1], active_out[1], res_out[2], active_out[2]],
    )

    # mju_QCQP2 for n = 2, mju_QCQP3 for n = 3, mju_QCQP for all n
    outputs = [(res_out[2], active_out[2])]
    if n == 2:
      outputs.append((res_out[0], active_out[0]))
    if n == 3:
      outputs.append((res_out[1], active_out[1]))

    for res, active in outputs:
      res = res.numpy()
      active = active.numpy()
      for case, (res_expected, active_expected) in enumerate(expected):
        self.assertEqual(active[case], int(active_expected), f"active{case}")
        _assert_eq(res[case, :n], res_expected, f"res{case}", tol=1e-3)
        np.testing.assert_array_equal(res[case, n:], 0.0)

        if case == 0:
          np.testing.assert_array_equal(res[case], 0.0)
        elif case % 2:
          # solution on the constraint boundary
          self.assertTrue(active[case])
          _assert_eq(np.linalg.norm(res[case, :n] / d[case][:n]), r[case], f"norm{case}", tol=1e-3)
        else:
          self.assertFalse(active[case])

  def test_incremental_vs_full_hessian(self):
    """Tests that incremental Hessian updates produce same result as full recomputation."""
    total_any_changes = False
    for keyframe in range(3):
      mjm, mjd, m, d = test_data.fixture(
        "humanoid/humanoid.xml",
        keyframe=keyframe,
        overrides={
          "opt.cone": ConeType.PYRAMIDAL,
          "opt.solver": SolverType.NEWTON,
          "opt.iterations": 5,
          "opt.ls_iterations": 10,
        },
      )

      def _run_solver(d, update_fn, track=False):
        """Run solver iterations with a given gradient update function."""
        d.qacc.zero_()
        d.qfrc_constraint.zero_()
        d.efc.force.zero_()
        ctx = solver._create_solver_context(m, d)
        solver.init_context(m, d, ctx, grad=True)
        any_changes = False
        ctx.search_unchanged.fill_(False)
        for _ in range(m.opt.iterations):
          solver._linesearch(m, d, ctx)
          if track:
            ctx.quad_changed_count.zero_()
          solver._update_constraint(m, d, ctx, track_changes=track)
          if track:
            wp.synchronize()
            if np.any(ctx.quad_changed_count.numpy() > 0):
              any_changes = True
          update_fn(m, d, ctx)
        return d.qacc.numpy().copy(), any_changes

      qacc_full, _ = _run_solver(mjw.put_data(mjm, mjd), solver._update_gradient)
      qacc_inc, any_changes = _run_solver(mjw.put_data(mjm, mjd), solver._update_gradient_incremental, track=True)
      total_any_changes = total_any_changes or any_changes

      _assert_eq(qacc_inc, qacc_full, f"qacc keyframe={keyframe}")

    self.assertTrue(total_any_changes, "no state changes detected across any keyframe")

  def test_qfrc_constraint_early_convergence(self):
    """Sparse qfrc_constraint must survive for a world that converges before the batch.

    The sparse solve clears qfrc_constraint each iteration and only rewrites
    unconverged worlds; a world that converges early must keep its value rather
    than be zeroed by a later iteration's clear. Uses CG, which has no post-solve
    recovery. World 0 rests on the floor (converges immediately, contacts active);
    world 1 is kicked so it takes several more iterations.
    """
    xml = """
    <mujoco>
      <option jacobian="sparse" solver="CG" iterations="20" ls_iterations="10"/>
      <worldbody>
        <geom name="floor" type="plane" size="10 10 .1"/>
        <body pos="0 0 .05"><freejoint/><geom type="sphere" size=".05"/></body>
        <body pos=".3 0 .05"><freejoint/><geom type="sphere" size=".05"/></body>
        <body pos=".6 0 .05"><freejoint/><geom type="sphere" size=".05"/></body>
        <body pos=".9 0 .05"><freejoint/><geom type="sphere" size=".05"/></body>
      </worldbody>
    </mujoco>
    """
    mjm = mujoco.MjModel.from_xml_string(xml)
    mjd = mujoco.MjData(mjm)
    for _ in range(200):  # settle onto the floor: active contacts, warmstart near solution
      mujoco.mj_step(mjm, mjd)
    mujoco.mj_forward(mjm, mjd)
    mjd.qacc_warmstart = mjd.qacc

    m = mjw.put_model(mjm)
    self.assertTrue(m.is_sparse)
    d = mjw.put_data(mjm, mjd, nworld=2)

    qvel = d.qvel.numpy()
    qvel[1] += 5.0  # kick world 1 only
    d.qvel = wp.array(qvel, dtype=float)

    mjw.step(m, d)

    nefc = d.nefc.numpy()
    efc_force = d.efc.force.numpy()
    niter = d.solver_niter.numpy()
    qfrc = np.abs(d.qfrc_constraint.numpy()).sum(axis=1)

    # Precondition: both worlds have active constraint forces and converge at
    # different iteration counts (world 0 early), the setup that triggers the bug.
    for w in range(2):
      self.assertGreater(np.abs(efc_force[w, : nefc[w]]).sum(), 0.0, f"world {w} has no constraint force")
    self.assertLess(niter[0], niter[1], "worlds did not converge at staggered iterations")

    self.assertGreater(qfrc[0], 0.0, "early-converged world was zeroed")
    self.assertGreater(qfrc[1], 0.0)

  @parameterized.product(
    solver_=(mujoco.mjtSolver.mjSOL_CG, mujoco.mjtSolver.mjSOL_NEWTON),
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
  )
  def test_free_tree_starts_at_qacc_smooth(self, solver_, jacobian):
    """Trees that no active row touches start the solve at qacc_smooth, not the warmstart."""
    xml = """
    <mujoco>
      <worldbody>
        <geom type="plane" size="10 10 .1"/>
        <body pos="0 0 .049"><freejoint/><geom type="sphere" size=".05"/></body>
        <body pos="1 0 1"><freejoint/><geom type="box" size=".05 .1 .2"/></body>
      </worldbody>
    </mujoco>
    """
    mjm = mujoco.MjModel.from_xml_string(xml)
    mjm.opt.solver = solver_
    mjm.opt.jacobian = jacobian
    mjd = mujoco.MjData(mjm)
    mjd.qvel[9:12] = (1.0, 2.0, 3.0)  # spin the airborne box: gyroscopic bias in qacc_smooth
    mujoco.mj_forward(mjm, mjd)
    mjd.qacc_warmstart[:] = 1.0  # far from the solution in both trees

    # One iteration from the bad warmstart: CG cannot converge the sphere (contact rows), but
    # the airborne box (no rows) already sits at its exact solution.
    mjm.opt.iterations = 1
    mjm.opt.ls_iterations = 1
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd)
    mjw.forward(m, d)

    self.assertGreater(d.nefc.numpy()[0], 0)
    qacc = d.qacc.numpy()[0]
    qacc_smooth = d.qacc_smooth.numpy()[0]
    np.testing.assert_allclose(qacc[6:], qacc_smooth[6:], rtol=1e-6, atol=1e-6)
    if solver_ == mujoco.mjtSolver.mjSOL_CG:
      self.assertGreater(np.abs(qacc[:6] - mjd.qacc[:6]).max(), 1e-3)

    # Converged, the solve matches MuJoCo.
    mjm.opt.iterations = 100
    mjm.opt.ls_iterations = 50
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd)
    mjw.forward(m, d)
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")

  @parameterized.parameters(mujoco.mjtSolver.mjSOL_CG, mujoco.mjtSolver.mjSOL_NEWTON)
  def test_discrete_warmstart_from_constraint_acceleration(self, solver_):
    """Discrete solves start at qacc_smooth + qacc_constraint, not at the previous qacc.

    A light FREE body hangs from a CONNECT at its COM; a site damper (h*c/I ~ 1e5) is the only
    thing acting on its twist. After the twist velocity changes, the previous qacc is far from the
    new solution, but the previous constraint acceleration (the CONNECT holding gravity) is not.
    """
    xml = """
    <mujoco>
      <option integrator="discrete" timestep="0.002"/>
      <worldbody>
        <site name="anchor" pos="0 0 1"/>
        <body name="collar" pos="0 0 1">
          <freejoint/>
          <geom type="capsule" size=".003 .01" mass="2e-4" contype="0" conaffinity="0"/>
          <site name="child"/>
        </body>
      </worldbody>
      <equality><connect body1="collar" body2="world" anchor="0 0 0"/></equality>
      <actuator>
        <general site="child" refsite="anchor" gear="0 0 0 0 0 1" biastype="affine" biasprm="0 -0.2 -0.025"/>
      </actuator>
    </mujoco>
    """
    mjm = mujoco.MjModel.from_xml_string(xml)
    mjm.opt.solver = solver_
    mjd = mujoco.MjData(mjm)
    for _ in range(50):
      mujoco.mj_step(mjm, mjd)
    self.assertGreater(np.abs(mjd.qfrc_constraint[:3]).max(), 1e-3)  # the CONNECT holds the weight

    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd)
    mjw.forward(m, d)  # converged: the previous step
    qacc_previous = d.qacc.numpy()[0].copy()
    qacc_constraint = d.qacc.numpy() - d.qacc_smooth.numpy()
    self.assertGreater(np.abs(qacc_constraint[0, :3]).max(), 1.0)  # the CONNECT holds the weight

    qvel = d.qvel.numpy()
    qvel[0, 5] = 1.0  # twist: the damper now dominates the solution
    d.qvel.assign(qvel)
    mjw.forward(m, d)  # converged; also builds qacc_smooth and the metric factor of this step
    converged = d.qacc.numpy()[0].copy()
    self.assertGreater(abs(converged[5] - qacc_previous[5]), 100.0)  # the previous qacc is far off

    # Solve the same step again without iterations from the previous step's constraint acceleration:
    # the start must already be the solution (the twist exactly; the CONNECT to rounding).
    d.qacc_constraint.assign(qacc_constraint)
    m.opt.iterations = 0
    mjw.solve(m, d)
    start = d.qacc.numpy()[0]
    np.testing.assert_allclose(start[3:], converged[3:], rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(start[:3], converged[:3], atol=1e-2)

  def test_discrete_idle_solve_holds_its_start(self):
    """A CG solve that did not iterate is held, not restarted from the smooth acceleration.

    A 1 kg slider rests on a dry-friction (frictionloss) row under a load 10x below it. CG stops
    on the scaled gradient, so the first steps iterate until the row's response is in qacc -
    qacc_smooth; the solve is then idle and its start is held. A restart from qacc_smooth alone
    would let the slider accelerate under the load, qvel growing by h*load/m per step (2e-8, 8e-7
    within 40 steps). The slider instead creeps to the quasi-static velocity at which the row's
    soft zone balances the load (1.1e-8) and stays there.
    """
    xml = """
    <mujoco>
      <option integrator="discrete" timestep="0.002" solver="CG"/>
      <worldbody>
        <body>
          <joint type="slide" axis="1 0 0" frictionloss="1e-4"/>
          <geom type="sphere" size="0.05" mass="1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    mjm = mujoco.MjModel.from_xml_string(xml)
    mjd = mujoco.MjData(mjm)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd)
    d.qfrc_applied.fill_(1e-5)

    qvel = []
    for _ in range(40):
      mjw.step(m, d)
      qvel.append(d.qvel.numpy()[0, 0])

    self.assertEqual(d.nefc.numpy()[0], 1)  # the friction row is active
    self.assertEqual(d.solver_niter.numpy()[0], 0)  # and the last solve is idle
    np.testing.assert_array_less(np.abs(qvel), 1e-7)  # far below the 8e-7 of a restart from qacc_smooth
    self.assertLess(abs(qvel[-1] - qvel[-11]), 1e-9)  # the creep has stopped growing

  @parameterized.product(friction_only=(True, False), previous_niter=(0, 3))
  def test_discrete_idle_hold_is_for_friction_only_worlds(self, friction_only, previous_niter):
    """Only an idle solve of dry-friction rows is held.

    Any other start is qacc_smooth + qacc_constraint.
    """
    equality = "" if friction_only else '<equality><joint joint1="a" joint2="b"/></equality>'
    xml = f"""
    <mujoco>
      <option integrator="discrete" timestep="0.002" solver="CG" iterations="0"/>
      <worldbody>
        <body>
          <joint name="a" type="slide" axis="1 0 0" frictionloss="1e-4"/>
          <geom type="sphere" size="0.05" mass="1"/>
        </body>
        <body pos="1 0 0">
          <joint name="b" type="slide" axis="1 0 0"/>
          <geom type="sphere" size="0.05" mass="1"/>
        </body>
      </worldbody>
      {equality}
    </mujoco>
    """
    mjm = mujoco.MjModel.from_xml_string(xml)
    mjd = mujoco.MjData(mjm)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd)
    d.qacc_warmstart.fill_(7.0)
    d.qacc_constraint.assign(np.array([[0.25, 0.0]], dtype=np.float32))  # the previous step's constraint accel
    d.solver_niter.fill_(previous_niter)

    mjw.forward(m, d)  # no iterations: qacc is the start

    self.assertEqual(d.nf.numpy()[0], 1)
    self.assertEqual(d.nefc.numpy()[0], 1 if friction_only else 2)
    held = friction_only and previous_niter == 0
    np.testing.assert_allclose(d.qacc.numpy()[0, 0], 7.0 if held else 0.25, rtol=1e-5)

  def test_discrete_idle_hold_follows_solver_niter_in_a_graph(self):
    """A captured solve reads solver_niter on the device: every replay holds or restarts."""
    if not wp.get_device().is_cuda:
      self.skipTest("CUDA graph capture needs a CUDA device")
    xml = """
    <mujoco>
      <option integrator="discrete" timestep="0.002" solver="CG" iterations="0"/>
      <worldbody>
        <body>
          <joint type="slide" axis="1 0 0" frictionloss="1e-4"/>
          <geom type="sphere" size="0.05" mass="1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    mjm = mujoco.MjModel.from_xml_string(xml)
    mjd = mujoco.MjData(mjm)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd)
    d.qacc_warmstart.fill_(7.0)
    d.qacc_constraint.fill_(0.25)

    mjw.forward(m, d)  # compile outside the capture
    with wp.ScopedCapture() as capture:  # recorded, not run
      mjw.forward(m, d)
    for niter, held in ((0, True), (3, False), (0, True), (3, False)):
      d.solver_niter.fill_(niter)  # the iteration count of the previous solve, set between replays
      wp.capture_launch(capture.graph)
      np.testing.assert_allclose(d.qacc.numpy()[0, 0], 7.0 if held else 0.25, rtol=1e-5)


def _hinge_chain(name: str, n: int, pos: str, axis: str) -> str:
  bodies = "".join(
    f'<body name="{name}{i}" pos="{pos if i == 0 else "0 0 -0.05"}"><joint type="hinge" axis="{axis}" damping="0.5" '
    'stiffness="50" armature="0.001"/><geom type="capsule" size="0.01 0.025" pos="0 0 -0.025" mass="0.2"/>'
    for i in range(n)
  )
  return bodies + "</body>" * n


# Trees: a 70-hinge chain (sparse LDL block) that reaches the floor only when hanging straight,
# a 10-hinge chain (tile block) and a free sphere, both airborne, and a free sphere on the floor.
_SKIP_TREES_XML = f"""
<mujoco>
  <option solver="CG" iterations="100" ls_iterations="50" integrator="implicitfast" jacobian="sparse" timestep="0.001"/>
  <worldbody>
    <geom type="plane" size="10 10 .1"/>
    {_hinge_chain("a", 70, "0 0 3.45", "1 0 0")}
    {_hinge_chain("b", 10, "1 0 2", "0 1 0")}
    <body pos="2 0 1"><freejoint/><geom size=".05" mass=".2"/></body>
    <body pos="3 0 .049"><freejoint/><geom size=".05" mass=".2"/></body>
  </worldbody>
</mujoco>
"""


class SkipUnconstrainedTreesTest(parameterized.TestCase):
  """opt.skip_unconstrained_trees: CG iterates only kinematic trees with constraint rows."""

  # Start angles of the long chain that keep it clear of the floor (no rows) for 300 steps.
  _CLEAR = np.linspace(0.9, 1.5, 16)

  def _setup(self, skip: bool, angles):
    mjm = mujoco.MjModel.from_xml_string(_SKIP_TREES_XML)
    mjd = mujoco.MjData(mjm)
    m = mjw.put_model(mjm)
    m.opt.skip_unconstrained_trees = skip
    d = mjw.put_data(mjm, mjd, nworld=len(angles), nconmax=64, njmax=512)
    qpos = d.qpos.numpy()
    qpos[:, 0] = angles
    qpos[:, 70] = 0.5  # swing the short chain
    d.qpos.assign(qpos)
    return mjm, m, d

  def _reference(self, mjm, hinge0: float):
    mjd = mujoco.MjData(mjm)
    mjd.qpos[0] = hinge0
    mjd.qpos[70] = 0.5
    mujoco.mj_forward(mjm, mjd)
    return mjd

  def test_default_off(self):
    m = mjw.put_model(mujoco.MjModel.from_xml_string(_SKIP_TREES_XML))
    self.assertFalse(m.opt.skip_unconstrained_trees)

  def test_unconstrained_chain_matches_mujoco(self):
    """The row-free chain's force and acceleration are as close to float64 MuJoCo C as stock CG."""
    mjm = mujoco.MjModel.from_xml_string(_SKIP_TREES_XML)
    refs = [self._reference(mjm, angle) for angle in self._CLEAR]
    self.assertEqual({ref.tree_island[0] for ref in refs}, {-1})  # an unconstrained island in MuJoCo C
    sel = mjm.dof_treeid == 0
    err = {}
    for skip in (False, True):
      _, m, d = self._setup(skip, self._CLEAR)
      mjw.forward(m, d)
      qacc, ma, qacc_smooth, qfrc_smooth = (a.numpy()[:, : mjm.nv] for a in (d.qacc, d.efc.Ma, d.qacc_smooth, d.qfrc_smooth))
      err[skip] = {"qacc": [], "Ma": [], "qacc_smooth": []}
      for w, ref in enumerate(refs):
        scale = np.abs(ref.qacc[sel]).max()
        force = (ref.qfrc_smooth + ref.qfrc_constraint)[sel]
        err[skip]["qacc"].append(np.abs(qacc[w, sel] - ref.qacc[sel]).max() / scale)
        err[skip]["qacc_smooth"].append(np.abs(qacc_smooth[w, sel] - ref.qacc[sel]).max() / scale)
        err[skip]["Ma"].append(np.abs(ma[w, sel] - force).max() / np.abs(force).max())
      if skip:
        # every tree without rows (both chains, the airborne sphere): the exact force qfrc_smooth
        free = np.array([ref.tree_island[mjm.dof_treeid] < 0 for ref in refs])
        np.testing.assert_array_equal(ma[free], qfrc_smooth[free])
    mean = {skip: {k: np.mean(v) for k, v in e.items()} for skip, e in err.items()}
    self.assertLessEqual(mean[True]["Ma"], mean[False]["Ma"])
    # qacc is not the integrator's input (Ma is). On CUDA, contact atomics scatter stock's own
    # mean by ~10 % run to run (3.2e-3..3.5e-3 measured), so qacc is held to stock's accuracy
    # within that noise.
    self.assertLessEqual(mean[True]["qacc"], 1.15 * mean[False]["qacc"])
    # the float32 sparse LDL start alone is far off; one refinement step recovers stock accuracy
    self.assertLess(mean[True]["qacc"], 0.5 * mean[True]["qacc_smooth"])

  def test_trajectory_matches_mujoco(self):
    """After 300 implicitfast steps the row-free chain is as close to MuJoCo C as with stock CG."""
    mjm = mujoco.MjModel.from_xml_string(_SKIP_TREES_XML)
    refs = [self._reference(mjm, angle) for angle in self._CLEAR]
    for ref in refs:
      for _ in range(300):
        mujoco.mj_step(mjm, ref)
    self.assertEqual({ref.tree_island[0] for ref in refs}, {-1})
    qadr = mjm.jnt_qposadr[mjm.dof_jntid[mjm.dof_treeid == 0]]

    def error(skip: bool, deterministic: bool) -> float:
      _, m, d = self._setup(skip, self._CLEAR)
      m.opt.deterministic = deterministic
      for _ in range(300):
        mjw.step(m, d)
      qpos = d.qpos.numpy()
      return np.mean([np.abs(qpos[w, qadr] - ref.qpos[qadr]).max() for w, ref in enumerate(refs)])

    # A deterministic run is one fixed float32 rounding of the trajectory, so a single stock run is
    # no envelope: on CUDA, deterministic stock is 4.3e-6 and skip 5.0e-6 while nondeterministic
    # stock scatters 5.4e-6..8.5e-6 run to run (skip 5.4e-6..7.0e-6). The skip error is held to the
    # worst of stock's deterministic run and three runs with contact-atomic scatter.
    stock = [error(False, True)] + [error(False, False) for _ in range(3)]
    self.assertLessEqual(error(True, True), max(stock))

  def test_constrained_trees_match_full_solve(self):
    """Trees with rows run the same CG; no world iterates more than with stock CG."""
    mjm = mujoco.MjModel.from_xml_string(_SKIP_TREES_XML)
    angles = [1.2, 0.0, 1.2, 0.0]  # odd worlds: the long chain hangs onto the floor
    refs = [self._reference(mjm, angle) for angle in angles]
    self.assertGreaterEqual(refs[1].tree_island[0], 0)
    self.assertGreaterEqual(refs[0].tree_island[3], 0)  # sphere on the floor
    out = {}
    for skip in (False, True):
      _, m, d = self._setup(skip, angles)
      mjw.forward(m, d)
      out[skip] = (d.qacc.numpy()[:, : mjm.nv], d.solver_niter.numpy())
    np.testing.assert_array_less(out[True][1], out[False][1] + 1)
    for w, ref in enumerate(refs):
      sel = ref.tree_island[mjm.dof_treeid] >= 0
      scale = np.abs(ref.qacc[sel]).max()
      err_on, err_off = (np.abs(out[skip][0][w, sel] - ref.qacc[sel]).max() / scale for skip in (True, False))
      self.assertLess(err_on, max(2.0 * err_off, 1e-3), f"world {w}")

  def test_graph_capture(self):
    """The masked solve captures into a CUDA graph and replays like eager steps."""
    if not wp.get_device().is_cuda:
      self.skipTest("CUDA graph capture needs a CUDA device")
    angles = [1.2, 0.0, 1.2, 0.0]
    _, m, d = self._setup(True, angles)
    _, m_eager, d_eager = self._setup(True, angles)
    # contact atomics reorder between any two runs; compare replay and eager deterministically
    m.opt.deterministic = m_eager.opt.deterministic = True
    mjw.step(m, d)  # compile outside capture
    mjw.step(m_eager, d_eager)
    with wp.ScopedCapture() as capture:  # recorded, not run: d stays at d_eager's state
      mjw.step(m, d)
    for _ in range(5):
      wp.capture_launch(capture.graph)
      mjw.step(m_eager, d_eager)
    np.testing.assert_allclose(d.qpos.numpy(), d_eager.qpos.numpy(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(d.efc.Ma.numpy(), d_eager.efc.Ma.numpy(), rtol=1e-5, atol=1e-5)

  def test_tree_mask_deterministic(self):
    """Under DeterminismType.ALL the tree mask and the masked solve are bitwise run to run."""
    if not wp.get_device().is_cuda:
      self.skipTest("CPU launches are serial; run-to-run order only varies on CUDA")
    angles = [1.2, 0.0, 1.2, 0.0, 0.9, 0.0, 1.5, 0.0]
    set_tree_mask = solver._set_tree_mask

    def run():
      masks = []

      def record(m, d, ctx, tree_constrained):
        set_tree_mask(m, d, ctx, tree_constrained)
        masks.append((ctx.tree_active.numpy().copy(), ctx.sparse_active.numpy().copy()))

      _, m, d = self._setup(True, angles)
      m.opt.deterministic = types.DeterminismType.ALL
      with mock.patch.object(solver, "_set_tree_mask", record):
        for _ in range(20):
          mjw.step(m, d)
      return masks, d.qpos.numpy(), d.qvel.numpy(), d.efc.Ma.numpy()

    first, second = run(), run()
    self.assertLen(first[0], 20)
    tree_active = np.stack([mask for mask, _ in first[0]])
    sparse_active = np.stack([sparse for _, sparse in first[0]])
    # both flags take both values, so the masked paths ran
    self.assertEqual(set(np.unique(tree_active)), {0, 1})
    self.assertEqual(set(np.unique(sparse_active)), {0, 1})
    self.assertLen(second[0], len(first[0]))
    for (mask_a, sparse_a), (mask_b, sparse_b) in zip(first[0], second[0]):
      np.testing.assert_array_equal(mask_a, mask_b)
      np.testing.assert_array_equal(sparse_a, sparse_b)
    for a, b in zip(first[1:], second[1:]):
      np.testing.assert_array_equal(a, b)


_FRICTION_CHAIN_XML = """
<mujoco>
  <option timestep="0.01" solver="Newton" cone="pyramidal" jacobian="dense">
    <flag warmstart="disable"/>
  </option>
  <worldbody>
    <body>
      <joint type="hinge" axis="0 1 0" frictionloss="1.5"/>
      <geom type="capsule" size="0.02" fromto="0 0 0 0.2 0 0" mass="1"/>
      <body pos="0.2 0 0">
        <joint type="hinge" axis="0 1 0" frictionloss="0.8"/>
        <geom type="capsule" size="0.02" fromto="0 0 0 0.2 0 0" mass="0.5"/>
        <body pos="0.2 0 0">
          <joint type="hinge" axis="1 0 0" frictionloss="2.0"/>
          <geom type="capsule" size="0.02" fromto="0 0 0 0.15 0 0" mass="0.3"/>
          <body pos="0.15 0 0">
            <joint type="hinge" axis="0 1 0" frictionloss="0.5"/>
            <geom type="capsule" size="0.02" fromto="0 0 0 0.1 0 0" mass="0.2"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


class SolverFastPathTest(parameterized.TestCase):
  @parameterized.parameters(False, True)
  def test_fast_path_friction_transitions(self, compact):
    """qfrc_constraint must stay consistent when friction rows cross linear zones."""
    mjm = mujoco.MjModel.from_xml_string(_FRICTION_CHAIN_XML)
    if compact:
      # SLEEP routes every solve through solve_compact, even with nothing asleep
      mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    m = mjw.put_model(mjm)
    nworld = 64
    d = mjw.put_data(mjm, mjd, nworld=nworld, nvmax=mjm.nv if compact else None)
    rng = np.random.default_rng(3)
    qvel = rng.uniform(-8.0, 8.0, size=(nworld, mjm.nv)).astype(np.float32)
    wp.copy(d.qvel, wp.array(qvel, dtype=float))

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    max_rel = 0.0
    cap_steps = 0
    for _ in range(20):
      wp.capture_launch(capture.graph)
      cap_steps += int(d.solver_niter.numpy().max() >= mjm.opt.iterations)
      nefc = d.nefc.numpy()
      J = d.efc.J.numpy()
      force = d.efc.force.numpy()
      got = d.qfrc_constraint.numpy()
      for w in range(nworld):
        n = nefc[w]
        if n == 0:
          continue
        ref = J[w, :n, : mjm.nv].astype(np.float64).T @ force[w, :n].astype(np.float64)
        scale = max(np.abs(ref).max(), 1.0)
        max_rel = max(max_rel, np.abs(ref - got[w]).max() / scale)
    self.assertLess(max_rel, 1e-4, f"qfrc_constraint inconsistent with J^T f: rel {max_rel:.3e}")
    # Friction chatter legitimately caps a couple of steps here even with full
    # per-iteration rebuilds; an exhausted stale ray that never re-anchors spins
    # to the cap on most steps (warmstart is off, so every solve starts far away).
    self.assertLess(cap_steps, 5, f"solver stalled: {cap_steps}/20 steps hit the iteration cap")


# Basic weld constraint model.
_WELD_XML = """
<mujoco>
  <worldbody>
    <body name="b1">
      <joint type="free"/>
      <geom size=".1"/>
    </body>
    <body name="b2" pos="1 0 0">
      <joint type="free"/>
      <geom size=".1"/>
    </body>
  </worldbody>
  <equality>
    <weld body1="b1" body2="b2"/>
  </equality>
</mujoco>"""

# Mixed-constraint model (taken from mujoco's island_efc.xml C test).
_RICH_MODEL_XML = """
<mujoco>
  <default>
    <geom size=".1"/>
  </default>

  <worldbody>
    <body>
      <joint type="slide" axis="0 0 1" range="0 1" limited="true"/>
      <geom/>
    </body>

    <body pos=".25 0 0">
      <joint type="slide" axis="1 0 0"/>
      <geom/>
    </body>

    <body pos="0 0 0.25">
      <joint type="slide" axis="0 0 1"/>
      <geom/>
      <body pos="0 -.15 0">
        <joint name="hinge1" axis="0 1 0"/>
        <geom type="capsule" size="0.03" fromto="0 0 0 -.2 0 0"/>
        <body pos="-.2 0 0">
          <joint axis="0 1 0"/>
          <geom type="capsule" size="0.03" fromto="0 0 0 -.2 0 0"/>
        </body>
      </body>
    </body>

    <body pos=".5 0 0">
      <joint type="slide" axis="0 0 1" frictionloss="15"/>
      <geom type="box" size=".08 .08 .02" euler="0 10 0"/>
    </body>

    <body pos="-.5 0 0">
      <joint axis="0 1 0" frictionloss=".01"/>
      <geom type="capsule" size="0.03" fromto="0 0 0 -.2 0 0"/>
    </body>

    <body pos="0 0 .5">
      <joint name="hinge2" axis="0 1 0"/>
      <geom type="box" size=".08 .02 .08"/>
    </body>

    <body pos=".5 0 .1">
      <freejoint/>
      <geom type="box" size=".03 .03 .03" pos="0.01 0.01 0.01"/>
    </body>

    <site name="0" pos="-.45 -.05 .35"/>
    <body pos="-.5 0 .3" name="connect">
      <freejoint/>
      <geom type="box" size=".05 .05 .05"/>
      <site name="1" pos=".05 -.05 .05"/>
    </body>
  </worldbody>

  <equality>
    <joint joint1="hinge1" joint2="hinge2"/>
    <connect body1="connect" body2="world" anchor="-.05 -.05 .05"/>
    <connect site1="0" site2="1"/>
  </equality>
</mujoco>"""

# Leg & hfield model (adapted from mujoco's 2humanoid100.xml C test).
_LEGS_HFIELD_XML = """
<mujoco>
  <option density="1.225" viscosity="1.8e-5" wind="0 0 1">
    <flag energy="enable"/>
  </option>

  <asset>
    <hfield name="hfield" nrow="3" ncol="3" size=".2 .2 .03 .03"
            elevation="1 0 1
                       0 1 0
                       1 0 1"/>
  </asset>

  <default>
    <joint armature="1" damping="10"/>
    <default class="hip0">
      <joint springref="30" stiffness="60"/>
    </default>
    <default class="hip1">
      <joint limited="true" range="-60 60" stiffness="10"/>
    </default>
  </default>

  <worldbody>
    <geom name="floor" type="plane" size="4 4 .1" margin="0.01" gap="0.005"/>
    <geom type="hfield" hfield="hfield" pos="-.4 .6 .05"/>
    <body name="head" pos="0 0 .7" gravcomp="0.5">
      <geom type="ellipsoid" size=".2 .2 .4" density="200"/>
      <freejoint/>
      <body euler="0 0 0" pos=".2 0 -.2">
        <joint name="hipz_0" class="hip1" axis="0 0 1"/>
        <joint name="hipy_0" class="hip0" axis="0 1 0"/>
        <geom type="capsule" size=".04" fromto="0 0 0 .2 0 -.25"/>
        <body pos=".2 0 -.25">
          <joint name="knee_0" axis="0 1 0"
                 limited="true" range="-160 -2" stiffness="40" springref="-30"/>
          <geom type="capsule" size=".03" fromto="0 0 0 -.2 0 -.25"/>
        </body>
      </body>
      <body euler="0 0 180" pos="-.2 0 -.2">
        <joint name="hipz_1" class="hip1" axis="0 0 1"/>
        <joint name="hipy_1" class="hip0" axis="0 1 0"/>
        <geom type="capsule" size=".04" fromto="0 0 0 .2 0 -.25"/>
        <body pos=".2 0 -.25">
          <joint name="knee_1" axis="0 1 0"
                 limited="true" range="-160 -2" stiffness="40" springref="-30"/>
          <geom type="capsule" size=".03" fromto="0 0 0 -.2 0 -.25"/>
        </body>
      </body>
    </body>
    <body name="box1" pos=".5 0 .1">
      <freejoint/>
      <geom type="box" size=".05 .05 .05"/>
    </body>
    <body name="box2" pos="-.5 0 .1">
      <freejoint/>
      <geom type="box" size=".05 .05 .05"/>
    </body>
  </worldbody>
</mujoco>"""


# An actuated 2-hinge arm (tree 0, dofs 0-1) plus two free bodies (trees 1 and 2).
_COMPACT_ARM_XML = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 .1"/>
    <body>
      <joint name="j0" type="hinge"/>
      <geom type="capsule" fromto="0 0 0 0 0 .3" size=".05"/>
      <body pos="0 0 .3">
        <joint name="j1" type="hinge"/>
        <geom type="capsule" fromto="0 0 0 0 0 .3" size=".05"/>
      </body>
    </body>
    <body pos="1 0 1"><freejoint/><geom name="ball0" type="sphere" size=".1"/></body>
    <body pos="2 0 1"><freejoint/><geom name="ball1" type="sphere" size=".1"/></body>
  </worldbody>
  <actuator>
    <motor joint="j0"/>
    <motor joint="j1"/>
  </actuator>
</mujoco>
"""


# Two free spheres resting (penetrating) on a floor, plus an actuated hinge arm.
# Generates contacts so the constrained solver does real work.
_COMPACT_CONTACT_XML = """
<mujoco>
  <option jacobian="sparse" solver="Newton" iterations="20"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 .1"/>
    <body>
      <joint name="j0" type="hinge"/>
      <geom type="capsule" fromto="0 0 .5 .3 0 .5" size=".05"/>
    </body>
    <body pos="1 0 .08"><freejoint/><geom type="sphere" size=".1"/></body>
    <body pos="2 0 .08"><freejoint/><geom type="sphere" size=".1"/></body>
  </worldbody>
  <actuator><motor joint="j0"/></actuator>
</mujoco>
"""


def _put_compact(xml: str, nvmax: int | None = None, sparse: bool = False):
  """Build (mjm, mjd, m, d) with the compact workspace allocated via nvmax.

  The model has no SLEEP flag, so forward() runs the full baseline solve; passing nvmax
  still allocates the compact arrays (nvmax defaults to nv) so the compacted smooth/constrained
  solves can be invoked directly and compared against that baseline.
  """
  mjm = mujoco.MjModel.from_xml_string(xml)
  if sparse:
    mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
  mjd = mujoco.MjData(mjm)
  mujoco.mj_forward(mjm, mjd)
  m = mjw.put_model(mjm)
  d = mjw.put_data(mjm, mjd, nvmax=mjm.nv if nvmax is None else nvmax)
  return mjm, mjd, m, d


class CompactSolverTest(absltest.TestCase):
  """Tests for the compacted smooth and constrained solves (solver.py compact path)."""

  def test_smooth_solve_equivalence_all_active(self):
    """With every tree active and nvmax=nv, compacted qacc_smooth matches baseline."""
    _, _, m, d = _put_compact(_COMPACT_ARM_XML, sparse=True)
    self.assertTrue(m.is_sparse)
    mjw.forward(m, d)
    baseline = d.qacc_smooth.numpy().copy()

    d.tree_awake = wp.array(np.ones((d.nworld, m.ntree), dtype=int), dtype=int)
    island.update_active_dofs(m, d)
    self.assertEqual(d.ncdof.numpy()[0], m.nv)

    solver.smooth_solve_compact(m, d)

    np.testing.assert_allclose(d.qacc_smooth.numpy(), baseline, rtol=1e-4, atol=1e-5)

  def test_smooth_solve_partial_active_freezes_rest(self):
    """Active trees match baseline (M is block-diagonal); inactive DOFs are frozen to 0."""
    _, _, m, d = _put_compact(_COMPACT_ARM_XML, sparse=True)
    mjw.forward(m, d)
    baseline = d.qacc_smooth.numpy().copy()

    # only the actuated arm tree (dofs 0-1) is active
    d.tree_awake = wp.array([[1, 0, 0]], dtype=int)
    island.update_active_dofs(m, d)
    self.assertEqual(d.ncdof.numpy()[0], 2)

    solver.smooth_solve_compact(m, d)

    out = d.qacc_smooth.numpy()
    np.testing.assert_allclose(out[0, :2], baseline[0, :2], rtol=1e-4, atol=1e-5)
    np.testing.assert_array_equal(out[0, 2:], np.zeros(m.nv - 2))

  def test_constrained_solve_equivalence_all_active(self):
    """With every tree active and nvmax=nv, the compacted Newton solve matches baseline qacc."""
    for cone in ("pyramidal", "elliptic"):
      with self.subTest(cone=cone):
        xml = _COMPACT_CONTACT_XML.replace('iterations="20"', f'iterations="20" cone="{cone}"')
        _, _, m, d = _put_compact(xml)
        self.assertTrue(m.is_sparse)
        mjw.forward(m, d)  # full baseline solve (also builds efc.J, M)
        self.assertGreater(d.nacon.numpy()[0], 0)  # contacts exist
        baseline_qacc = d.qacc.numpy().copy()

        d.tree_awake = wp.array(np.ones((d.nworld, m.ntree), dtype=int), dtype=int)
        island.update_active_dofs(m, d)
        self.assertEqual(d.ncdof.numpy()[0], m.nv)

        solver.solve_compact(m, d)

        np.testing.assert_allclose(d.qacc.numpy(), baseline_qacc, rtol=1e-3, atol=1e-4)

  def test_solve_compact_populates_islands(self):
    """When using the compact solver via mjw.solve, island mapping fields are updated."""
    mjm = mujoco.MjModel.from_xml_string(_COMPACT_CONTACT_XML)
    mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP  # compact newton solver
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    m = mjw.put_model(mjm)
    # nv = 13. We set nvmax = 8 to size the compacted block below nv.
    d = mjw.put_data(mjm, mjd, nvmax=8)

    # Artificially set tree_island map on device
    d.tree_island = wp.array([[2, 2, 2]], dtype=int)
    d.nisland = wp.array([3], dtype=int)

    # Run solver which triggers solve_compact
    mjw.solve(m, d)

    # Assert that d.dof_island and d.efc.island are updated based on the new tree_island
    dof_island = d.dof_island.numpy()[0]
    np.testing.assert_array_equal(dof_island, [2] * m.nv)

    nefc = d.nefc.numpy()[0]
    efc_island = d.efc.island.numpy()[0]
    self.assertGreater(nefc, 0)
    np.testing.assert_array_equal(efc_island[:nefc], [2] * nefc)
    np.testing.assert_array_equal(efc_island[nefc:], [-1] * (d.njmax - nefc))

  def test_qfrc_constraint_initialization(self):
    """Verify that qfrc_constraint is initially zeroed when nefc==0."""
    xml = """
    <mujoco>
      <option solver="CG" jacobian="sparse"/>
      <worldbody>
        <geom type="plane" size="10 10 .001"/>
        <body name="sphere" pos="0 0 0.04">
          <freejoint/>
          <geom type="sphere" size="0.05" mass="1.0"/>
        </body>
      </worldbody>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml)

    # 1. Step once (starts in contact because Z=0.04 < radius=0.05)
    mjw.step(m, d)

    self.assertGreater(d.nefc.numpy()[0], 0, "Should have active constraints")
    self.assertGreater(np.max(np.abs(d.qfrc_constraint.numpy()[0])), 1.0, "Should have non-zero constraint forces")

    # 2. Teleport sphere up (no contacts)
    qpos_np = d.qpos.numpy()
    qpos_np[0, 2] = 1.0  # Move up to Z=1.0
    wp.copy(d.qpos, wp.array(qpos_np))
    d.qvel.zero_()

    # 3. Step again (will update nefc to 0 and should zero qfrc_constraint)
    mjw.step(m, d)

    self.assertEqual(d.nefc.numpy()[0], 0, "Should have no active constraints after teleport")
    qfrc_constraint_post = d.qfrc_constraint.numpy()[0]
    self.assertLess(
      np.max(np.abs(qfrc_constraint_post)),
      1e-5,
      f"qfrc_constraint should be zeroed, but got max abs: {np.max(np.abs(qfrc_constraint_post))}",
    )

  def test_discrete_cg_init_context_prec_fold(self):
    """Verifies solver.init_context folds constraint/contact metric into d.efm_L for CG solver."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG" timestep="0.005"/>
        <worldbody>
          <geom type="plane" size="1 1 0.1"/>
          <flexcomp name="string" type="grid" dim="2" count="2 2 1" spacing="0.05 0.05 1"
                    pos="0 0 0.002" radius="0.005" mass="0.05">
            <contact passive="true" selfcollide="none"/>
            <elasticity young="1e4" poisson="0.2" thickness="1e-3" elastic2d="stretch"/>
          </flexcomp>
        </worldbody>
        <equality>
          <connect body1="string_0" anchor="0 0 0"/>
        </equality>
      </mujoco>
      """,
      qvel_noise=0.2,
    )

    mjw.forward(m, d)

    # Re-run eff_build to get original 3x3 blocks in d.efm_L
    solver.derivative.eff_build(m, d)
    efm_L_unfolded = d.efm_L.numpy().copy()

    ctx = solver._create_solver_context(m, d)
    solver.init_context(m, d, ctx, grad=True)
    efm_L_folded = d.efm_L.numpy()
    self.assertFalse(np.allclose(efm_L_unfolded, efm_L_folded))


class DeterministicJTDAJTest(absltest.TestCase):
  """Sparse JTDAJ Hessian launches sized to Warp's deterministic scatter record pool."""

  def setUp(self):
    super().setUp()
    if not wp.is_cuda_available():
      self.skipTest("CUDA is unavailable")

  def test_groups_cover_record_pool(self):
    """Deterministic slots never exceed the default and keep room for every emitted record."""
    with wp.ScopedDevice("cuda:0"):
      kernel = solver._update_gradient_h_incremental_sparse(False)
      for njmax, entries, records in ((233, 666, 666), (4096, 666, 666), (233, 21, 1), (64, 2080, 3)):
        default = solver._jtdaj_groups_per_world(1, njmax, kernel)
        self.assertEqual(solver._jtdaj_groups_per_world(1, njmax, kernel, entries, 0), default)
        slots = solver._jtdaj_groups_per_world(1, njmax, kernel, entries, records)
        self.assertLessEqual(slots, default)
        if slots < default:
          self.assertGreaterEqual(slots * solver._JTDAJ_THREADS_PER_GROUP * records, njmax * entries)
      # 233 rows of at most 666 entries fit 8 warps of 666-record threads instead of 233.
      self.assertEqual(
        solver._jtdaj_groups_per_world(1, 233, kernel, 666, 666), min(8, solver._jtdaj_groups_per_world(1, 233, kernel))
      )

  def test_run_to_run_solve_matches_and_shrinks_captured_buffers(self):
    """RUN_TO_RUN sparse Newton solves match the default sizing with smaller captured buffers."""
    bodies = "".join(
      f'<body pos="{(i % 4) * 0.25 - 0.4:.3f} {(i // 4) * 0.25 - 0.3:.3f} 0.020">'
      f'<freejoint/><geom type="box" size="0.04 0.05 0.03" mass="0.5" condim="{(3, 4, 6)[i % 3]}"/></body>'
      for i in range(12)
    )
    xml = f"""
    <mujoco>
      <option cone="elliptic" solver="Newton" jacobian="sparse" iterations="20" ls_iterations="20" integrator="implicitfast"/>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 .1" friction="1 0.01 0.001" condim="1"/>
        {bodies}
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, _ = test_data.fixture(xml=xml)
    self.assertTrue(m.is_sparse)
    mjd.qvel[0::6] = 1.5
    mujoco.mj_forward(mjm, mjd)
    self.assertGreater(mjd.nefc, 0)

    launches = []
    real_launch = wp.launch

    def recording_launch(kernel, dim, *args, **kwargs):
      if kernel.key.startswith("_JTDACJ_sparse"):
        launches.append(dim[1])
      return real_launch(kernel, dim, *args, **kwargs)

    def solve(default_sizing: bool):
      d = mjw.put_data(mjm, mjd)
      launches.clear()
      patch = mock.patch.object(solver, "_jtdaj_inherited_records_per_thread", return_value=0)
      with patch if default_sizing else nullcontext():
        mjw.solve(m, d)  # eager: Warp raises on deterministic record overflow
        qacc = d.qacc.numpy().copy()
        before = wp.get_mempool_used_mem_current()
        with wp.ScopedCapture() as capture:
          mjw.solve(m, d)
        retained = wp.get_mempool_used_mem_current() - before
        del capture
      return qacc, retained, launches[0]

    with (
      wp.ScopedDevice("cuda:0"),
      mock.patch.object(wp.config, "deterministic", wp.DeterministicMode.RUN_TO_RUN),
      # Newton's per-thread bound for MJWarp's generated kernels: every entry of a full-width row.
      mock.patch.object(wp.config, "deterministic_max_records", m.nv * (m.nv + 1) // 2),
      mock.patch.object(warp_util, "_KERNEL_CACHE", {}),
      mock.patch.object(wp, "launch", recording_launch),
    ):
      qacc_default, retained_default, slots_default = solve(default_sizing=True)
      qacc, retained, slots = solve(default_sizing=False)

    self.assertLess(slots, slots_default)
    # Binned deterministic sums do not depend on the record order; other modules keep float atomics.
    np.testing.assert_allclose(qacc, qacc_default, rtol=1e-4, atol=1e-4)
    _assert_eq(qacc[0], mjd.qacc, "qacc")
    self.assertLess(retained, retained_default)


if __name__ == "__main__":
  wp.init()
  absltest.main()

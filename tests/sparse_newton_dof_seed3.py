#!/usr/bin/env python3
"""Explicit workstation check of the DOF fallback on the captured seed-3 state."""
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import mujoco
import numpy as np
from scipy import sparse
import warp as wp

import mujoco_warp as mjw
from mujoco_warp._src import solver, sparse_newton_dof

EVIDENCE = Path.home() / 'DevProjects/farm-sim-evidence'
MODEL = EVIDENCE / 'demo-2026-12-02/grid-growing3-harvest.mjb'


def main():
  saved = np.load(EVIDENCE / 'sparse-newton-seed3-state-0.npz')
  oracle = np.load(EVIDENCE / 'sparse-newton-seed3-state-0-cpu-oracle.npz')
  mm = mujoco.MjModel.from_binary_path(str(MODEL))
  md = mujoco.MjData(mm)
  mm.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
  mm.opt.iterations = 500
  mm.opt.tolerance = 1e-8
  for name in ('qpos', 'qvel', 'ctrl', 'act', 'qacc_warmstart'):
    getattr(md, name)[:] = saved[name][0]
  mujoco.mj_forward(mm, md)
  np.testing.assert_allclose(md.qacc, oracle['qacc'], rtol=1e-8, atol=1e-8)
  assert md.nefc == int(oracle['nefc'])
  with wp.ScopedDevice('cuda:0'):
    m = mjw.put_model(mm)
    n = m.nv
    # The extra rows have zero curvature and only select the DOF-space branch.
    d = mjw.put_data(mm, md, nconmax=1024, njmax=n + 1, njmax_nnz=len(oracle['efc_J']) + 4096)
    with mock.patch.object(solver, 'solve'):
      mjw.forward(m, d)
    metric = d.efm_qH64.numpy()[0].copy()
    d = mjw.put_data(mm, md, nconmax=1024, njmax=n + 1, njmax_nnz=len(oracle['efc_J']) + 4096)
    active = md.nefc
    indices = wp.full((1, d.njmax, 6), -1, dtype=int)
    weights = wp.zeros((1, d.njmax, 6), dtype=float)
    done = wp.array([False], dtype=bool)
    J = sparse.csr_matrix((oracle['efc_J'], oracle['efc_J_colind'],
                           np.r_[oracle['efc_J_rowadr'], len(oracle['efc_J'])]), shape=(active, n))
    residual = np.zeros((1, d.njmax), dtype=np.float32)
    residual[0, :active] = J @ oracle['qacc'] - oracle['efc_aref']
    wp.launch(solver._sparse_newton_curvature, dim=(1, d.njmax, 6),
              inputs=[d.nefc, done, m.opt.impratio_invsqrt, d.contact.friction, d.contact.dim,
                      d.contact.efc_address, d.efc.id, d.efc.state, d.efc.D,
                      wp.array(residual, dtype=float)], outputs=[indices, weights])
    index = indices.numpy()[0, :active]
    weight = weights.numpy()[0, :active].astype(np.float64)
    valid = index >= 0
    C = sparse.coo_matrix((weight[valid], (np.nonzero(valid)[0], index[valid])), shape=(active, active)).tocsr()
    rowadr = m.efm_qH_rowadr.numpy()
    rownnz = m.efm_qH_rownnz.numpy()
    col = m.efm_qH_colind.numpy()
    rows = np.repeat(np.arange(n), rownnz)
    lower = sparse.coo_matrix((metric, (rows, col)), shape=(n, n)).tocsr()
    M = lower + lower.T - sparse.diags(lower.diagonal())
    CJ = C @ J
    grad = np.random.default_rng(7).normal(size=n).astype(np.float32)
    d.efm_qH64 = wp.array(metric[None], dtype=wp.float64)
    d.nefc = wp.array([n + 1], dtype=int)
    ctx = SimpleNamespace(done=done, grad=wp.array(grad[None], dtype=float),
      sparse_schur=wp.empty((1, n, n), dtype=wp.float64), dof_cj=wp.empty((1, 128, n), dtype=wp.float64),
      dof_batch=wp.empty(1, dtype=int), dof_batch_active=wp.empty(1, dtype=int),
      factor_pos=wp.empty(1, dtype=int), factor_active=wp.empty(1, dtype=int),
      sparse_indices=indices, sparse_weights=weights, sparse_coeff=wp.empty((1, n), dtype=wp.float64),
      search=wp.empty((1, n), dtype=float), search_dot=wp.empty(1, dtype=float),
      newton_decrement=wp.empty(1, dtype=float))
    sparse_newton_dof.update(m, d, ctx)
    x = -ctx.search.numpy()[0].astype(np.float64)
    hx = M @ x + CJ.T @ (CJ @ x)
    relative = np.linalg.norm(hx - grad) / np.linalg.norm(grad)
    print('seed3 relative Hessian solve residual:', relative, flush=True)
    assert relative < 1e-4


if __name__ == '__main__':
  main()

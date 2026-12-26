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

from math import isqrt
from unittest import mock

import mujoco
import numpy as np
import pytest
import warp as wp

import mujoco_warp as mjw
from mujoco_warp._src import derivative
from mujoco_warp._src import sleep
from mujoco_warp._src import solver
from mujoco_warp._src import sparse_newton_cusolver
from mujoco_warp._src import types


def _model(nv):
  bodies = []
  for i in range(nv):
    geom = '<geom type="sphere" size="0.05" pos="0.15 0 0" condim="3"/>' if i < 2 else ''
    bodies.append(
      f'<body pos="{0.4 * i} 0 0.045">'
      '<inertial pos="0.15 0 0" mass="1" diaginertia="0.02 0.02 0.02"/>'
      f'<joint name="j{i}" type="hinge" axis="0 1 0" damping="0.1" armature="0.01"/>'
      f'{geom}</body>'
    )
  tendon = (
    '<tendon><fixed damping="0.4"><joint joint="j0" coef="1"/>'
    '<joint joint="j1" coef="-0.7"/></fixed></tendon>'
  )
  return mujoco.MjModel.from_xml_string(
    '<mujoco><option timestep="0.002" integrator="discrete" solver="Newton" '
    'cone="elliptic" jacobian="sparse" iterations="500" tolerance="1e-8"/>'
    '<worldbody><geom type="plane" size="1000 1000 0.1"/>'
    + ''.join(bodies) + '</worldbody>' + tendon + '</mujoco>'
  )


def _wide_contact_model(nv=256):
  # Two independent slide axes per body and 24 plane contacts per body:
  # 9,216 elliptic rows over just 256 DOFs, with real normal and friction forces.
  geom = "".join(f'<geom type="sphere" size=".025" pos="{0.035 * (j % 6)} {0.035 * (j // 6)} 0"/>' for j in range(24))
  bodies = "".join(
    f'<body pos="{0.4 * i} 0 .023">'
    f'<joint name="x{i}" type="slide" axis="1 0 0" damping=".1"/>'
    f'<joint name="z{i}" type="slide" axis="0 0 1" damping=".1"/>'
    '<inertial pos="0 0 0" mass="1" diaginertia=".02 .02 .02"/>' + geom + "</body>"
    for i in range(128)
  )
  padding = "".join(
    f'<body><inertial pos="0 0 0" mass="1" diaginertia=".02 .02 .02"/><joint name="pad{i}" type="slide" axis="1 0 0"/></body>'
    for i in range(256, nv)
  )
  # For a large model, exercise an off-diagonal tile in the last mask word,
  # not just dofs with scalar diagonal blocks in the rest of the model.
  coupled = f'<joint joint="pad{nv - 1}" coef="1"/>' if padding else ""
  mjm = mujoco.MjModel.from_xml_string(
    '<mujoco><option timestep=".002" integrator="discrete" solver="Newton" '
    'cone="elliptic" jacobian="sparse" iterations="500" tolerance="1e-8"/>'
    '<worldbody><geom type="plane" size="100 100 .1"/>' + bodies + padding + "</worldbody>"
    '<tendon><fixed damping=".4"><joint joint="z0" coef="1"/><joint joint="z1" coef="-.7"/>'
    + coupled
    + "</fixed></tendon></mujoco>"
  )
  return mjm


def _wide_contact_state(mjm, high):
  qpos = mjm.qpos0.astype(np.float32)
  if not high:
    qpos[5::2] = 0.15
  qvel = np.zeros(mjm.nv, dtype=np.float32)
  qvel[::2] = 0.2
  return qpos, qvel


def _wide_contact_data(mjm, *, nworld=1, newton_row_capacity=None, native=None):
  nconmax = (mjm.ngeom - 1) + 16
  njmax = 3 * nconmax
  options = dict(
    nworld=nworld,
    nconmax=nconmax,
    njmax=njmax,
    njmax_nnz=2 * njmax,
    newton_row_capacity=newton_row_capacity,
  )
  return mjw.make_data(mjm, **options) if native is None else mjw.put_data(mjm, native, **options)


def _native_forward(mjm, qvel, qpos=None):
  data = mujoco.MjData(mjm)
  if qpos is not None:
    data.qpos[:] = qpos
  data.qvel[:] = qvel
  mujoco.mj_forward(mjm, data)
  return data


def _dense_forward(mjm, model, qvel, qpos=None):
  data = mjw.make_data(mjm, nconmax=4, njmax=16, njmax_nnz=128)
  data.qvel.assign(np.asarray(qvel, dtype=np.float32).reshape(1, -1))
  if qpos is not None:
    data.qpos.assign(np.asarray(qpos, dtype=np.float32).reshape(1, -1))
  with mock.patch.object(sparse_newton_cusolver, "use_row_newton", return_value=False):
    mjw.forward(model, data)
  return data


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_newton_dispatch_solves_and_reports_row_overflow(device):
  if device.startswith("cuda") and not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  with wp.ScopedDevice(device):
    # The small multi-world model must use the v4 blocked solver, with independent states.
    small = _model(2)
    velocities = np.array([[0.15, -0.1], [-0.08, 0.2]], dtype=np.float32)
    native_references = [_native_forward(small, velocity) for velocity in velocities]
    sm = mjw.put_model(small)
    references = [_dense_forward(small, sm, velocity) for velocity in velocities]
    sd = mjw.make_data(small, nworld=2, nconmax=4, njmax=16, njmax_nnz=128)
    sd.qvel.assign(velocities)
    assert not sparse_newton_cusolver.use_row_newton(sm, sd)
    assert solver.create_solver_context(sm, sd).h.shape[1] > 0
    mjw.forward(sm, sd)
    for world, reference in enumerate(references):
      np.testing.assert_allclose(sd.qacc.numpy()[world], reference.qacc.numpy()[0], atol=3e-3, rtol=3e-3)
      np.testing.assert_allclose(sd.qfrc_constraint.numpy()[world], reference.qfrc_constraint.numpy()[0], atol=3e-3, rtol=3e-3)
      assert sd.nefc.numpy()[world] == native_references[world].nefc
    assert not np.any(sd.overflow.numpy())

    # A genuine 1024-DOF, single-world model takes the row path and solves both contacts.
    large = _model(1024)
    velocity = np.zeros(large.nv, dtype=np.float32)
    velocity[:2] = velocities[0]
    native = _native_forward(large, velocity)
    assert native.nefc > 3
    model = mjw.put_model(large)
    reference = _dense_forward(large, model, velocity)
    assert reference.nefc.numpy()[0] == native.nefc
    data = mjw.make_data(large, nconmax=4, njmax=16, njmax_nnz=128)
    data.qvel.assign(velocity.reshape(1, -1))
    assert data.newton_row_capacity == data.njmax
    assert sparse_newton_cusolver.use_row_newton(model, data)
    first = solver.create_solver_context(model, data)
    second = solver.create_solver_context(model, data)
    assert first.h.shape[1] == 0
    assert first.sparse_gram is second.sparse_gram
    mjw.forward(model, data)
    np.testing.assert_allclose(data.qacc.numpy()[0], reference.qacc.numpy()[0], atol=3e-3, rtol=3e-3)
    np.testing.assert_allclose(data.qfrc_constraint.numpy()[0], reference.qfrc_constraint.numpy()[0], atol=3e-3, rtol=3e-3)
    assert data.nefc.numpy()[0] == native.nefc
    assert not np.any(data.overflow.numpy())
    if device.startswith("cuda"):
      captured = mjw.make_data(large, nconmax=4, njmax=16, njmax_nnz=128)
      captured.qvel.assign(velocity.reshape(1, -1))
      with wp.ScopedCapture() as capture:
        mjw.forward(model, captured)
      wp.capture_launch(capture.graph)
      np.testing.assert_allclose(captured.qacc.numpy()[0], reference.qacc.numpy()[0], atol=3e-3, rtol=3e-3)
      np.testing.assert_allclose(captured.qfrc_constraint.numpy()[0], reference.qfrc_constraint.numpy()[0], atol=3e-3, rtol=3e-3)
      assert not np.any(captured.overflow.numpy())
      next_qpos = np.zeros(large.nq, dtype=np.float32)
      next_qpos[0] = 0.005
      next_velocity = velocity.copy()
      next_velocity[0] = -0.12
      next_reference = _dense_forward(large, model, next_velocity, next_qpos)
      captured.qpos.assign(next_qpos.reshape(1, -1))
      captured.qvel.assign(next_velocity.reshape(1, -1))
      wp.capture_launch(capture.graph)
      np.testing.assert_allclose(captured.qacc.numpy()[0], next_reference.qacc.numpy()[0], atol=3e-3, rtol=3e-3)
      np.testing.assert_allclose(captured.qfrc_constraint.numpy()[0], next_reference.qfrc_constraint.numpy()[0], atol=3e-3, rtol=3e-3)
      assert not np.any(captured.overflow.numpy())

    # The exact active-row capacity must solve; one fewer row must stop with overflow.
    exact = mjw.make_data(large, nconmax=4, njmax=16, njmax_nnz=128, newton_row_capacity=native.nefc)
    exact.qvel.assign(velocity.reshape(1, -1))
    mjw.forward(model, exact)
    np.testing.assert_allclose(exact.qacc.numpy()[0], reference.qacc.numpy()[0], atol=3e-3, rtol=3e-3)
    assert exact.nefc.numpy()[0] == native.nefc
    assert not np.any(exact.overflow.numpy())
    limited = mjw.make_data(large, nconmax=4, njmax=16, njmax_nnz=128, newton_row_capacity=native.nefc - 1)
    assert sparse_newton_cusolver.use_row_newton(model, limited)
    limited.qvel.assign(velocity.reshape(1, -1))
    mjw.forward(model, limited)
    assert limited.nefc.numpy()[0] == native.nefc
    assert limited.overflow.numpy()[0] & int(types.OverflowType.NEWTON_ROWS)
    assert limited.solver_niter.numpy()[0] == 0
    np.testing.assert_allclose(limited.qacc.numpy(), limited.qacc_smooth.numpy(), atol=1e-6, rtol=1e-6)
    with pytest.raises(ValueError, match="newton_row_capacity"):
      mjw.make_data(large, njmax=16, newton_row_capacity=17)
    with pytest.raises(ValueError, match="newton_row_capacity"):
      mjw.make_data(large, njmax=16, newton_row_capacity=0)
    wide = mjw.make_data(large, nconmax=4, njmax=4100, njmax_nnz=128)
    assert wide.newton_row_capacity == 4096
    medium = mjw.make_data(large, nconmax=4, njmax=large.nv + 64, njmax_nnz=128)
    assert medium.newton_row_capacity == large.nv + 64
    override = mjw.make_data(large, nconmax=4, njmax=4100, njmax_nnz=128, newton_row_capacity=4100)
    assert override.newton_row_capacity == 4100
    imported = mjw.put_data(large, native, nconmax=4, njmax=4100, njmax_nnz=128)
    assert imported.newton_row_capacity == 4096
    over_4096 = _model(4100)
    default_limit = mjw.make_data(over_4096, nconmax=4, njmax=4100, njmax_nnz=128)
    assert default_limit.newton_row_capacity == 4096


def test_captured_large_dof_newton_above_shared_memory_limit():
  if not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")

  with wp.ScopedDevice("cuda:0"):
    device = wp.get_device()
    tile = types.TILE_SIZE_JTDAJ_DENSE
    # The old unrolled inner tile loops reserved two full matrix tiles for
    # every pair of 64-bit mask words, even before counting RHS and scratch.
    words = isqrt(device.max_shared_memory_per_block // (2 * 4 * tile**2)) + 1
    mjm = _wide_contact_model(nv=words * 64 * tile - 1)
    model = mjw.put_model(mjm)
    data = _wide_contact_data(mjm)
    qpos, qvel = _wide_contact_state(mjm, True)
    native = _native_forward(mjm, qvel, qpos)
    data.qpos.assign(qpos[None])
    data.qvel.assign(qvel[None])
    with wp.ScopedCapture() as capture:
      mjw.forward(model, data)

    wp.capture_launch(capture.graph)
    assert data.nefc.numpy()[0] == native.nefc == 9216 > data.newton_row_capacity
    assert 0 < data.solver_niter.numpy()[0] < model.opt.iterations
    assert not np.any(data.overflow.numpy())
    np.testing.assert_allclose(data.qacc.numpy()[0], native.qacc, atol=3e-3, rtol=3e-3)
    np.testing.assert_allclose(data.qfrc_constraint.numpy()[0], native.qfrc_constraint, atol=3e-3, rtol=3e-3)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_automatic_row_capacity_switches_to_dof_space(device):
  if device.startswith("cuda") and not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  with wp.ScopedDevice(device):
    mjm = _wide_contact_model()
    model = mjw.put_model(mjm)
    if device.startswith("cuda"):
      model.opt.deterministic = types.DeterminismType.ALL
    data = _wide_contact_data(mjm)
    low = _wide_contact_data(mjm, newton_row_capacity=data.newton_row_capacity)
    high = _wide_contact_data(mjm)

    def set_state(d, deep):
      qpos, qvel = _wide_contact_state(mjm, deep)
      d.qpos.assign(qpos[None])
      d.qvel.assign(qvel[None])
      d.qacc_warmstart.zero_()
      d.qacc_constraint.zero_()

    set_state(low, False)
    mjw.forward(model, low)
    set_state(high, True)
    with mock.patch.object(sparse_newton_cusolver, "use_row_newton", return_value=False):
      mjw.forward(model, high)
    assert 0 < low.nefc.numpy()[0] < data.newton_row_capacity
    assert high.nefc.numpy()[0] == 9216
    assert np.any(high.qfrc_constraint.numpy() != 0)
    assert not np.any(high.overflow.numpy())

    # Warm both domains before graph capture. Replay the same graph across the
    # threshold in both directions, rather than re-capturing after a wake/contact.
    for deep in (False, True):
      set_state(data, deep)
      mjw.forward(model, data)
    if device.startswith("cuda"):
      with wp.ScopedCapture() as capture:
        mjw.forward(model, data)

    for deep, reference in ((False, low), (True, high), (False, low)):
      set_state(data, deep)
      if device.startswith("cuda"):
        wp.capture_launch(capture.graph)
      else:
        mjw.forward(model, data)
      assert not np.any(data.overflow.numpy())
      np.testing.assert_array_equal(data.nefc.numpy(), reference.nefc.numpy())
      np.testing.assert_array_equal(data.qacc.numpy(), reference.qacc.numpy())
      np.testing.assert_array_equal(data.qfrc_constraint.numpy(), reference.qfrc_constraint.numpy())
      np.testing.assert_array_equal(data.solver_niter.numpy(), reference.solver_niter.numpy())


def test_batched_newton_crosses_row_bound_per_world_in_capture():
  if not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")

  with wp.ScopedDevice("cuda:0"):
    mjm = _wide_contact_model()
    model = mjw.put_model(mjm)
    model.opt.deterministic = types.DeterminismType.ALL
    data = _wide_contact_data(mjm, nworld=3, native=mujoco.MjData(mjm))
    states = [_wide_contact_state(mjm, depth) for depth in (False, True, False)]
    states[-1][1][::2] = -0.37
    references = []
    for qpos, qvel in states:
      single = _wide_contact_data(mjm)
      single.qpos.assign(qpos[None])
      single.qvel.assign(qvel[None])
      mjw.forward(model, single)
      references.append(single)

    with wp.ScopedCapture() as capture:
      mjw.forward(model, data)

    expected_rows = [int(ref.nefc.numpy()[0]) for ref in references]
    assert 0 < expected_rows[0] <= data.newton_row_capacity < expected_rows[1]
    for order in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
      data.qpos.assign(np.stack([states[i][0] for i in order]))
      data.qvel.assign(np.stack([states[i][1] for i in order]))
      data.qacc_warmstart.zero_()
      data.qacc_constraint.zero_()
      wp.capture_launch(capture.graph)
      assert not np.any(data.overflow.numpy())
      np.testing.assert_array_equal(data.nefc.numpy(), [expected_rows[i] for i in order])
      for field in ("qacc", "qfrc_constraint"):
        expected = np.concatenate([getattr(references[i], field).numpy() for i in order])
        np.testing.assert_allclose(getattr(data, field).numpy(), expected, rtol=1e-6, atol=1e-6)


@wp.kernel
def _large_diagonal(h: wp.array3d[wp.float64]):
  i = wp.tid()
  h[0, i, i] = wp.float64(2.0 + float(i % 7) * 0.125)


@pytest.mark.parametrize("nrows", [2055, 2305])
def test_cuda_row_solve_above_2048(nrows):
  if not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  with wp.ScopedDevice("cuda:0"):
    capacity = 4096
    h = wp.zeros((1, capacity, capacity), dtype=wp.float64)
    wp.launch(_large_diagonal, dim=nrows, outputs=[h])
    x = wp.array(np.ones((1, capacity), dtype=np.float64), dtype=wp.float64)
    nefc = wp.array([nrows], dtype=int)
    done = wp.array([False], dtype=bool)
    overflow = wp.zeros(1, dtype=int)
    backend = sparse_newton_cusolver.Solver(1, capacity)
    with wp.ScopedCapture() as graph:
      backend.row_solve(nefc, done, h, x, overflow)
    wp.capture_launch(graph.graph)
    diagonal = 2.0 + np.arange(nrows) % 7 * 0.125
    np.testing.assert_allclose(x.numpy()[0, :nrows], 1.0 / diagonal, rtol=1e-6, atol=1e-7)
    assert not np.any(overflow.numpy())


def test_compact_cuda_schur_preserves_full_row_direction():
  if not wp.is_cuda_available() or not wp.is_conditional_graph_supported():
    pytest.skip("CUDA conditional graphs unavailable")
  with wp.ScopedDevice("cuda:0"):
    # Omit nonconsecutive rows across multiple scan tiles. Nonzero couplings
    # in the original Gram still vanish only for rows with zero W support.
    n = 267
    mask = np.arange(n) % 7 != 3
    weights_np = np.where(mask, 0.75 + np.arange(n) % 5 / 8.0, 0.0).astype(np.float32)
    indices_np = np.full((1, n, 6), -1, dtype=np.int32)
    indices_np[0, mask, 0] = np.arange(n, dtype=np.int32)[mask]
    weights_full = np.zeros((1, n, 6), dtype=np.float32)
    weights_full[0, :, 0] = weights_np
    weights = wp.array(weights_full, dtype=float)
    indices = wp.array(indices_np, dtype=int)
    v = np.linspace(-0.01, 0.02, n)
    gram_np = 1.5 * np.eye(n) + np.outer(v, v)
    jz_np = np.linspace(0.2, 1.2, n)
    gram = wp.array(gram_np[None], dtype=wp.float64)
    jz = wp.array(jz_np[None], dtype=wp.float64)
    nefc = wp.array([n], dtype=int)
    done = wp.array([False], dtype=bool)
    count = wp.empty(1, dtype=int)
    rows = wp.empty((1, n), dtype=int)
    inverse = wp.empty_like(rows)
    h = wp.empty((1, n, n), dtype=wp.float64)
    coeff = wp.empty((1, n), dtype=wp.float64)
    beta = wp.empty_like(coeff)
    row_types = wp.full((1, n), int(types.ConstraintType.EQUALITY), dtype=int)
    overflow = wp.zeros(1, dtype=int)
    backend = sparse_newton_cusolver.Solver(1, n)

    def update():
      wp.launch_tiled(
        solver._compact_schur_rows, dim=1, inputs=[nefc, done, indices], outputs=[rows, inverse, count], block_dim=128,
      )
      wp.launch(
        solver._sparse_newton_schur_cuda(True), dim=(1, 48, 256),
        inputs=[count, done, rows, indices, weights, gram, jz, 48], outputs=[h, coeff], block_dim=256,
      )
      backend.row_solve(count, done, h, coeff, overflow)
      wp.launch(
        solver._sparse_newton_beta, dim=(1, n),
        inputs=[nefc, done, indices, weights, coeff, row_types, None, None, None, n, inverse, True],
        outputs=[beta],
      )

    update()
    with wp.ScopedCapture() as graph:
      update()
    wp.capture_launch(graph.graph)
    w = weights_np.astype(np.float64)
    expected = w * np.linalg.solve(np.eye(n) + w[:, None] * gram_np * w[None], w * jz_np)
    np.testing.assert_allclose(beta.numpy()[0], expected, atol=1e-12, rtol=1e-12)
    assert not np.any(overflow.numpy())


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_sparse_support_sums_duplicate_jacobian_columns(device):
  if device.startswith("cuda") and not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  with wp.ScopedDevice(device):
    nefc = wp.array([1], dtype=int)
    rownnz = wp.array([[4]], dtype=int)
    rowadr = wp.array([[0]], dtype=int)
    colind = wp.array([[[64, 0, 32, 64]]], dtype=int)
    jac = wp.array([[[1.0, 2.0, 3.0, 4.0]]], dtype=float)
    factor_nnz = wp.array(np.ones(65, dtype=np.int32), dtype=int)
    factor_adr = wp.array(np.arange(65, dtype=np.int32), dtype=int)
    factor_col = wp.array(np.arange(65, dtype=np.int32), dtype=int)
    columns = wp.zeros((1, 1, 65), dtype=int)
    values = wp.zeros((1, 1, 65), dtype=wp.float64)
    counts = wp.zeros((1, 1), dtype=int)
    overflow = wp.zeros(1, dtype=int)
    wp.launch(
      solver._sparse_newton_support,
      dim=(1, 1),
      inputs=[nefc, rownnz, rowadr, colind, jac, factor_nnz, factor_adr, factor_col],
      outputs=[columns, values, counts, overflow],
    )
    np.testing.assert_array_equal(columns.numpy()[0, 0, :3], [0, 32, 64])
    np.testing.assert_array_equal(values.numpy()[0, 0, :3], [2.0, 3.0, 5.0])
    np.testing.assert_array_equal(counts.numpy(), [[3]])
    assert not np.any(overflow.numpy())


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_sparse_column_gather_handles_descending_and_duplicate_columns(device):
  if device.startswith("cuda") and not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  with wp.ScopedDevice(device):
    rows = [np.arange(65), np.arange(64, -1, -1), [64, 0, 32, 64], [63, 32, 32, 0], [0, 3, 2]]
    lengths = list(map(len, rows))
    nrows, nv = len(rows), 65
    colind = np.concatenate(rows)
    values = np.arange(1, len(colind) + 1, dtype=np.float32)
    weights = np.array([1, -2, 4, 8, -16], dtype=np.float64)
    expected = np.zeros(nv, dtype=np.float32)
    np.add.at(expected, colind, values * np.repeat(weights, lengths))

    nefc = wp.array([nrows], dtype=int)
    arrays = [
      nefc,
      nrows,
      wp.array([lengths], dtype=int),
      wp.array([np.cumsum([0, *lengths[:-1]])], dtype=int),
      wp.array([[colind]], dtype=int),
    ]
    counts = wp.zeros((1, nv), dtype=int)
    offset = wp.empty_like(counts)
    cursor = wp.zeros_like(counts)
    entries = wp.empty((1, len(colind)), dtype=wp.vec2i)
    if device.startswith("cuda"):
      wp.launch(solver._sparse_newton_csc_count_rows_cuda, (1, 2, 32), [*arrays, 2], [counts], block_dim=32)
    else:
      wp.launch(solver._sparse_newton_csc_count_rows, (1, nrows), arrays, [counts])
    wp.utils.array_scan(counts[0], offset[0], False)
    if device.startswith("cuda"):
      wp.launch(solver._sparse_newton_csc_scatter_cuda, (1, 2, 32), [*arrays, offset, 2], [cursor, entries], block_dim=32)
      wp.launch(
        solver._sparse_newton_csc_sort_cuda, (1, 2, 128), [nefc, nrows, counts, offset, nv, 2], [entries], block_dim=128
      )
    else:
      wp.launch(solver._sparse_newton_csc_scatter, (1, nrows), [*arrays, offset], [cursor, entries])
      wp.launch(solver._sparse_newton_csc_sort, (1, nv), [nefc, nrows, counts, offset], [entries])

    out = wp.empty((1, nv), dtype=float)
    wp.launch(
      solver._sparse_newton_jtb,
      (1, nv),
      [
        nefc, wp.zeros(1, dtype=bool), *arrays[2:], wp.array([[values]], dtype=float),
        wp.array([weights], dtype=wp.float64), counts, offset, entries,
      ],
      [out],
    )
    np.testing.assert_array_equal(out.numpy()[0], expected)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_row_metric_keeps_tendon_coupling_to_an_awake_tree(device):
  if device.startswith("cuda") and not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  with wp.ScopedDevice(device):
    # Tendon 0 is wholly asleep; tendon 1 shares an awake DOF and must
    # include the sleeping DOF in its dot product.
    inputs = [
      wp.array([1, 2], dtype=int),
      wp.array([0, 1], dtype=int),
      wp.array([0, 1, 2], dtype=int),
      wp.array([1, 2], dtype=int),
      wp.array([(0, -1), (1, 2)], dtype=wp.vec2i),
      wp.array([1], dtype=int),
      wp.array([[0, 0, 1]], dtype=int),
      wp.array([[1.0, 2.0, 4.0]], dtype=float),
      wp.array([[2.0, 0.5]], dtype=float),
      wp.array([[3.0, 5.0, 7.0]], dtype=float),
      wp.zeros(1, dtype=bool),
    ]
    out = wp.zeros((1, 3), dtype=wp.float64)
    wp.launch(derivative._eff_mul_add_tendon64(True, True), (1, 2), inputs, [out])
    np.testing.assert_array_equal(out.numpy(), [[0.0, 38.0, 76.0]])


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_row_curvature_uses_discrete_contact_impedance(device):
  if device.startswith("cuda") and not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  with wp.ScopedDevice(device):
    nefc = wp.array([3], dtype=int)
    done = wp.array([False], dtype=bool)
    friction = np.array([[0.5, 0.3, 0.0, 0.0, 0.0]], dtype=np.float32)
    D = np.array([[8.0, 2.0, 2.0]], dtype=np.float32)
    residual = np.array([[-0.5, 0.3, -0.4]], dtype=np.float32)
    indices = wp.empty((1, 3, 6), dtype=int)
    weights = wp.empty((1, 3, 6), dtype=float)
    wp.launch(
      solver._sparse_newton_curvature,
      dim=(1, 3, 6),
      inputs=[
        nefc, done, wp.array(friction, dtype=types.vec5), wp.array([3], dtype=int),
        wp.array([[0, 1, 2]], dtype=int), wp.array([[0, 0, 0]], dtype=int),
        wp.array([[int(types.ConstraintState.CONE)] * 3], dtype=int), wp.array(D, dtype=float),
        wp.array(residual, dtype=float),
      ],
      outputs=[indices, weights],
    )
    W = np.zeros((3, 3))
    for row, (columns, values) in enumerate(zip(indices.numpy()[0], weights.numpy()[0])):
      for col, value in zip(columns, values):
        if col >= 0:
          W[row, col] += value
    f = friction[0, :2].astype(np.float64)
    r = residual[0].astype(np.float64)
    mu = f[0] * np.sqrt(D[0, 0] / D[0, 1])
    tangent = np.linalg.norm(f * r[1:])
    grad_t = np.r_[0.0, f * f * r[1:] / tangent]
    hess_t = np.diag(np.r_[0.0, f * f / tangent]) - np.outer(grad_t, grad_t) / tangent
    grad_gap = np.array([mu, 0.0, 0.0]) - mu * grad_t
    dm = D[0, 0] / (mu * mu * (1.0 + mu * mu))
    expected = dm * (np.outer(grad_gap, grad_gap) - mu * (mu * r[0] - mu * tangent) * hess_t)
    np.testing.assert_allclose(W.T @ W, expected, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_row_newton_with_sleep_matches_awake_and_keeps_asleep_zero(device):
  if device.startswith("cuda") and not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  with wp.ScopedDevice(device):
    mjm = _model(260)
    mjm.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_SLEEP)
    velocity = np.zeros(mjm.nv, dtype=np.float32)
    velocity[0] = 0.15
    velocity[1] = -0.1
    native = _native_forward(mjm, velocity)
    assert native.nefc > 3

    m = mjw.put_model(mjm)
    reference = _dense_forward(mjm, m, velocity)
    d = mjw.make_data(mjm, nworld=1, nconmax=8, njmax=32, njmax_nnz=256)
    assert sparse_newton_cusolver.use_row_newton(m, d)
    assert solver.create_solver_context(m, d).h.shape[1] == 0

    # Put trees 2..nv-1 to sleep via self-cycles in tree_asleep while trees 0 and 1 stay awake.
    asleep = np.arange(mjm.ntree, dtype=np.int32)[None]
    asleep[0, 0] = -1
    asleep[0, 1] = -1
    d.tree_asleep.assign(asleep)
    sleep.update_sleep(m, d)
    d.qvel.assign(velocity[None])
    mjw.forward(m, d)

    qacc = d.qacc.numpy()[0]
    qfrc = d.qfrc_constraint.numpy()[0]
    tree_awake = d.tree_awake.numpy()[0]
    assert tree_awake[0] == 1 and tree_awake[1] == 1
    np.testing.assert_array_equal(tree_awake[2:], 0)
    np.testing.assert_allclose(qacc[:2], reference.qacc.numpy()[0, :2], atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(qfrc[:2], reference.qfrc_constraint.numpy()[0, :2], atol=1e-4, rtol=1e-4)
    np.testing.assert_array_equal(qacc[2:], 0.0)
    np.testing.assert_array_equal(qfrc[2:], 0.0)
    assert not np.any(d.overflow.numpy())

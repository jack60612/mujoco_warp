import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import saved_entry_parity

from saved_entry_objective import SavedObjective
from saved_entry_parity import SAMPLES
from saved_entry_parity import METRIC_INPUTS
from saved_entry_parity import native_start_values
from saved_entry_parity import solver_converged
from saved_entry_parity import summarize
from saved_entry_parity import validate_entry_inputs


def sample(objective=10.0, **changes):
  result = {
    "objective": objective, "scaled_residual_f64": 1e-9,
    "grad_dot": 1e-20, "scale": 1.0, "decrement": 1e-12,
    "improvement": 1e-12, "alpha": 1.0, "done": True,
    "qacc_finite": True, "overflow": 0, "niter": 20,
  }
  result.update(changes)
  return result


def groups():
  return [sample() for _ in range(SAMPLES)], [sample() for _ in range(SAMPLES)]


@pytest.mark.parametrize(("provided", "expected"), [(True, 7.0), (False, 9.0)])
def test_production_inverse_is_not_overwritten(provided, expected):
  model = SimpleNamespace(efm_inverse_offsets_host=[0])
  data = SimpleNamespace(
    efm_qH64=np.array([2.0]), efm_qHLD64=np.array([0.0]),
    qHDiagInv64=np.array([0.0]), efm_inverse64=np.array([[0.0]]),
  )

  def factor(m, d, matrix, result, diag, layout):
    d.efm_inverse64[:] = 7.0
    return provided

  def inverse(m, d):
    d.efm_inverse64[:] = 9.0

  mass64 = SimpleNamespace(factor_effective=factor, factor_sparse=factor, factor_inverse=inverse)
  smooth = SimpleNamespace(_sparse_layout=lambda m, coupled: None)
  saved_entry_parity._prepare_metric(model, data, mass64, smooth, True)
  assert data.efm_inverse64[0, 0] == expected


def test_nonzero_worker_exit_after_last_sample_fails_and_reaps_both():
  def start(code):
    return subprocess.Popen([sys.executable, "-u", "-c", code], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

  bad = start('import sys; sys.stdin.readline(); print("PARITY_STOPPED", flush=True); sys.exit(7)')
  good = start('import sys; sys.stdin.readline(); print("PARITY_STOPPED", flush=True)')
  with pytest.raises(RuntimeError, match="status 7"):
    saved_entry_parity._shutdown_workers([bad, good])
  assert bad.returncode == 7
  assert good.returncode == 0


def test_worker_exit_before_shutdown_fails_even_when_exit_zero():
  worker = subprocess.Popen([sys.executable, "-c", "pass"], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
  worker.wait(timeout=10)
  with pytest.raises(RuntimeError, match="without acknowledging stop"):
    saved_entry_parity._shutdown_workers([worker])


def test_each_solve_must_converge_even_if_quantiles_pass():
  a, b = groups()
  b[23] = sample(objective=100.0, grad_dot=1, decrement=1, improvement=0, alpha=0)
  result = summarize(a, b, 1e-8, 500)
  assert not result["passed"]
  assert result["bad_b"] == [23]
  assert result["quantiles_b"][4] == 10.0


@pytest.mark.parametrize("changes", [
  {"overflow": 1}, {"done": False}, {"qacc_finite": False}, {"niter": 501},
  {"grad_dot": np.nan}, {"scaled_residual_f64": np.inf}, {"decrement": -1},
  {"grad_dot": 1, "decrement": 1, "improvement": 0, "alpha": 0},
])
def test_invalid_or_unconverged_solves_fail(changes):
  assert not solver_converged(sample(**changes), 1e-8, 500)


def test_native_accuracy_criteria_are_individual():
  assert solver_converged(sample(grad_dot=1e-20, decrement=1, improvement=1), 1e-8, 500)
  assert solver_converged(sample(grad_dot=1, decrement=1e-12, improvement=1), 1e-8, 500)
  assert solver_converged(sample(grad_dot=1, decrement=1, improvement=1e-12), 1e-8, 500)
  assert not solver_converged(sample(grad_dot=1, decrement=1, improvement=1), 1e-8, 500)


def test_predeclared_count_and_iteration_range_are_enforced():
  a, b = groups()
  assert summarize(a, b, 1e-8, 500)["passed"]
  assert not summarize(a, b[:-1], 1e-8, 500)["passed"]
  b[0] = sample(niter=19)
  assert not summarize(a, b, 1e-8, 500)["passed"]


def test_iteration_reduction_uses_only_the_old_maximum():
  a, b = groups()
  b[0] = sample(niter=0)
  assert summarize(a, b, 1e-8, 500, iteration_reducing_change=True)["passed"]
  b[1] = sample(niter=21)
  assert not summarize(a, b, 1e-8, 500, iteration_reducing_change=True)["passed"]
  b[1] = sample(niter=10, grad_dot=1, decrement=1, improvement=0, alpha=0)
  assert not summarize(a, b, 1e-8, 500, iteration_reducing_change=True)["passed"]


def test_native_start_requires_matching_current_entry_and_prior_state():
  state = {
    "qacc_constraint": np.zeros((1, 2)),
    "qacc_warmstart": np.zeros((1, 2)),
    "solver_niter": np.zeros(1, dtype=int),
  }
  entry = {
    "metadata_json": np.array('{"model.nv": 2}'),
    "data.qacc_smooth": np.array([[3.0, 4.0]]),
    "data.nf": np.array([0]),
  }
  with pytest.raises(KeyError):
    native_start_values(state, {k: v for k, v in entry.items() if k != "data.qacc_smooth"})
  with pytest.raises(ValueError, match="qacc_constraint"):
    native_start_values({**state, "qacc_constraint": np.zeros((1, 3))}, entry)


def test_incomplete_solver_entry_or_metric_cannot_be_replayed():
  entry = {key: np.zeros(1) for key in ("data.ne", "data.nf", "data.nacon", "data.contact.efc_address")}
  metric = {"data." + name: np.zeros(1) for name in METRIC_INPUTS}
  with pytest.raises(ValueError, match="data.nacon"):
    validate_entry_inputs({k: v for k, v in entry.items() if k != "data.nacon"}, metric, [])
  with pytest.raises(ValueError, match="data.M"):
    validate_entry_inputs(entry, {k: v for k, v in metric.items() if k != "data.M"}, [])
  with pytest.raises(ValueError, match="data.cinert"):
    validate_entry_inputs(entry, metric, ["cinert"])


def test_separate_metric_must_match_captured_effective_matrix():
  entry = {key: np.zeros(1) for key in ("data.ne", "data.nf", "data.nacon", "data.contact.efc_address")}
  entry["data.efm_qH64"] = np.array([[1.0, 2.0]])
  metric = {"data." + name: np.zeros(1) for name in METRIC_INPUTS}
  metric["data.efm_qH64"] = np.array([[1.0, 3.0]])
  with pytest.raises(ValueError, match="exact effective metric"):
    validate_entry_inputs(entry, metric, [])


def test_objective_quantiles_and_zero_iqr_range_fallback():
  a, b = groups()
  a[-1] = sample(objective=15.0)
  b[:] = [sample(objective=15.0) for _ in b]
  result = summarize(a, b, 1e-8, 500)
  assert result["allowance"] == 5.0
  assert result["passed"]
  b[:] = [sample(objective=15.1) for _ in b]
  assert not summarize(a, b, 1e-8, 500)["passed"]


def test_median_and_p90_are_separate_requirements():
  a = [sample(objective=float(i)) for i in range(SAMPLES)]
  b = [sample(objective=60.0) for _ in range(SAMPLES)]
  result = summarize(a, b, 1e-8, 500)
  assert result["quantiles_b"][2] > result["quantiles_a"][2] + result["allowance"]
  assert result["quantiles_b"][4] <= result["quantiles_a"][4] + result["allowance"]
  assert not result["passed"]
  b = [sample(objective=0.0) for _ in range(SAMPLES - 7)] + [sample(objective=200.0) for _ in range(7)]
  result = summarize(a, b, 1e-8, 500)
  assert result["quantiles_b"][2] <= result["quantiles_a"][2] + result["allowance"]
  assert result["quantiles_b"][4] > result["quantiles_a"][4] + result["allowance"]
  assert not result["passed"]


def test_failed_solve_gives_nonzero_campaign_exit(tmp_path, monkeypatch, capsys):
  model = tmp_path / "model.mjb"
  model.write_bytes(b"model")
  for tick in (0, 5):
    (tmp_path / f"state-{tick}").write_bytes(b"state")
    values = {key: np.zeros(1) for key in ("data.ne", "data.nf", "data.nacon", "data.contact.efc_address")}
    values.update({"data." + name: np.zeros(1) for name in METRIC_INPUTS})
    with (tmp_path / f"entry-{tick}").open("wb") as file:
      np.savez(file, **values)
  monkeypatch.setattr(saved_entry_parity, "overlay_revisions", lambda *args: {})

  def compare(args, tick, output):
    a, b = groups()
    if tick == 5:
      b[0] = sample(grad_dot=1, decrement=1, improvement=0, alpha=0)
    return summarize(a, b, args.tolerance, args.max_iterations)

  monkeypatch.setattr(saved_entry_parity, "run_tick", compare)
  output = tmp_path / "campaign"
  monkeypatch.setattr(sys, "argv", [
    "saved_entry_parity", "--model", str(model), "--output", str(output),
    "--state-template", str(tmp_path / "state-{tick}"), "--entry-template", str(tmp_path / "entry-{tick}"),
    "--ticks", "0", "5", "--baseline-overlay", "a", "--baseline-constraints", "a",
    "--candidate-overlay", "b", "--candidate-constraints", "b",
  ])
  assert saved_entry_parity.main() == 1
  printed = capsys.readouterr().out
  assert "TICK 0 PASS" in printed
  assert "TICK 5 FAIL" in printed
  assert "CAMPAIGN FAIL" in printed


def test_saved_objective_and_residual_from_constraints():
  snapshot = {
    "metadata_json": np.array('{"model.nv": 2}'),
    "model.efm_qH_rowadr": np.array([0, 1]),
    "model.efm_qH_rownnz": np.array([1, 2]),
    "model.efm_qH_colind": np.array([0, 0, 1]),
    "data.efm_qH64": np.array([[2.0, 1.0, 3.0]]),
    "data.nefc": np.array([1]),
    "data.efc.J_rowadr": np.array([[0]]),
    "data.efc.J_rownnz": np.array([[2]]),
    "data.efc.J_colind": np.array([[[0, 1]]]),
    "data.efc.J": np.array([[[1.0, -1.0]]]),
    "data.efc.D": np.array([[4.0]]),
    "data.efc.type": np.array([[0]]),
    "data.efc.id": np.array([[0]]),
    "data.efc.aref": np.array([[0.5]]),
    "data.efc.frictionloss": np.array([[0.0]]),
    "data.contact.friction": np.empty((0, 5)),
    "data.contact.dim": np.empty(0, dtype=int),
    "model.opt.impratio_invsqrt": np.array([1.0]),
    "data.qfrc_smooth": np.array([[3.0, -2.0]]),
  }
  objective, gradient = SavedObjective(snapshot).evaluate([1.0, 2.0])
  # Mx=(4,7), Jx-aref=-1.5, cost=9.0-(-1.0)+4.5.
  assert objective == pytest.approx(14.5)
  np.testing.assert_allclose(gradient, [-5.0, 15.0])

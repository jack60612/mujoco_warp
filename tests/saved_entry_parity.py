#!/usr/bin/env python3
"""Compare production Newton solvers on fixed, captured single-world solver entries.

Each new output directory declares all ticks and exactly 60 samples per side before
sampling. Existing campaign directories are never resumed or extended. Inputs are an
MJB, a state template and an entry template containing ``{tick}``; entry files must
contain the sparse discrete-elliptic arrays captured by the Newton replay harness.
Both overlay directories must match their corresponding farm constraints files.
"""

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

from saved_entry_objective import SavedObjective

SAMPLES = 60
METRIC_INPUTS = (
  "M", "efm_diag", "efm_ts", "efm_as", "ten_J", "actuator_moment",
  "moment_rownnz", "moment_rowadr", "moment_colind",
)
PACKAGES = {
  "mujoco-warp": "mujoco_warp",
  "newton": "newton",
  "mujoco-usd-converter": "mujoco_usd_converter",
}


def solver_converged(sample, tolerance, max_iterations):
  """Require a finite, non-overflowing solve meeting a native accuracy stop.

  These are Newton's scaled gradient, model-decrement, and positive improvement
  tests at its configured tolerance. A zero line-search step alone is not an
  accuracy certificate. The float64 reconstructed gradient is also required to
  be finite and is reported separately, not substituted for the native tests.
  """
  names = ("objective", "scaled_residual_f64", "grad_dot", "scale", "decrement", "improvement", "alpha")
  if not all(np.isfinite(sample[name]) for name in names):
    return False
  scale = sample["scale"]
  if (
    not sample["done"]
    or not sample["qacc_finite"]
    or sample["overflow"] != 0
    or not 0 <= sample["niter"] <= max_iterations
    or scale <= 0
    or sample["grad_dot"] < 0
    or sample["decrement"] < 0
  ):
    return False
  gradient = scale * np.sqrt(sample["grad_dot"])
  model_improvement = 0.5 * scale * sample["decrement"]
  improvement = scale * sample["improvement"]
  return bool(
    gradient < tolerance
    or model_improvement < tolerance
    or 0 < improvement < tolerance
  )


def summarize(a, b, tolerance, max_iterations, *, iteration_reducing_change=False):
  """Apply the predeclared distribution and individual convergence rules."""
  out = {"count_a": len(a), "count_b": len(b), "passed": False}
  if len(a) != SAMPLES or len(b) != SAMPLES:
    out["reason"] = "wrong sample count"
    return out
  bad_a = [i for i, s in enumerate(a) if not solver_converged(s, tolerance, max_iterations)]
  bad_b = [i for i, s in enumerate(b) if not solver_converged(s, tolerance, max_iterations)]
  out.update(bad_a=bad_a, bad_b=bad_b)
  if not all(np.isfinite(s["objective"]) for s in a + b):
    out["reason"] = "nonfinite objective"
    return out
  qa, qb = (np.quantile([s["objective"] for s in group], [0, .25, .5, .75, .9, 1]) for group in (a, b))
  spread = float(qa[3] - qa[1])
  if spread == 0:
    spread = float(qa[5] - qa[0])
  ia = [int(s["niter"]) for s in a]
  ib = [int(s["niter"]) for s in b]
  out.update(
    quantiles_a=qa.tolist(), quantiles_b=qb.tolist(), allowance=spread,
    iterations_a=[min(ia), max(ia)], iterations_b=[min(ib), max(ib)],
    max_scaled_residual_f64_a=max(s["scaled_residual_f64"] for s in a),
    max_scaled_residual_f64_b=max(s["scaled_residual_f64"] for s in b),
    max_scaled_gradient_a=max(s["scale"] * np.sqrt(max(0, s["grad_dot"])) for s in a),
    max_scaled_gradient_b=max(s["scale"] * np.sqrt(max(0, s["grad_dot"])) for s in b),
    max_scaled_model_improvement_a=max(0.5 * s["scale"] * s["decrement"] for s in a),
    max_scaled_model_improvement_b=max(0.5 * s["scale"] * s["decrement"] for s in b),
    iteration_policy="upper-bound" if iteration_reducing_change else "baseline-range",
  )
  out["passed"] = bool(
    not bad_a and not bad_b
    and qb[2] <= qa[2] + spread and qb[4] <= qa[4] + spread
    and (iteration_reducing_change or min(ib) >= min(ia)) and max(ib) <= max(ia)
  )
  return out


def sha256(path):
  digest = hashlib.sha256()
  with Path(path).open("rb") as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b""):
      digest.update(block)
  return digest.hexdigest()


def overlay_revisions(overlay, constraints):
  text = Path(constraints).read_text()
  revisions = {}
  for package, stem in PACKAGES.items():
    match = re.search(rf"^{re.escape(package)}\s*@\s*git\+\S+@([0-9a-f]{{40}})\s*$", text, re.MULTILINE)
    if not match:
      raise ValueError(f"missing commit pin for {package} in {constraints}")
    records = list(Path(overlay).glob(f"{stem}-*.dist-info/direct_url.json"))
    if len(records) != 1:
      raise ValueError(f"expected one {package} direct_url.json in {overlay}, got {len(records)}")
    actual = json.loads(records[0].read_text())["vcs_info"]["commit_id"]
    if actual != match.group(1):
      raise ValueError(f"{package} overlay {actual} does not match pin {match.group(1)}")
    revisions[package] = actual
  return revisions


def native_start_values(state, entry):
  """Validate the actual pre-solve state required to compare initialization."""
  nv = int(json.loads(str(entry["metadata_json"]))["model.nv"])
  values = {
    "qacc_smooth": entry["data.qacc_smooth"],
    "nf": entry["data.nf"],
    "qacc_constraint": state["qacc_constraint"],
    "qacc_warmstart": state["qacc_warmstart"],
    "solver_niter": state["solver_niter"],
  }
  for name, value in values.items():
    expected = (1,) if name in ("nf", "solver_niter") else (1, nv)
    if value.shape != expected:
      raise ValueError(f"invalid native start {name}: expected {expected}, got {value.shape}")
  return values


def validate_entry_inputs(entry, metric, extra_fields):
  """Reject incomplete entries instead of silently recomputing solver inputs."""
  for key in ("data.ne", "data.nf", "data.nacon", "data.contact.efc_address"):
    if key not in entry:
      raise ValueError(f"saved entry is missing {key}")
  for name in dict.fromkeys((*METRIC_INPUTS, *extra_fields)):
    if "data." + name not in metric:
      raise ValueError(f"saved metric inputs are missing data.{name}")
  if metric is not entry:
    if "data.efm_qH64" not in metric or not np.array_equal(metric["data.efm_qH64"], entry["data.efm_qH64"]):
      raise ValueError("separate metric inputs do not have the entry's exact effective metric")


def _prepare_metric(m, d, mass64, smooth, refactor):
  inverse_ready = False
  if refactor:
    factor = getattr(mass64, "factor_effective", mass64.factor_sparse)
    inverse_ready = bool(factor(m, d, d.efm_qH64, d.efm_qHLD64, d.qHDiagInv64, smooth._sparse_layout(m, True)))
  # Older pinned forks solve directly from qHLD and have no inverse API.
  if not inverse_ready and hasattr(mass64, "factor_inverse") and m.efm_inverse_offsets_host and d.efm_inverse64.shape[1]:
    mass64.factor_inverse(m, d)


def worker(args):
  import mujoco
  import mujoco_warp as mjw
  import warp as wp
  from mujoco_warp._src import mass64
  from mujoco_warp._src import smooth
  from mujoco_warp._src import solver

  module = Path(mjw.__file__).resolve()
  if not module.is_relative_to(Path(args.overlay).resolve()):
    raise RuntimeError(f"wrong MuJoCo-Warp imported: {module}")
  entry = np.load(args.entry)
  state = np.load(args.state)
  model = mujoco.MjModel.from_binary_path(args.model)
  model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
  model.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
  model.opt.iterations = args.max_iterations
  model.opt.tolerance = args.tolerance
  cpu = mujoco.MjData(model)
  for name in ("qpos", "qvel", "ctrl", "act", "qacc_warmstart"):
    getattr(cpu, name)[:] = state[name][0]
  mujoco.mj_forward(model, cpu)
  wm = mjw.put_model(model)
  if wm.nv != int(json.loads(str(entry["metadata_json"]))["model.nv"]):
    raise ValueError("model DOF count differs from saved entry")
  for name in ("efm_qH_rowadr", "efm_qH_rownnz", "efm_qH_colind"):
    if not np.array_equal(getattr(wm, name).numpy(), entry["model." + name]):
      raise ValueError(f"model effective-metric layout differs from saved entry: {name}")
  if not np.array_equal(wm.opt.impratio_invsqrt.numpy(), entry["model.opt.impratio_invsqrt"]):
    raise ValueError("model contact impedance ratio differs from saved entry")
  wd = mjw.put_data(model, cpu, njmax=args.njmax, nconmax=args.nconmax)
  wd.qacc_warmstart.assign(state["qacc_warmstart"])
  native_sources = {}
  if args.native_initial_qacc:
    for name, value in native_start_values(state, entry).items():
      target = getattr(wd, name)
      native_sources[name] = wp.array(value, dtype=target.dtype, shape=target.shape, device=target.device)
      wp.copy(target, native_sources[name])
  if int(wm.opt.deterministic) != 0 or not wd.qacc.device.is_cuda:
    raise RuntimeError("campaign requires production atomic CUDA mode")
  if not solver._use_sparse_newton(wm, wd):
    raise RuntimeError("production dispatch did not select sparse Newton for this entry")

  fields = {
    "data.": (wd, ("efm_qH64", "efm_qHLD64", "qHDiagInv64", "ne", "nf", "nefc", "nacon", "qfrc_smooth", "qacc")),
    "data.efc.": (wd.efc, ("J_rowadr", "J_rownnz", "J_colind", "J", "D", "type", "id", "aref", "frictionloss")),
    "data.contact.": (wd.contact, ("friction", "dim", "efc_address")),
  }
  sources = {}
  for prefix, (obj, names) in fields.items():
    for name in names:
      target = getattr(obj, name)
      value = entry[prefix + name]
      # The discrete solver replaces qfrc_smooth with an nv_pad buffer before
      # init_context. All other arrays retain their outer Data shape.
      shape = value.shape if prefix == "data." and name == "qfrc_smooth" else target.shape
      if name != "qfrc_smooth" and tuple(value.shape) != tuple(target.numpy().shape):
        raise ValueError(f"entry shape mismatch for {prefix + name}: {value.shape} vs {target.numpy().shape}")
      sources[prefix + name] = wp.array(value, dtype=target.dtype, device=target.device, shape=shape)
  separate_metric = args.metric_input and Path(args.metric_input).resolve() != Path(args.entry).resolve()
  metric = np.load(args.metric_input) if separate_metric else entry
  validate_entry_inputs(entry, metric, args.metric_input_fields)
  metric_sources = {}
  for name in dict.fromkeys((*METRIC_INPUTS, *args.metric_input_fields)):
    target = getattr(wd, name)
    value = metric["data." + name]
    if tuple(value.shape) != tuple(target.numpy().shape):
      raise ValueError(f"saved metric shape mismatch for data.{name}: {value.shape} vs {target.numpy().shape}")
    metric_sources[name] = wp.array(value, dtype=target.dtype, device=target.device, shape=target.shape)
  original = solver.init_context
  context = None
  check_start = False

  def restore(m, d, ctx, grad=True, compact=False):
    nonlocal context, check_start
    for prefix, (_, names) in fields.items():
      obj = d if prefix == "data." else d.efc if prefix == "data.efc." else d.contact
      for name in names:
        if args.native_initial_qacc and prefix == "data." and name == "qacc":
          continue
        target = getattr(obj, name)
        source = sources[prefix + name]
        if target.shape != source.shape:
          raise ValueError(f"solver entry shape mismatch for {prefix + name}: {source.shape} vs {target.shape}")
        wp.copy(target, source)
    for name, source in metric_sources.items():
      wp.copy(getattr(d, name), source)
    if check_start:
      np.testing.assert_array_max_ulp(d.qacc.numpy(), entry["data.qacc"], maxulp=4)
      check_start = False
    _prepare_metric(m, d, mass64, smooth, args.refactor_metric)
    context = ctx
    original(m, d, ctx, grad=grad, compact=compact)

  solver.init_context = restore
  mjw.forward(wm, wd)
  wp.synchronize()
  if context is None:
    raise RuntimeError("did not capture Newton solver context")
  print("PARITY_READY " + json.dumps({"module": str(module), "nv": wm.nv, "nefc": int(entry["data.nefc"][0])}), flush=True)
  for line in sys.stdin:
    command = line.strip()
    if command == "stop":
      print("PARITY_STOPPED", flush=True)
      break
    index = int(command)
    if args.native_initial_qacc:
      for name, source in native_sources.items():
        wp.copy(getattr(wd, name), source)
      check_start = args.label == "A" and index == 0
    for name in ("ne", "nf", "nefc", "nacon"):
      wp.copy(getattr(wd, name), sources["data." + name])
    for name in fields["data.efc."][1]:
      wp.copy(getattr(wd.efc, name), sources["data.efc." + name])
    for name, source in metric_sources.items():
      wp.copy(getattr(wd, name), source)
    wd.overflow.zero_()
    solver._solve(wm, wd, context)
    wp.synchronize()
    data = {
      "qacc": wd.qacc.numpy()[0],
      "niter": int(wd.solver_niter.numpy()[0]),
      "overflow": int(wd.overflow.numpy()[0]),
      "done": bool(context.done.numpy()[0]),
      "grad_dot": float(context.grad_dot.numpy()[0]),
      "scale": float(context.inertia_scale.numpy()[0]),
      "decrement": float(context.newton_decrement.numpy()[0]),
      "improvement": float(context.improvement.numpy()[0]),
      "alpha": float(context.alpha.numpy()[0]),
    }
    filename = Path(args.output) / f"{args.label}-{index:02d}.npz"
    with filename.open("xb") as file:
      np.savez(file, **data)
    print("PARITY_RESULT " + json.dumps({"index": index, "file": str(filename)}), flush=True)


def read_event(proc, prefix, label):
  for line in proc.stdout:
    if line.startswith(prefix):
      return json.loads(line[len(prefix):])
    print(f"[{label}] {line}", end="", flush=True)
  raise RuntimeError(f"{label} exited {proc.wait(timeout=30)} before {prefix.strip()}")


def _shutdown_workers(processes):
  failures = []
  for side, proc in zip("AB", processes):
    early = proc.poll() is not None
    try:
      output, _ = proc.communicate(input=None if early else "stop\n", timeout=30)
    except subprocess.TimeoutExpired:
      proc.kill()
      output, _ = proc.communicate()
      failures.append(f"{side} timed out during shutdown")
    if output:
      for line in output.splitlines():
        print(f"[{side}] {line}", flush=True)
    print(f"WORKER_EXIT {side} {proc.returncode}", flush=True)
    if early or "PARITY_STOPPED" not in output.splitlines():
      failures.append(f"{side} exited without acknowledging stop")
    if proc.returncode != 0:
      failures.append(f"{side} exited with status {proc.returncode}")
  if failures:
    raise RuntimeError("; ".join(failures))


def run_tick(args, tick, output):
  entry = Path(args.entry_template.format(tick=tick)).resolve()
  state = Path(args.state_template.format(tick=tick)).resolve()
  metric = Path(args.metric_input_template.format(tick=tick)).resolve() if args.metric_input_template else entry
  with np.load(entry) as snapshot:
    oracle = SavedObjective(snapshot)
  processes = []
  results = [[], []]
  try:
    for label, overlay in (("A", args.baseline_overlay), ("B", args.candidate_overlay)):
      env = os.environ.copy()
      env["PYTHONPATH"] = os.pathsep.join([str(Path(overlay).resolve()), *args.extra_site])
      command = [
        sys.executable, "-u", __file__, "--worker", "--model", args.model,
        "--state", str(state), "--entry", str(entry), "--overlay", str(overlay),
        "--label", label, "--output", str(output), "--njmax", str(args.njmax),
        "--nconmax", str(args.nconmax), "--tolerance", str(args.tolerance),
        "--max-iterations", str(args.max_iterations),
      ]
      command.extend(["--metric-input", str(metric)])
      if args.metric_input_fields:
        command.extend(["--metric-input-fields", *args.metric_input_fields])
      if args.refactor_metric:
        command.append("--refactor-metric")
      if args.native_initial_qacc:
        command.append("--native-initial-qacc")
      proc = subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1)
      processes.append(proc)
      ready = read_event(proc, "PARITY_READY ", label)
      print("READY", tick, label, json.dumps(ready), flush=True)
    for index in range(SAMPLES):
      for side in ((0, 1) if index % 2 == 0 else (1, 0)):
        proc = processes[side]
        proc.stdin.write(f"{index}\n")
        proc.stdin.flush()
        event = read_event(proc, "PARITY_RESULT ", "AB"[side])
        if event["index"] != index:
          raise RuntimeError("worker returned an out-of-order sample")
        with np.load(event["file"]) as sample:
          qacc = sample["qacc"]
          objective, gradient = oracle.evaluate(qacc)
          row = {key: sample[key].item() for key in sample.files if key != "qacc"}
          row.update(objective=objective, qacc_finite=bool(np.isfinite(qacc).all()),
                     scaled_residual_f64=float(np.linalg.norm(gradient) * row["scale"]))
        results[side].append(row)
  finally:
    _shutdown_workers(processes)
  for side, rows in zip("AB", results):
    (output / f"{side}-observations.json").write_text(json.dumps(rows, indent=2, allow_nan=True) + "\n")
  return summarize(*results, args.tolerance, args.max_iterations,
                   iteration_reducing_change=args.iteration_reducing_change)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--model", required=True)
  parser.add_argument("--output", required=True)
  parser.add_argument("--njmax", type=int, default=2048)
  parser.add_argument("--nconmax", type=int, default=2048)
  parser.add_argument("--tolerance", type=float, default=1e-8)
  parser.add_argument("--max-iterations", type=int, default=500)
  parser.add_argument("--refactor-metric", action="store_true",
                      help="refactor the captured metric with each revision before every solve")
  parser.add_argument("--native-initial-qacc", action="store_true",
                      help="initialize from captured smooth/constraint accelerations and prior solve state")
  parser.add_argument("--iteration-reducing-change", action="store_true",
                      help="accept any candidate iteration count no greater than the baseline maximum")
  parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
  parser.add_argument("--state", help=argparse.SUPPRESS)
  parser.add_argument("--entry", help=argparse.SUPPRESS)
  parser.add_argument("--overlay", help=argparse.SUPPRESS)
  parser.add_argument("--label", help=argparse.SUPPRESS)
  parser.add_argument("--metric-input", help=argparse.SUPPRESS)
  parser.add_argument("--state-template", help="saved state path containing {tick}")
  parser.add_argument("--entry-template", help="saved solver entry path containing {tick}")
  parser.add_argument("--metric-input-template", help="optional separate saved metric NPZ path containing {tick}")
  parser.add_argument("--metric-input-fields", nargs="*", default=[],
                      help="additional data field names required by a modified metric factor")
  parser.add_argument("--ticks", nargs="+", type=int)
  parser.add_argument("--baseline-overlay")
  parser.add_argument("--candidate-overlay")
  parser.add_argument("--baseline-constraints")
  parser.add_argument("--candidate-constraints")
  parser.add_argument("--extra-site", action="append", default=[])
  args = parser.parse_args()
  if args.worker:
    worker(args)
    return 0
  for key in ("state_template", "entry_template", "ticks", "baseline_overlay", "candidate_overlay",
              "baseline_constraints", "candidate_constraints"):
    if not getattr(args, key):
      parser.error(f"--{key.replace('_', '-')} is required")
  if len(set(args.ticks)) != len(args.ticks) or "{tick}" not in args.state_template or "{tick}" not in args.entry_template:
    parser.error("ticks must be unique and both templates must contain {tick}")
  if args.metric_input_template and "{tick}" not in args.metric_input_template:
    parser.error("--metric-input-template must contain {tick}")
  if not np.isfinite(args.tolerance) or args.tolerance <= 0 or args.max_iterations <= 0:
    parser.error("invalid solver tolerance or iteration cap")
  pins = {
    "A": overlay_revisions(args.baseline_overlay, args.baseline_constraints),
    "B": overlay_revisions(args.candidate_overlay, args.candidate_constraints),
  }
  files = {"model": str(Path(args.model).resolve())}
  for tick in args.ticks:
    files[f"state_{tick}"] = str(Path(args.state_template.format(tick=tick)).resolve())
    files[f"entry_{tick}"] = str(Path(args.entry_template.format(tick=tick)).resolve())
  for tick in args.ticks:
    if args.metric_input_template:
      files[f"metric_{tick}"] = str(Path(args.metric_input_template.format(tick=tick)).resolve())
    with np.load(files[f"entry_{tick}"]) as entry:
      metric_path = files.get(f"metric_{tick}")
      with (np.load(metric_path) if metric_path else contextlib.nullcontext(entry)) as metric:
        validate_entry_inputs(entry, metric, args.metric_input_fields)
      if args.native_initial_qacc:
        with np.load(files[f"state_{tick}"]) as state:
          native_start_values(state, entry)
  hashes = {name: {"path": path, "sha256": sha256(path)} for name, path in files.items()}
  output = Path(args.output).resolve()
  output.mkdir(parents=True, exist_ok=False)
  manifest = {"ticks": args.ticks, "samples_per_side": SAMPLES, "order": "AB,BA alternating",
              "atomic_cuda": True, "tolerance": args.tolerance, "max_iterations": args.max_iterations,
              "refactor_metric": args.refactor_metric, "njmax": args.njmax, "nconmax": args.nconmax,
              "native_initial_qacc": args.native_initial_qacc, "metric_input_fields": args.metric_input_fields,
              "iteration_reducing_change": args.iteration_reducing_change, "pins": pins, "inputs": hashes}
  (output / "campaign.json").write_text(json.dumps(manifest, indent=2) + "\n")
  print("PREDECLARED", json.dumps(manifest), flush=True)
  passed = True
  for tick in args.ticks:
    tick_output = output / f"tick-{tick}"
    tick_output.mkdir()
    try:
      summary = run_tick(args, tick, tick_output)
    except Exception as exc:
      summary = {"passed": False, "reason": f"{type(exc).__name__}: {exc}"}
    (tick_output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=True) + "\n")
    print("TICK", tick, "PASS" if summary["passed"] else "FAIL", json.dumps(summary, allow_nan=True), flush=True)
    passed &= summary["passed"]
  print("CAMPAIGN", "PASS" if passed else "FAIL", flush=True)
  return 0 if passed else 1


if __name__ == "__main__":
  sys.exit(main())

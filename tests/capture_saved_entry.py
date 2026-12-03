#!/usr/bin/env python3
"""Capture a complete Newton entry from a saved single-world simulation state.

Run under the same pinned atomic-CUDA overlay used for the baseline. Optionally
reuse the starting qacc in a historical entry; all constraint counts, contact
addresses and metric inputs are captured together from this forward evaluation.
"""

import argparse
import json
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from mujoco_warp._src import solver


class Captured(Exception):
  pass


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--model", required=True)
  parser.add_argument("--state", required=True)
  parser.add_argument("--output", required=True)
  parser.add_argument("--overlay", required=True)
  parser.add_argument("--revision", required=True)
  parser.add_argument("--initial-qacc-entry")
  parser.add_argument("--njmax", type=int, default=2048)
  parser.add_argument("--nconmax", type=int, default=2048)
  parser.add_argument("--tolerance", type=float, default=1e-8)
  parser.add_argument("--max-iterations", type=int, default=500)
  args = parser.parse_args()
  overlay = Path(args.overlay).resolve()
  if not Path(mjw.__file__).resolve().is_relative_to(overlay):
    raise RuntimeError(f"unexpected MuJoCo-Warp module {mjw.__file__}")
  records = list(overlay.glob("mujoco_warp-*.dist-info/direct_url.json"))
  if len(records) != 1 or json.loads(records[0].read_text())["vcs_info"]["commit_id"] != args.revision:
    raise RuntimeError("capture overlay does not match the declared MuJoCo-Warp revision")
  output = Path(args.output)
  if output.exists():
    raise FileExistsError(output)
  state = np.load(args.state)
  previous = np.load(args.initial_qacc_entry) if args.initial_qacc_entry else None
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
  wd = mjw.put_data(model, cpu, njmax=args.njmax, nconmax=args.nconmax)
  wd.qacc_warmstart.assign(state["qacc_warmstart"])
  if int(wm.opt.deterministic) != 0 or not wd.qacc.device.is_cuda:
    raise RuntimeError("capture requires production atomic CUDA mode")
  if not solver._use_sparse_newton(wm, wd):
    raise RuntimeError("production dispatch did not select sparse Newton")
  original = solver.init_context

  def capture(m, d, ctx, grad=True, compact=False):
    if previous is not None:
      d.qacc.assign(previous["data.qacc"])
    original(m, d, ctx, grad=grad, compact=compact)
    wp.synchronize()
    values = {"metadata_json": np.asarray(json.dumps({"model.nv": m.nv}))}

    def add(prefix, obj, names):
      for name in names:
        values[prefix + name] = getattr(obj, name).numpy()

    add("model.", m, ("efm_qH_rowadr", "efm_qH_rownnz", "efm_qH_colind"))
    add("model.opt.", m.opt, ("impratio_invsqrt",))
    add("data.", d, (
      "efm_qH64", "efm_qHLD64", "qHDiagInv64", "ne", "nf", "nefc", "nacon", "qfrc_smooth", "qacc",
      "qacc_smooth", "qacc_warmstart", "M", "efm_diag", "efm_ts", "efm_as", "ten_J", "actuator_moment",
      "moment_rownnz", "moment_rowadr", "moment_colind", "cinert", "cdof",
    ))
    add("data.efc.", d.efc, ("J_rowadr", "J_rownnz", "J_colind", "J", "D", "type", "id", "aref", "frictionloss"))
    add("data.contact.", d.contact, ("friction", "dim", "efc_address"))
    add("context.", ctx, ("inertia_scale",))
    with output.open("xb") as file:
      np.savez_compressed(file, **values)
    print("CAPTURED", output, "nv", m.nv, "nefc", values["data.nefc"].tolist(), flush=True)
    raise Captured

  solver.init_context = capture
  try:
    mjw.forward(wm, wd)
  except Captured:
    return
  raise RuntimeError("forward completed without reaching the Newton entry")


if __name__ == "__main__":
  main()

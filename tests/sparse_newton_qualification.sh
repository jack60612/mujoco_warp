#!/usr/bin/env bash
# Run on a scheduled GPU slot, from any cwd. This is deliberately not a pytest test.
set -euo pipefail
FORK=$(cd "$(dirname "$0")/.." && pwd)
FARM=${FARM:-/home/jackn/DevProjects/farm-sim-wt/helios-solver-bench}
OUT=${OUT:?Set OUT to an existing writable evidence directory}
CONTENTION=${CONTENTION:?Describe GPU contention, e.g. exclusive or shared-normal}
CPUS=${FARMSIM_CPUS:-16-31}
cd "$FARM"
export HEADLESS=1 PYTHONUNBUFFERED=1 DISPLAY=${DISPLAY:-:99} OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
source scripts/env.sh
# Validate the farm's pinned package overlay before intentionally shadowing mujoco_warp.
"$ISAACSIM_PATH/python.sh" --no-ros-env -m farmsim.core.sim_packages check cache/sim-python
export PYTHONPATH="$FORK${PYTHONPATH:+:$PYTHONPATH}"
run() { taskset -c "$CPUS" "$ISAACSIM_PATH/python.sh" --no-ros-env -u "$FORK/tests/sparse_newton_qualification.py" "$@"; }
run seed --output "$OUT/seed-sparse-newton.npz" --contention "$CONTENTION" | tee "$OUT/seed-sparse-newton.log"
run harvest --output "$OUT/harvest-sparse-newton.npz" --contention "$CONTENTION" | tee "$OUT/harvest-sparse-newton.log"
# Fresh processes make each captured graph select its own solver. ABBA reduces order bias.
for mode in cg sparse sparse cg; do
  index=$(date +%s%N)
  run seed --throughput "$mode" --steps "${STEPS:-10}" --output "$OUT/unused.npz" --contention "$CONTENTION" | tee "$OUT/seed-control-${index}-${mode}.log"
done

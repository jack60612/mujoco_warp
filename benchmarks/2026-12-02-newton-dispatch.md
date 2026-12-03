# Newton linear-solver dispatch — 2 December 2026

Newton uses contact-row Schur solves for a single world with at least 1,024 DOFs when the discrete elliptic model has a sparse Jacobian and its coupled metric is exact. All other models use MuJoCo-Warp's Cholesky solve. The existing in-pattern inverse uses the same 1,024-DOF bound. This preserves the production large-tree path and keeps the fruiting wall and smaller models on Cholesky; it does not claim that 1,024 is a measured performance crossover.

The full-matrix cuSOLVER experiment and the DOF-space fallback are not used. If a contact-row workspace is too small, `NEWTON_ROWS` identifies the affected world and the diagnostic reports `newton_row_capacity`. A caller can allocate more rows, up to `njmax`, including more rows than DOFs.

## Evidence

- The captured P1 model has 42 DOFs. In six interleaved, shared-GPU whole-step samples, stock Cholesky and experimental contact rows had median CUDA-event times of 0.755 and 0.940 ms for one world, respectively. This was a MuJoCo-Warp replay, not a full farm control step.
- An exploratory inverse-backed row solve on the 681-DOF fruiting wall gave a lower direction time than dense cuSOLVER, but did not satisfy the saved-entry parity criterion against production stock Cholesky at tick 5. With 30 samples per side, the row-space p90 objective gap was 1.13303e-5; stock p90 plus its IQR was 1.12080e-5. Both used 13 iterations and reported zero overflow. The wall therefore remains on stock Cholesky.
- For the 5,604-DOF growing Helios seed-3 model, 30 samples per side at saved ticks 0, 5, 15 and 30 passed the objective and iteration-range comparison against the prior large-tree path, with zero overflow.

These choices do not change the timestep, solver tolerance, iteration cap, stopping rules or contact physics.

The focused CPU checks passed (62 passed, 20 skipped, plus the capacity API test). One initial combined CUDA test run reported a failure and then segfaulted during Warp graph garbage collection before printing the assertion. Three subsequent combined runs passed on this change (82 tests each), and three passed on its parent `61732328` (76 tests each); the capacity API test also passed in each run. The initial crash did not recur in either version, so its cause and whether it predates this change are unknown.

#!/usr/bin/env python3
"""FarmSim-only sparse Newton qualification; see --help for prerequisites and limits.

The historical drivers construct the exact scene and live state; this harness replaces only
what they do at the measurement point. They must be the cgprecond oracle scripts from the
handoff. Results are diagnostics, not automatic physics acceptance gates.
"""
import argparse
import dataclasses
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import warp as wp

HERE = Path(__file__).resolve().parents[1]
EVIDENCE = Path('/home/jackn/DevProjects/farm-sim-evidence')


def emit(kind, **fields):
    print('QUAL_JSON ' + json.dumps(dict(kind=kind, **fields), allow_nan=False), flush=True)


def arrays(obj):
    found, seen = [], set()
    def visit(value):
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, wp.array):
            found.append((value, wp.clone(value)))
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
        elif hasattr(value, '__dict__') and value.__class__.__module__.startswith('mujoco_warp'):
            for item in vars(value).values():
                visit(item)
    visit(obj)
    return found


def replay(m, d, entry, output, rounds, force_harvest=False):
    from mujoco_warp import step
    from mujoco_warp._src import solver, types

    original_init = solver.init_context
    dispatch = solver._use_sparse_newton
    initial = arrays(d) + arrays(m)
    original_solver = m.opt.solver
    old_iterations = m.opt.iterations
    old_tolerance = wp.clone(m.opt.tolerance)
    snapshot = np.load(entry)
    restored = {}

    def restore_entry(model, data, ctx, grad=True, compact=False):
        # _solve replaces data.qfrc_smooth with a padded effective-force buffer.
        # Resolve targets against this invocation's data, not the outer live Data.
        for key in snapshot.files:
            parts = key.split('.')
            if parts[0] not in ('model', 'data'):
                continue
            obj = model if parts[0] == 'model' else data
            try:
                for part in parts[1:]:
                    obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
            except (AttributeError, IndexError, TypeError) as exc:
                raise RuntimeError(f'captured array missing: {key}') from exc
            if not isinstance(obj, wp.array):
                raise RuntimeError(f'captured target is not an array: {key}')
            if key not in restored:
                value = snapshot[key]
                if tuple(value.shape) != tuple(obj.numpy().shape):
                    raise RuntimeError(f'captured shape mismatch: {key}: {value.shape} vs {obj.shape}')
                restored[key] = wp.array(value, dtype=obj.dtype, shape=obj.shape, device=obj.device)
            wp.copy(obj, restored[key])
        original_init(model, data, ctx, grad=grad, compact=compact)

    results = []
    try:
        m.opt.iterations = 500
        m.opt.tolerance.fill_(1e-8)
        for _ in range(rounds):
            mode = 'sparse'
            for target, saved in initial:
                wp.copy(target, saved)
            m.opt.tolerance.fill_(1e-8)
            m.opt.solver = types.SolverType.NEWTON
            if force_harvest:
                # Bypass size and row-density performance gates, not the absolute bound.
                eligible = (m.nv < 1024 and 0 < d.njmax <= 1024
                            and dispatch(dataclasses.replace(m, nv=4096), d))
                if not eligible:
                    raise RuntimeError('harvest fails exact-metric or absolute-capacity prerequisites')
                solver._use_sparse_newton = lambda *args, **kwargs: True
            else:
                if not dispatch(m, d):
                    raise RuntimeError('sparse Newton dispatch rejected this captured scene')
                solver._use_sparse_newton = dispatch
            solver.init_context = restore_entry
            wp.synchronize()
            start = time.perf_counter()
            step(m, d)
            wp.synchronize()
            elapsed = time.perf_counter() - start
            qacc, niter = d.qacc.numpy().copy(), d.solver_niter.numpy().copy()
            results.append((mode, qacc, niter))
            emit('entry', mode=mode, forced_harvest=force_harvest and mode == 'sparse',
                 wall_s=elapsed, niter=niter.tolist(), below_cap=bool(np.all(niter < 500)))
        np.savez(output, qacc=np.stack([x[1] for x in results]),
                 niter=np.stack([x[2] for x in results]), modes=np.asarray([x[0] for x in results]))
    finally:
        solver.init_context = original_init
        solver._use_sparse_newton = dispatch
        m.opt.solver = original_solver
        m.opt.iterations = old_iterations
        wp.copy(m.opt.tolerance, old_tolerance)
        for target, saved in initial:
            wp.copy(target, saved)
        snapshot.close()
        wp.synchronize()


def objective(entry, result, tool, dense_reference, cpu_reference):
    # Load only the objective definitions, not the prototype's CPU Newton run.
    source = tool.read_text()
    marker = 'start=time.perf_counter()'
    if source.count(marker) != 1:
        raise RuntimeError('unexpected CPU objective tool')
    old = sys.argv
    ns = {'__name__': '__objective__'}
    try:
        sys.argv = [str(tool), str(entry)]
        exec(compile(source[:source.index(marker)], str(tool), 'exec'), ns)
    finally:
        sys.argv = old
    def evaluate(label, qacc, niter=None):
        x = np.asarray(qacc, dtype=np.float64).reshape(-1)
        cost, grad, _ = ns['evaluate'](x, False)
        emit('objective', mode=label, cost=float(cost),
             scaled_grad=float(np.linalg.norm(grad) * ns['inertia_scale']), niter=niter)
        return float(cost)
    with np.load(dense_reference) as dense, np.load(cpu_reference) as cpu, np.load(result) as values:
        a, b = dense['qacc'][0], dense['qacc'][1]
        ca = evaluate('saved_dense_a', a, dense['niter'][0].tolist())
        cb = evaluate('saved_dense_b', b, dense['niter'][1].tolist())
        evaluate('saved_cpu_schur', cpu['qacc'])
        delta = a.astype(np.float64) - b.astype(np.float64)
        emit('native_aa_floor', objective_abs=abs(ca - cb),
             qacc_relative_l2=float(np.linalg.norm(delta) / max(np.linalg.norm(a), 1e-30)),
             qacc_max_abs=float(np.max(np.abs(delta))),
             note='saved dense Newton solutions; objective reconstructed in float64')
        for index, (qacc, niter) in enumerate(zip(values['qacc'], values['niter'])):
            cost = evaluate(f'sparse_{index}', qacc, niter.tolist())
            delta = qacc.astype(np.float64) - a.astype(np.float64)
            emit('sparse_vs_saved_dense', index=index, objective_delta=cost-ca,
                 qacc_relative_l2=float(np.linalg.norm(delta) / max(np.linalg.norm(a), 1e-30)),
                 qacc_max_abs=float(np.max(np.abs(delta))))
    ns['s'].close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene', choices=('seed', 'harvest'))
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--entry', type=Path)
    p.add_argument('--dense-reference', type=Path)
    p.add_argument('--cpu-reference', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--drivers', type=Path, default=Path('/tmp'))
    p.add_argument('--contention', required=True)
    p.add_argument('--throughput', choices=('cg', 'sparse'))
    p.add_argument('--steps', type=int, default=10)
    args = p.parse_args()
    if args.rounds < 1 or args.steps < 1:
        p.error('--rounds and --steps must be positive')
    if args.throughput and args.scene != 'seed':
        p.error('--throughput requires seed')
    if args.entry and not args.throughput and (not args.dense_reference or not args.cpu_reference):
        p.error('custom --entry requires matching --dense-reference and --cpu-reference')
    import mujoco_warp
    if not Path(mujoco_warp.__file__).resolve().is_relative_to(HERE):
        raise RuntimeError(f'candidate overlay not imported: {mujoco_warp.__file__}')
    entry = args.entry or EVIDENCE / ('cgprecond-helios-oracle-entry.npz' if args.scene == 'seed' else 'cgprecond-harvest-oracle-entry.npz')
    emit('setup', scene=args.scene, entry=str(entry), overlay=str(HERE), contention=args.contention,
         note='captured entry restored into reconstructed live model; native stopping rules retained')
    def measure(m, d):
        replay(m, d, entry, args.output, args.rounds, force_harvest=args.scene == 'harvest')
        # Isaac shutdown may terminate the process; emit before leaving the driver.
        name = 'helios' if args.scene == 'seed' else 'harvest'
        dense = args.dense_reference or EVIDENCE / f'cgprecond-{name}-dense-oracle.npz'
        cpu = args.cpu_reference or EVIDENCE / f'cgprecond-{name}-oracle-entry-newton-cpu.npz'
        objective(entry, args.output, args.drivers / 'cgprecond_newton.py', dense, cpu)
    # The oracle drivers supply scene setup, including the partial seed checkpoint.
    # Fail loudly if their known insertion points have changed.
    if args.scene == 'seed':
        driver = args.drivers / 'cgprecond-helios-oracle.py'
        text = driver.read_text()
        if args.throughput:
            marker = '        from mujoco_warp._src import smooth, support\n'
            injection = '''
        from mujoco_warp._src import solver, types
        create_original = solver._create_solver_context
        creation_count = [0]
        def force_solver(m, d, *a, **kw):
            m.opt.solver = types.SolverType.CG if throughput_mode == 'cg' else types.SolverType.NEWTON
            m.opt.iterations = 500
            m.opt.tolerance.fill_(1e-8)
            if throughput_mode == 'sparse' and not solver._use_sparse_newton(m, d):
                raise RuntimeError('sparse Newton dispatch rejected seed graph')
            creation_count[0] += 1
            return create_original(m, d, *a, **kw)
        solver._create_solver_context = force_solver
'''
            if text.count(marker) != 1:
                raise RuntimeError('unexpected seed driver imports')
            text = text.replace(marker, marker + injection, 1)
            start = text.index('            def wrapped_step(actions):')
            end = text.index('            env.step = wrapped_step', start)
            text = text[:start] + '''
            def wrapped_step(actions):
                nonlocal completed
                if env.binding.time_s < 0.8:
                    return old_step(actions)
                if not creation_count[0]:
                    raise RuntimeError('solver context was not observed during graph construction')
                wp.synchronize()
                old_step(actions)
                wp.synchronize()
                for i in range(throughput_steps):
                    before = env.binding.time_s
                    start = time.perf_counter()
                    old_step(actions)
                    wp.synchronize()
                    wall = time.perf_counter() - start
                    sim = env.binding.time_s - before
                    emit('control_step', mode=throughput_mode, index=i, wall_s=wall,
                         sim_s=sim, sim_s_per_wall_s=sim / wall,
                         context_creations=creation_count[0])
                completed = True
                raise StopIteration('control-step throughput complete')
''' + text[end:]
        else:
            start = text.index('                    import cgprecond_capture as capture')
            end = text.index("                    raise StopIteration('Newton oracle captured')", start)
            text = text[:start] + '                    measure(m, d)\n                    completed = True\n' + text[end:]
        sys.argv = [str(driver), '--state', '0', '--rounds', '1', '--kernel-repeats', '1',
                    '--contention', args.contention, '--candidate-root', str(HERE / 'mujoco_warp/_src')]
    else:
        driver = args.drivers / 'cgprecond-harvest-oracle.py'
        text = driver.read_text()
        start = text.index('        from mujoco_warp import step as mjstep')
        end = text.index('        raise SystemExit(0)', start)
        text = text[:start] + '        measure(env.binding.physics.mjw_model, env.binding.physics.mjw_data)\n' + text[end:]
        os.environ.update(FAST='1', CAP='500', TOL='1e-8', STEPS='3', WORLDS='1')
        os.environ.pop('NEWTON', None)
    try:
        exec(compile(text, str(driver), 'exec'), {'__name__': '__main__', 'measure': measure,
             'throughput_mode': args.throughput, 'throughput_steps': args.steps, 'emit': emit, 'time': time})
    except SystemExit as exc:
        if exc.code not in (None, 0):
            raise


if __name__ == '__main__':
    main()

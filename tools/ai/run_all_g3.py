"""Generate, annotate, train, export, difftest and benchmark, in that order.

One command so the steps cannot be run out of order or skipped. The
annotation pass in particular is easy to forget and expensive to omit - in the
Gen 1 pipeline the equivalent was worth 8-17 points of win rate, and its
absence looks exactly like a merely mediocre model.

    python run_all_g3.py --out out                      # everything
    python run_all_g3.py --skip-data --out out          # reuse out/nn_dataset_raw.npz

`--skip-data` is the notebook's path: generation is the expensive half and is
run separately, often on several machines.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from gen3_cpu import available_cpus

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))


def run(cmd, cwd=None):
    env = dict(os.environ, PYTHONUNBUFFERED='1')
    print(f'\n$ {" ".join(str(c) for c in cmd)}', flush=True)
    return subprocess.call([str(c) for c in cmd], cwd=cwd or HERE, env=env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'out'))
    ap.add_argument('--skip-data', action='store_true')
    ap.add_argument('--runs', type=int, default=40)
    ap.add_argument('--iters', type=int, default=800)
    ap.add_argument('--adaptive-iters', action='store_true',
                    help='stop stable MCTS decisions early while retaining '
                         '--iters as the hard cap')
    ap.add_argument('--adaptive-min-iters', type=int, default=160)
    ap.add_argument('--adaptive-check-every', type=int, default=40)
    ap.add_argument('--adaptive-stable-checks', type=int, default=3)
    ap.add_argument('--adaptive-top-share', type=float, default=0.45)
    ap.add_argument('--adaptive-margin', type=float, default=0.10)
    ap.add_argument('--boss-repeat', type=int, default=3)
    ap.add_argument('--starter', default='SQUIRTLE',
                    choices=['BULBASAUR', 'CHARMANDER', 'SQUIRTLE'])
    ap.add_argument('--rival-variants', default='all', choices=['all', 'matching'])
    ap.add_argument('--team-size', type=int, default=6)
    ap.add_argument('--teacher', default='status', choices=['status', 'mcts'])
    ap.add_argument('--roster', default='diverse', choices=['diverse', 'keep'])
    ap.add_argument('--rotate', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--spread-grind', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--pilot-brain', default='heuristic', choices=['heuristic', 'mcts'])
    ap.add_argument('--procs', type=int, default=available_cpus())
    ap.add_argument('--segments', type=int, default=0,
                    help='generation segments per run; 0 fills all CPUs, '
                         '1 disables segmented generation')
    ap.add_argument('--pilot-iters', type=int, default=40,
                    help='MCTS iterations for generation snapshot pilots')
    ap.add_argument('--epochs', type=int, default=400)
    ap.add_argument('--win-weight', type=float, default=2.0,
                    help='reinforcement weight for rows from enemy wins')
    ap.add_argument('--loss-weight', type=float, default=0.5,
                    help='imitation weight for rows from enemy losses')
    ap.add_argument('--draw-weight', type=float, default=1.0,
                    help='imitation weight for rows from draws')
    ap.add_argument('--min-confidence', type=float, default=0.0,
                    help='drop rows where the teacher never committed. Default '
                         'off: on a full-game set (10.6 rows/parameter) every '
                         'threshold from 0 to 0.80 tied within 0.6 standard '
                         'errors over 2000 battles. It helped on a small slice '
                         '(3.8 rows/param), so sweep it with '
                         'nn_confidence_sweep_g3.py only when data is scarce.')
    ap.add_argument('--battles', type=int, default=400)
    ap.add_argument('--stall-battles', type=int, default=120)
    ap.add_argument('--no-export', action='store_true',
                    help='train and benchmark without writing the ROM header')
    a = ap.parse_args()

    # Subcommands run from tools/ai so imports and relative helper paths are
    # stable. Resolve the user-facing output path before that cwd change;
    # otherwise generation writes tools/ai/out while this runner checks out/.
    a.out = os.path.abspath(a.out)

    os.makedirs(a.out, exist_ok=True)
    raw = os.path.join(a.out, 'nn_dataset_raw.npz')
    data = os.path.join(a.out, 'nn_dataset.npz')
    model = os.path.join(a.out, 'nn_model.npz')
    header = os.path.join(ROOT, 'src', 'data', 'battle_ai_policy_weights.h')
    results = os.path.join(a.out, 'results.json')
    t0 = time.time()
    stage_elapsed = {}

    if not a.skip_data:
        cmd = [sys.executable, 'nn_playthrough_g3.py', '--runs', a.runs,
               '--iters', a.iters, '--boss-repeat', a.boss_repeat,
               '--procs', a.procs, '--segments', a.segments,
               '--pilot-iters', a.pilot_iters, '--starter', a.starter,
               '--rival-variants', a.rival_variants, '--team-size', a.team_size,
               '--teacher', a.teacher, '--roster', a.roster,
               '--pilot-brain', a.pilot_brain, '--out', raw]
        if a.rotate:
            cmd.append('--rotate')
        else:
            cmd.append('--no-rotate')
        if a.spread_grind:
            cmd.append('--spread-grind')
        else:
            cmd.append('--no-spread-grind')
        if a.adaptive_iters:
            cmd.extend([
                '--adaptive-iters',
                '--adaptive-min-iters', a.adaptive_min_iters,
                '--adaptive-check-every', a.adaptive_check_every,
                '--adaptive-stable-checks', a.adaptive_stable_checks,
                '--adaptive-top-share', a.adaptive_top_share,
                '--adaptive-margin', a.adaptive_margin])
        stage_t0 = time.time()
        rc = run(cmd)
        stage_elapsed['generation'] = round(time.time() - stage_t0, 1)
        if rc:
            raise SystemExit(f'generation failed ({rc})')
    if not os.path.exists(raw):
        raise SystemExit(f'{raw} not found; run without --skip-data')

    # Annotation is not optional. A model trained on unannotated labels spends
    # a large share of its turns on actions that provably do nothing.
    cmd = [sys.executable, 'nn_annotate_g3.py', raw, data]
    if a.min_confidence > 0:
        cmd.append(f'--min-confidence={a.min_confidence}')
    stage_t0 = time.time()
    if run(cmd):
        raise SystemExit('annotation failed')
    stage_elapsed['annotation'] = round(time.time() - stage_t0, 1)

    stage_t0 = time.time()
    if run([sys.executable, 'nn_train_g3.py', data, model,
            '--epochs', a.epochs, '--win-weight', a.win_weight,
            '--loss-weight', a.loss_weight, '--draw-weight', a.draw_weight]):
        raise SystemExit('training failed')
    stage_elapsed['training'] = round(time.time() - stage_t0, 1)

    if not a.no_export:
        if run([sys.executable, 'nn_export_g3.py', model, '--out', header]):
            raise SystemExit('export failed')
        # The difftest is what makes the benchmark below mean anything for the
        # ROM rather than only for the Python model.
        if run([sys.executable, 'nn_policy_difftest_g3.py', model, data,
                '--weights', header]):
            raise SystemExit('difftest failed: the ROM would run a different '
                             'policy from the one benchmarked')

    bench_json = os.path.join(a.out, 'benchmark.json')
    stage_t0 = time.time()
    if run([sys.executable, 'nn_benchmark_g3.py', model,
            '--battles', a.battles, '--procs', a.procs, '--team-size', a.team_size,
            '--rival-variants', a.rival_variants, '--float-too', '--json', bench_json]):
        raise SystemExit('benchmark failed')
    boss_json = os.path.join(a.out, 'benchmark_bosses.json')
    run([sys.executable, 'nn_benchmark_g3.py', model, '--battles', a.battles,
         '--procs', a.procs, '--team-size', a.team_size, '--rival-variants',
         a.rival_variants, '--bosses-only', '--json', boss_json])
    stall_json = os.path.join(a.out, 'stall_benchmark.json')
    if run([sys.executable, 'rom_eval_g3.py', model, 'status', 'greedy',
            '--battles', a.stall_battles, '--starter', a.starter,
            '--team-size', a.team_size, '--procs', a.procs, '--json', stall_json]):
        raise SystemExit('stall benchmark failed')
    stage_elapsed['benchmarks'] = round(time.time() - stage_t0, 1)

    summary = dict(
        elapsed_s=round(time.time() - t0, 1),
        dataset=raw, model=model, header=header,
        generation=dict(runs=a.runs, iterations=a.iters,
                        boss_repeat=a.boss_repeat, processes=a.procs, starter=a.starter,
                        rival_variants=a.rival_variants, team_size=a.team_size,
                        teacher=a.teacher, rotate=a.rotate, roster=a.roster,
                        spread_grind=a.spread_grind, pilot_brain=a.pilot_brain,
                        segments=a.segments, pilot_iterations=a.pilot_iters,
                        adaptive=a.adaptive_iters,
                        adaptive_min_iterations=a.adaptive_min_iters,
                        adaptive_check_every=a.adaptive_check_every,
                        adaptive_stable_checks=a.adaptive_stable_checks,
                        adaptive_top_share=a.adaptive_top_share,
                        adaptive_margin=a.adaptive_margin),
        stage_elapsed_s=stage_elapsed,
        outcome_weights=dict(win=a.win_weight, loss=a.loss_weight,
                             draw=a.draw_weight))
    for name, path in (('benchmark', bench_json), ('bosses', boss_json), ('stall', stall_json)):
        if os.path.exists(path):
            with open(path) as fh:
                summary[name] = json.load(fh)
    with open(results, 'w') as fh:
        json.dump(summary, fh, indent=2)
    print(f'\nwrote {results} ({summary["elapsed_s"]}s total)')


if __name__ == '__main__':
    main()

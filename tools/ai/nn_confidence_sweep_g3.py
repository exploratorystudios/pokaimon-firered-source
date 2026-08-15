"""Sweep the confidence threshold and pick it on your own data.

Labels are MCTS visit shares. When the winning action holds only a small share,
the argmax is noise rather than judgement - and a distilled policy **amplifies**
it. In the Gen 1 pipeline, labels that chose switching 27% of the time produced
a model that switched on 57% of its turns, and dropping the undecided rows was
worth more than every other annotation combined (+68% on the gauntlet, on a
twelfth of the data).

Dropping those rows is not an opinion about which action is better. It declines
to teach a preference the teacher does not hold. That is the only class of
annotation that has ever paid here; every "this action is better" rule tried in
Gen 1 measured negative.

    python nn_confidence_sweep_g3.py raw.npz --battles 250 --upto MauvilleCity

Two cautions the sweep cannot resolve on its own, both inherited from Gen 1:

  * At a high threshold you may be down to very few rows per parameter, so
    "less data keeps helping" can be overfitting rather than a real gain. The
    rows/parameter figure is printed for each threshold.
  * The benchmark uses a fixed seed block, and the ordering inside the flat
    part of the band swapped between blocks in Gen 1. `--verify-seed` re-scores
    the leaders on a *different* block. Trust that number, not the sweep.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nn_contract_g3 as C
from gen3_cpu import available_cpus


def run(cmd):
    env = dict(os.environ, PYTHONUNBUFFERED='1')
    return subprocess.call([str(c) for c in cmd], cwd=HERE, env=env)


def score(model, battles, upto, seed, procs):
    """Benchmark one model and return (win_rate, vs_script_ai, turns)."""
    out = f'/tmp/_sweep_bench_{os.path.basename(model)}_{seed}.json'
    rc = run([sys.executable, os.path.join(HERE, 'nn_benchmark_g3.py'), model,
              '--battles', battles, '--seed', seed, '--procs', procs,
              '--json', out] + (['--upto', upto] if upto else []))
    if rc or not os.path.exists(out):
        return None
    with open(out) as fh:
        d = json.load(fh)
    res = {r['label']: r for r in d['results']}
    learned = [r for r in d['results'] if 'fixed' in r['label']]
    if not learned:
        return None
    me = learned[0]
    ship = res.get('script-ai', {}).get('win_rate', 0.0)
    stat = res.get('status', {}).get('win_rate', 0.0)
    return dict(win=me['win_rate'], turns=me['mean_turns'],
                vs_ship=100 * (me['win_rate'] - ship),
                vs_status=100 * (me['win_rate'] - stat))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('raw', help='the unannotated dataset from nn_playthrough_g3')
    ap.add_argument('--thresholds', default='',
                    help='comma-separated. Default adapts to dataset size: a '
                         'small set sweeps 0-0.75, a large one 0.50-0.95, '
                         'because the useful band shifts up as rows/param rises.')
    ap.add_argument('--battles', type=int, default=250)
    ap.add_argument('--epochs', type=int, default=400)
    ap.add_argument('--upto', default='')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--verify-seed', type=int, default=1234,
                    help='re-score the leaders on a different seed block, '
                         'because the ordering inside the flat band is not '
                         'stable across blocks')
    ap.add_argument('--procs', type=int, default=available_cpus())
    ap.add_argument('--work', default='/tmp/conf_sweep')
    a = ap.parse_args()

    # Subprocesses run with cwd=tools/ai, so any relative path the user gave
    # would resolve against the wrong directory.
    a.raw = os.path.abspath(a.raw)
    a.work = os.path.abspath(a.work)
    if not os.path.exists(a.raw):
        raise SystemExit(f'{a.raw} not found')
    os.makedirs(a.work, exist_ok=True)
    n_params = C.NFEAT * C.NHIDDEN + C.NHIDDEN + C.NHIDDEN * C.NOUT + C.NOUT

    if a.thresholds:
        thresholds = [float(t) for t in a.thresholds.split(',')]
    else:
        # The band worth searching depends on how much data there is. Two
        # optima have been measured and both landed near 2.4-2.8 rows per
        # parameter: Gen 1 at threshold 0.75 (6,322 rows, 2,686 params) and
        # Gen 3 at 0.50 (34,435 rows, 12,105 params). Two points are not a law,
        # but they do say the useful threshold is a function of dataset size
        # rather than a constant - so on a large set, sweep higher.
        raw_rows = len(np.load(a.raw)['X'])
        per_param = raw_rows / n_params
        if per_param > 8:
            thresholds = [0.50, 0.65, 0.75, 0.85, 0.90, 0.95]
        elif per_param > 3:
            thresholds = [0.0, 0.50, 0.60, 0.70, 0.80, 0.90]
        else:
            thresholds = [0.0, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
        print(f'{raw_rows:,} raw rows = {per_param:.1f} rows/parameter '
              f'({n_params:,} parameters)')
        print(f'sweeping {thresholds}')

    rows = []
    t0 = time.time()
    for c in thresholds:
        tag = f'c{int(round(c * 100)):02d}'
        ann = os.path.join(a.work, f'{tag}.data.npz')
        model = os.path.join(a.work, f'{tag}.model.npz')

        cmd = [sys.executable, os.path.join(HERE, 'nn_annotate_g3.py'),
               a.raw, ann]
        if c > 0:
            cmd.append(f'--min-confidence={c}')
        print(f'\n=== threshold {c:.2f}', flush=True)
        if run(cmd):
            print('  annotation failed; skipping')
            continue
        kept = len(np.load(ann)['X'])
        if kept < 500:
            print(f'  only {kept} rows survive - too few to train, skipping')
            continue
        if run([sys.executable, os.path.join(HERE, 'nn_train_g3.py'),
                ann, model, '--epochs', a.epochs]):
            print('  training failed; skipping')
            continue
        s = score(model, a.battles, a.upto, a.seed, a.procs)
        if s is None:
            continue
        rows.append(dict(threshold=c, rows=kept, model=model,
                         rows_per_param=kept / n_params, **s))

    if not rows:
        raise SystemExit('no threshold produced a model')

    print('\n=== sweep (seed block %d) ===' % a.seed)
    print(f'{"thresh":>7} {"rows":>8} {"rows/param":>11} {"win":>7} '
          f'{"vs script-ai":>13} {"vs status":>10} {"turns":>7}')
    for r in rows:
        print(f'{r["threshold"]:>7.2f} {r["rows"]:>8,} {r["rows_per_param"]:>11.1f} '
              f'{100*r["win"]:>6.1f}% {r["vs_ship"]:>+12.1f} '
              f'{r["vs_status"]:>+9.1f} {r["turns"]:>7.1f}')

    # Re-score the top few on a different seed block. In Gen 1 the ordering
    # inside the flat part of the band swapped between blocks, so the sweep
    # alone cannot pick the winner.
    leaders = sorted(rows, key=lambda r: -r['win'])[:3]
    print(f'\n=== held-out seed block {a.verify_seed} (trust this one) ===')
    verified = []
    for r in leaders:
        s = score(r['model'], a.battles, a.upto, a.verify_seed, a.procs)
        if s is None:
            continue
        verified.append((r['threshold'], s))
        print(f'  threshold {r["threshold"]:.2f}: {100*s["win"]:5.1f}%  '
              f'vs script-ai {s["vs_ship"]:+.1f}  vs status {s["vs_status"]:+.1f}')

    if verified:
        best = max(verified, key=lambda v: v[1]['win'])
        print(f'\nbest on the held-out block: threshold {best[0]:.2f} '
              f'({best[1]["vs_ship"]:+.1f} vs the shipping bar)')
        chosen = next(r for r in rows if r['threshold'] == best[0])
        if chosen['rows_per_param'] < 5:
            print(f'  CAUTION: {chosen["rows_per_param"]:.1f} rows per parameter. '
                  f'Gen 1 used ~19 as a working figure; below ~5 a gain from '
                  f'less data may be overfitting rather than cleaner labels.')
    print(f'{time.time()-t0:.0f}s total')

    with open(os.path.join(a.work, 'sweep.json'), 'w') as fh:
        json.dump(dict(sweep=rows, verified=[(t, s) for t, s in verified]),
                  fh, indent=2, default=float)
    print(f'wrote {os.path.join(a.work, "sweep.json")}')


if __name__ == '__main__':
    main()

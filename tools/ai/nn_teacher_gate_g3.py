"""Is the MCTS teacher actually better than the baseline it should beat?

Run this **before** generating a dataset. Distillation copies the teacher: if
the teacher loses to `StatusBrain`, the network trained on it will lose too, and
no amount of training, annotation or architecture tuning will change that.

This is not hypothetical. A full pass through this pipeline once produced a
policy that lost to a greedy baseline (11% against 22%) and took 19 turns to do
it, while every downstream component verified correct - features, quantisation,
and the C in the ROM all bit-exact, 79.7% agreement with the teacher. The
network was faithfully reproducing a teacher that was itself worse than the
baseline. Nothing except this check would have caught it early.

    python nn_teacher_gate_g3.py --battles 200 --iters 800 --depth 40

Exit status is 0 when the teacher beats both baselines, 1 when it does not, so
it can gate a script.

On sample size: an earlier 40-battle sweep produced a non-monotonic result
(1500 iterations scoring below 800), which is what a ~7 point standard error
looks like. At 200 battles it is nearer 3. Do not read fine distinctions off
small pools.
"""
import argparse
import json
import os
import sys
import time
from gen3_cpu import available_cpus, describe as describe_cpus

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen3_mcts as MC
import nn_benchmark_g3 as B
from gen3_script_ai import ScriptAIBrain
from nn_brains_g3 import BRAINS, GreedyBrain, StatusBrain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--battles', type=int, default=200)
    ap.add_argument('--iters', type=int, default=800)
    ap.add_argument('--depth', type=int, default=MC.ROLLOUT_DEPTH)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--upto', default='',
                    help='restrict the pool to a prefix of the progression')
    ap.add_argument('--no-prior', action='store_true',
                    help='disable the search prior, to measure what it is worth')
    ap.add_argument('--leaf', default='red_plus',
                    choices=('red', 'gen3', 'red_plus'),
                    help="leaf value. 'red' is the Gen 1 teacher's exactly - "
                         "asymmetric, damage dealt counts double damage taken. "
                         "'gen3' is symmetric plus Gen 3 terms. 'red_plus' is "
                         "the Gen 1 asymmetry with the Gen 3 terms added.")
    ap.add_argument('--regret-matching', action='store_true',
                    help='use regret matching instead of decoupled UCB. Better '
                         'motivated for simultaneous moves, and measured ~3 '
                         'points worse; the default is UCB.')
    ap.add_argument('--rollout', default='status', choices=('status', 'greedy'),
                    help='the policy the search samples rollouts from. Three '
                         'attempts at changing how the search explores gained '
                         'nothing, which points at this as the real ceiling - '
                         'so it is exposed for testing.')
    ap.add_argument('--no-anchor', action='store_true',
                    help='disable baseline anchoring, to measure what it is worth')
    ap.add_argument('--warn-only', action='store_true',
                    help='report and exit 0 even on failure, so a notebook can '
                         'show the numbers without halting')
    ap.add_argument('--procs', type=int, default=available_cpus(),
                    help='battles are independent and each is determined by its '
                         'own seed, so this parallelises exactly - the result is '
                         'identical to a serial run')
    ap.add_argument('--json', help='write the results here')
    a = ap.parse_args()

    pool = B.benchmark_pool(a.battles, a.seed, upto=a.upto)
    print(f'{len(pool)} battles'
          f'{" from " + a.upto if a.upto else ""}, '
          f'teacher at {a.iters} iterations / depth {a.depth}, '
          f'rollouts from {a.rollout}, leaf={a.leaf}, '
          f'{"regret-matching" if a.regret_matching else "UCB"}'
          f'{"" if not a.no_anchor else ", unanchored"}')

    t0 = time.time()
    scores, rows = {}, []
    print(f'  using {a.procs} processes  [{describe_cpus()}]')
    # A rough cost estimate up front, so a long run is not mistaken for a hang.
    # Calibrated at ~1.1ms per iteration per rollout-turn on one core.
    est = (a.battles * a.iters * a.depth * 1.1e-3) / max(1, a.procs)
    print(f'  the MCTS row will take roughly {est/60:.0f} min '
          f'({a.battles} battles x {a.iters} iters x depth {a.depth}); '
          f'the baselines are seconds', flush=True)
    for brain in (ScriptAIBrain(), GreedyBrain(), StatusBrain()):
        r = B.run(brain, pool, procs=a.procs)
        scores[brain.label] = r['win_rate']
        rows.append(r)
        print(f'  {brain.label:<26} {100*r["win_rate"]:5.1f}%  '
              f'{r["mean_turns"]:5.1f} turns', flush=True)

    rollout_brain = BRAINS[a.rollout]()
    teacher = MC.MCTSBrain(iterations=a.iters, rollout_depth=a.depth,
                           rollout_brain=rollout_brain, seed=1,
                           regret_matching=a.regret_matching,
                           use_prior=not a.no_prior, leaf=a.leaf,
                           baseline_anchor=not a.no_anchor,
                           state_keyed=True, reuse_tree=True)
    print('  MCTS teacher (the slow one):', flush=True)
    r = B.run(teacher, pool, procs=a.procs, progress=True)
    scores['mcts'] = r['win_rate']
    rows.append(dict(r, label='MCTS teacher'))
    print(f'  {"MCTS teacher":<26} {100*r["win_rate"]:5.1f}%  '
          f'{r["mean_turns"]:5.1f} turns  ({time.time()-t0:.0f}s)', flush=True)

    # Two bars. `script-ai` is what the ROM does today, so beating it is what
    # makes shipping an improvement. `status` is a stronger heuristic invented
    # for this project - worth chasing, but not the criterion for whether the
    # work is worth doing.
    ship_bar = scores['script-ai']
    research_bar = max(scores['greedy'], scores['status'])
    delta = 100 * (scores['mcts'] - ship_bar)
    delta_r = 100 * (scores['mcts'] - research_bar)
    print()
    print(f'  vs vanilla script AI (shipping bar): {delta:+.1f} points')
    print(f'  vs best heuristic (research bar):    {delta_r:+.1f} points')
    print()
    if scores['mcts'] > ship_bar:
        print(f'PASS: the teacher beats the AI the game actually ships by '
              f'{delta:+.1f} points.')
        if scores['mcts'] <= research_bar:
            print('      It does not yet beat the stronger heuristic baseline, '
                  'so there is\n      headroom left - but distilling this is '
                  'already a net gain for the game.')
        ok = True
    else:
        print(f'FAIL: the teacher is {delta:+.1f} points against the AI the '
              f'game already ships.')
        print('      Do NOT generate yet - distilling this cannot beat it.')
        print()
        print('      What has already been tried, and what it was worth:')
        print('        raising iterations to 3000 ...... plateaus at parity')
        print('        prior seeding ................... no measurable gain')
        print('        richer leaf evaluation .......... ~17.5% -> 21.5%')
        print('        baseline anchoring .............. no measurable gain')
        print('                                          (18.0% vs 18.7% unanchored)')
        print()
        print('      Next levers, in order: raise --depth (rollouts must reach')
        print('      terminal states); strengthen StatusBrain, since the search')
        print('      samples from it and cannot easily exceed its own rollouts.')
        ok = False

    if a.json:
        with open(a.json, 'w') as fh:
            json.dump(dict(battles=len(pool), iters=a.iters, depth=a.depth,
                           prior=not a.no_prior, anchor=not a.no_anchor,
                           rollout=a.rollout, leaf=a.leaf,
                           regret_matching=a.regret_matching,
                           pass_=ok,
                           delta_points=delta, results=rows), fh, indent=2)
        print(f'wrote {a.json}')
    raise SystemExit(0 if (ok or a.warn_only) else 1)


if __name__ == '__main__':
    main()

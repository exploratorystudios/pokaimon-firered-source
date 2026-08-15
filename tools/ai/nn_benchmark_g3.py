"""Benchmark a policy the way it will actually be used: as the trainer AI.

Held-out agreement with the teacher is the wrong headline number. It measures
imitation, and a policy can imitate 80% of a teacher's decisions while losing
the 20% that decide battles. What matters is whether the *enemy wins more*, so
this plays real FireRed trainer parties against a simulated player and reports
win rate.

Three things make the number trustworthy:

  * **The opponent is fixed.** Every policy faces the same StatusBrain on the
    same seeds, so the comparison is paired rather than two independent samples.
  * **The parties are real.** Teams come from `trainer_parties.h` via the same
    builder the dataset used, not from a synthetic pool.
  * **The default policy under test is the fixed-point one**, because that is
    what ships. The float model is reported alongside it, and a gap between
    them is a bug, not noise.

    python nn_benchmark_g3.py out/model.npz --battles 400
    python nn_benchmark_g3.py a.npz b.npz --battles 400   # compare two models
"""
import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from multiprocessing import Pool

from gen3_cpu import available_cpus

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen3_battle as BT
import gen3_data as D
import nn_contract_g3 as C
import rom_parties_g3 as RP
import rom_progression_g3 as RPG
from gen3_script_ai import ScriptAIBrain, ScriptAIDumbBrain
from nn_brains_g3 import GreedyBrain, NNBrain, RandomBrain, StatusBrain
from nn_fixed_sim_g3 import FixedBrain


def benchmark_pool(battles, seed=0, bosses_only=False, upto='',
                   starter='', rival_variants='all'):
    """Fixed list of (enemy trainer id, player team seed) pairs.

    Built once and reused for every policy so that comparisons are paired. The
    pool is drawn along the progression order rather than uniformly over all 777
    trainers, because half of those are one-Pokemon route filler and a win rate
    dominated by them says nothing about the fights that matter.
    """
    rng = random.Random(seed)
    ids = []
    # `upto` restricts the pool to a prefix of the progression. A model trained
    # on a slice of the game must be scored on that slice: measuring an
    # early-game policy against Elite Four parties says nothing about either.
    # All three rival variants are in the pool by default, matching what the
    # generator records. Scoring against one variant while the model trained on
    # three would measure a third of what shipped.
    for name, kind, trainer_ids, _wild in RPG.chunks(
            upto=upto, starter=starter, rival_variants=rival_variants):
        for tid in trainer_ids:
            if bosses_only and not (RPG.is_boss(tid) or kind in ('GYM', 'E4')):
                continue
            ids.append(tid)
    if not ids:
        return []
    return [(ids[rng.randrange(len(ids))], rng.randrange(1 << 30))
            for _ in range(battles)]


def build_player_team(enemy_team, seed, size=3):
    """A player team roughly matched to the enemy's level.

    Deliberately not the playthrough player: a benchmark that re-simulates a
    whole run measures the run, not the policy. Matching levels and drawing
    species from the same trainer pool isolates the decision quality.
    """
    rng = random.Random(seed)
    level = max(m['level'] for m in enemy_team)
    pool = [tid for tid in RP.trainer_teams()
            if D.TRAINERS[tid]['party']]
    team = []
    while len(team) < size and pool:
        tid = pool[rng.randrange(len(pool))]
        for entry in D.TRAINERS[tid]['party']:
            mon = RP.build_mon(dict(entry, level=level), len(team), rng)
            if mon is not None:
                team.append(mon)
            if len(team) >= size:
                break
    return team


_WORKER = {}


def _worker_init(brain, opponent, size):
    _WORKER['brain'] = brain
    _WORKER['opponent'] = opponent
    _WORKER['size'] = size


def _reset_for_battle(brain, pseed):
    """Make a battle's result depend only on its own seed.

    A search brain carries an RNG and a transposition table across calls, so
    battle N's result depended on how many battles ran before it. That is
    order-dependence: it makes a benchmark unreproducible even when run
    serially, and it made parallel and serial runs disagree outright (7W/16L/1D
    against 6W/16L/2D on the same pool). Reseeding per battle from that
    battle's own seed removes it, which is what lets the pool be distributed at
    all.
    """
    if hasattr(brain, 'reset_tree'):
        brain.reset_tree()
    if hasattr(brain, 'rng'):
        brain.rng = random.Random(pseed ^ 0x9E3779B9)


def _play_one(job):
    """One battle, fully determined by its own seed."""
    tid, pseed = job
    brain, opponent, size = _WORKER['brain'], _WORKER['opponent'], _WORKER['size']
    _reset_for_battle(brain, pseed)
    _reset_for_battle(opponent, pseed ^ 0x5A5A5A5A)
    eteam = RP.build_team(tid)
    if not eteam:
        return None
    pteam = build_player_team(eteam, pseed, size)
    if not pteam:
        return None
    usage = Counter()
    r = BT.run_battle(brain, opponent,
                      [BT.clone_mon(m) for m in eteam],
                      [BT.clone_mon(m) for m in pteam],
                      seed=pseed, usage=usage)
    return (bool(r['enemy_won']), bool(r['player_won']), r['turns'], dict(usage))


def _cost_proxy(job):
    """A cheap guess at how long a battle will take, for scheduling.

    Battle length varies by an order of magnitude, so with one chunk per worker
    the whole run finishes when the single longest battle does - most workers
    idle at the end. Dispatching the expensive jobs first (longest-processing-
    time-first, a classic makespan heuristic) fills that tail with short work.

    Party size is the proxy: a six-Pokemon gym leader takes far longer than a
    one-Pokemon route trainer. It does not have to be accurate, only correlated.
    """
    tid, _ = job
    tr = D.TRAINERS.get(tid)
    if not tr:
        return 0
    party = tr['party']
    return len(party) * 100 + sum(m['level'] for m in party)


def run(brain, pool, opponent=None, size=3, procs=1, progress=False):
    """Play the whole pool and summarise.

    `procs` distributes battles across processes. The search-heavy brains spend
    minutes per battle, and a 200-battle gate on one core is the difference
    between a coffee break and an afternoon - there is no reason for it to be
    serial when the battles are independent.

    A search brain accumulates a transposition table, so it is reset before
    being handed to the workers: pickling a full tree to 32 processes would cost
    more than the search it saves.
    """
    opponent = opponent or StatusBrain()
    if hasattr(brain, 'reset_tree'):
        brain.reset_tree()

    # Progress matters more than it looks. A search brain at 800 iterations and
    # depth 40 takes tens of minutes over a 200-battle pool, and `Pool.map`
    # prints nothing until the last battle lands - which is indistinguishable
    # from a hang, and was reported as one.
    t0 = time.time()
    done = 0
    step = max(1, len(pool) // 20)

    def _tick():
        el = time.time() - t0
        rate = done / max(1e-9, el)
        eta = (len(pool) - done) / max(1e-9, rate)
        print(f'      {done}/{len(pool)} battles, {el:.0f}s elapsed, '
              f'eta {eta:.0f}s', flush=True)

    # Longest first. Safe to reorder: every battle is seeded from its own
    # entry in the pool and touches no shared state, so the set of results is
    # identical whatever order they run in - only the wall clock changes.
    ordered = sorted(pool, key=_cost_proxy, reverse=True) if procs > 1 else pool

    if procs and procs > 1 and len(pool) > 1:
        with Pool(min(procs, len(pool)), initializer=_worker_init,
                  initargs=(brain, opponent, size)) as p:
            results = []
            # imap_unordered so progress is reported as battles land, rather
            # than after all of them do. chunksize=1 because battle cost varies
            # by an order of magnitude and larger chunks strand workers.
            for res in p.imap_unordered(_play_one, ordered, chunksize=1):
                results.append(res)
                done += 1
                if progress and (done % step == 0 or done == len(pool)):
                    _tick()
    else:
        _worker_init(brain, opponent, size)
        results = []
        for job in ordered:
            results.append(_play_one(job))
            done += 1
            if progress and (done % step == 0 or done == len(pool)):
                _tick()

    wins = losses = draws = turns = 0
    usage = Counter()
    for res in results:
        if res is None:
            continue
        won, lost, t, u = res
        wins += won
        losses += lost
        draws += not (won or lost)
        turns += t
        usage.update(u)
    total = max(1, wins + losses + draws)
    return dict(label=getattr(brain, 'label', '?'), battles=total,
                win_rate=wins / total, wins=wins, losses=losses, draws=draws,
                mean_turns=turns / total, usage=dict(usage.most_common(12)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='*')
    ap.add_argument('--battles', type=int, default=300)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--team-size', type=int, default=3)
    ap.add_argument('--rival-variants', default='all',
                    choices=['all', 'matching'],
                    help='keep every per-starter rival party in the '
                         'pool (default), or only one starter branch')
    ap.add_argument('--upto', default='',
                    help='restrict the pool to a prefix of the progression, '
                         'matching a dataset generated with the same --upto')
    ap.add_argument('--bosses-only', action='store_true',
                    help='restrict the pool to gym leaders, the Elite Four and '
                         'the other boss classes')
    ap.add_argument('--float-too', action='store_true',
                    help='also score the float model, to expose an '
                         'export bug as a gap between the two')
    ap.add_argument('--procs', type=int, default=available_cpus(),
                    help='battles are independent, so they distribute '
                         'cleanly across cores; results are identical')
    ap.add_argument('--progress', action='store_true', default=True,
                    help='report battles completed and an ETA')
    ap.add_argument('--json', help='write results here')
    a = ap.parse_args()

    pool = benchmark_pool(a.battles, a.seed, a.bosses_only, a.upto,
                          rival_variants=a.rival_variants)
    print(f'{len(pool)} battles from the '
          f'{"boss" if a.bosses_only else "progression"} pool, '
          f'POOL v{C.POOL_VERSION}')

    # script-ai is the bar that decides whether shipping is an improvement:
    # it is what the ROM does today. greedy and status are research baselines
    # invented for this project and are, as it turns out, stronger.
    contenders = [RandomBrain(), ScriptAIDumbBrain(), ScriptAIBrain(),
                  GreedyBrain(), StatusBrain()]
    for path in a.models:
        contenders.append(FixedBrain(path, label=f'{os.path.basename(path)} (fixed)'))
        if a.float_too:
            contenders.append(NNBrain(path, label=f'{os.path.basename(path)} (float)'))

    results = []
    t0 = time.time()
    for brain in contenders:
        r = run(brain, pool, size=a.team_size, procs=a.procs,
                progress=a.progress)
        results.append(r)
        print(f'  {r["label"]:<34} win {100*r["win_rate"]:5.1f}%  '
              f'({r["wins"]}W {r["losses"]}L {r["draws"]}D)  '
              f'{r["mean_turns"]:.1f} turns', flush=True)

    ship = next((r for r in results if r['label'] == 'script-ai'), None)
    base = next((r for r in results if r['label'] == 'status'), None)
    learned = [r for r in results if r['label'] not in
               ('random', 'greedy', 'status', 'script-ai', 'script-ai (basic)')]
    best = max(learned, key=lambda r: r['win_rate'], default=None)
    if best:
        print()
        if ship:
            d = 100 * (best['win_rate'] - ship['win_rate'])
            verdict = ('an improvement to the game' if d > 0
                       else 'a REGRESSION where it activates')
            print(f'vs the vanilla script AI (the shipping bar): {d:+.1f} points'
                  f'  - {verdict}')
        if base:
            d2 = 100 * (best['win_rate'] - base['win_rate'])
            print(f'vs StatusBrain (the research bar):           {d2:+.1f} points')
    print(f'{time.time()-t0:.0f}s')

    if a.json:
        with open(a.json, 'w') as fh:
            json.dump(dict(pool_version=C.POOL_VERSION, schema=C.SCHEMA,
                           battles=len(pool), bosses_only=a.bosses_only,
                           results=results), fh, indent=2)
        print(f'wrote {a.json}')


if __name__ == '__main__':
    main()

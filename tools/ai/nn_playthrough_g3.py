"""Walk FireRed in order against a progressing player, recording enemy decisions.

This is the Gen 3 equivalent of the generator that produced the best in-game
Gen 1 policy, and for the same reason: it is the only generator whose states are
drawn from the deployment distribution. A player starts in Littleroot with a
starter and walks all 76 chunks and ~386 battles to the Champion, gaining
experience, evolving, catching and rotating a team. Gyms are placed by badge
order, so Petalburg's is the fifth fight and not the second.

`--boss-repeat` replays the serious trainers - gym leaders, the Elite Four, the
Champion, rivals and the two evil teams' admins - to saturate the set with
skilled-trainer states. Repeats record decisions but award no experience, so the
level curve is unaffected.

**Read the level curve before trusting the data.** `--trace` prints player level
against gym-leader level at every badge; it should sit within a few levels
either way. It is what catches an ordering mistake - a route full of level 26
swimmers placed before the second badge will show up here and nowhere else.

A playthrough's team state is sequential, but generation can still fill a machine
when fewer runs than CPUs were requested. A cheap pilot walk snapshots the team
at progression boundaries; full-MCTS segments resume from those snapshots in
parallel and are reconstructed in run/segment order. `--segments 1` disables
this split, while the default chooses enough segments to occupy every CPU.

    python nn_playthrough_g3.py --runs 40 --iters 800 --boss-repeat 3 \
        --out out/nn_dataset_raw.npz
    python nn_playthrough_g3.py --runs 1 --iters 60 --trace
"""
import argparse
import collections
import os
import random
import sys
import time
import pickle
from multiprocessing import Pool

from gen3_cpu import available_cpus

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gen3_battle as BT
import gen3_data as D
import gen3_mcts as MC
import nn_contract_g3 as C
import nn_features_g3 as NF
import rom_parties_g3 as RP
import rom_player_g3 as PL
import rom_progression_g3 as RPG
from nn_brains_g3 import StatusBrain

# How far above the local trainers a player's catches and grinding may reach.
LEVEL_MARGIN = 3


class OneHotTeacher:
    """Adapts a deterministic brain to the recorder's visit-policy interface.

    `RecordingBrain` asks for a distribution over root actions. A heuristic has
    no distribution - it has an answer - so the label is one-hot on it. That is
    faithful rather than a simplification: the teacher really would play that
    move every time, and it means every recorded row carries full confidence
    instead of a visit share the min-confidence filter then has to judge.
    """

    def __init__(self, inner):
        self.inner = inner
        # the recorder logs the search's iteration count; a heuristic spends none
        self.last_iterations_used = 0

    def visit_policy(self, side, other, field):
        acts = BT.legal_actions(side)
        pick = self.inner.choose(side, other, field, None)
        out = [1.0 if a == pick else 0.0 for a in acts]
        if not any(out):                      # the brain named something illegal
            out = [1.0 / len(acts)] * len(acts)
        return out, acts

    def choose(self, side, other, field, rng):
        return self.inner.choose(side, other, field, rng)


class RecordingBrain:
    """Wraps the teacher and records (features, visit policy, legal mask).

    Visit counts rather than action values: a move the search explored once out
    of 300 gets a near-zero target whatever that one rollout happened to
    return, which is not true of a mean value.
    """

    def __init__(self, mcts, X, Y, M, iteration_counts=None):
        self.mcts = mcts
        self.X, self.Y, self.M = X, Y, M
        self.iteration_counts = iteration_counts

    def choose(self, side, other, field, rng):
        acts = BT.legal_actions(side)
        if len(acts) <= 1:
            return acts[0] if acts else 0
        visits, root_acts = self.mcts.visit_policy(side, other, field)

        y = [0.0] * C.NOUT
        mask = [0.0] * C.NOUT
        for act, v in zip(root_acts, visits):
            idx = BT.action_index(side, act)
            if idx is not None:
                y[idx] = v
                mask[idx] = 1.0
        total = sum(y)
        if total > 0:
            y = [v / total for v in y]
            self.X.append(NF.extract(side, other, field))
            self.Y.append(y)
            self.M.append(mask)
            if self.iteration_counts is not None:
                self.iteration_counts.append(self.mcts.last_iterations_used)

        best = max(range(len(root_acts)), key=lambda i: visits[i])
        return root_acts[best]


def chunk_list(upto='', starter='SQUIRTLE', rival_variants='all'):
    """The FireRed progression as a list, so segments have stable indices."""
    return list(RPG.chunks(upto=upto, starter=starter, rival_variants=rival_variants))


def play(seed, iters, X, Y, M, upto='', starter='SQUIRTLE', trace=False,
         catch=True, team_size=3, wild_battles=3, boss_repeat=1,
         counts=None, progress=False, tag='', prov=None, rival_variants='all',
         chunk_lo=0, chunk_hi=None, state=None, record=True, snapshot_at=(),
         adaptive=None, iteration_counts=None, rotate=False, roster='keep',
         spread=False, pilot_brain='mcts', decided_tiebreak=False,
         teacher='mcts', time_cost=False, student_brain=None):
    """Walk a whole playthrough or one contiguous progression segment.

    A resumed segment receives the player, battle count, win count and RNG state
    produced by a cheap pilot. Full-search segments only create training rows;
    their ordered concatenation reconstructs the requested runs.
    """
    if state is None:
        rng = random.Random(seed)
        player = PL.Player(starter=starter, catch=catch, rng=rng)
        battles = enemy_wins = 0
    else:
        player, battles, enemy_wins = state
        rng = player.rng

    chunks = chunk_list(upto, starter, rival_variants)
    if chunk_hi is None:
        chunk_hi = len(chunks)
    snapshots = {}

    for chunk_idx in range(chunk_lo, chunk_hi):
        if chunk_idx in snapshot_at:
            snapshots[chunk_idx] = (pickle.loads(pickle.dumps(player)),
                                    battles, enemy_wins)
        name, kind, trainer_ids, wild = chunks[chunk_idx]
        # A player's team tracks local difficulty. Without a cap, one
        # high-level encounter table lets them out-level the next three gyms.
        local = [m['level'] for t in trainer_ids
                 for m in D.TRAINERS[t]['party']]
        cap = max(local + player.levels() + [5]) + LEVEL_MARGIN
        near = [(lv, sp) for lv, sp in wild if lv <= cap]
        player.consider_catch(near, roster=roster)
        player.grind(near, wild_battles, rng, spread=spread)
        player.heal()

        for tid in trainer_ids:
            eteam = RP.build_team(tid, rng)
            if not eteam:
                continue
            pteam, participants = player.battle_team(size=team_size,
                                                     foe=eteam[0],
                                                     rotate=rotate)
            if not pteam:
                continue
            boss = RPG.is_boss(tid) or kind in ('GYM', 'E4')
            reps = boss_repeat if boss else 1
            canonical = RPG.is_canonical(tid, starter)
            for rep in range(reps):
                before = len(X)
                if student_brain is not None:
                    # DAgger: the caller supplies a brain that acts as the
                    # student and records the teacher's answer. The walk still
                    # progresses off the battle's real outcome, so the states
                    # are the ones the student's own play leads to.
                    brain = student_brain
                elif record and teacher == 'status':
                    # Measured on 16 real trainer battles, same fights for all:
                    #
                    #   greedy      4.9 turns   0.0% stall
                    #   status      5.0 turns   7.5% stall
                    #   MCTS 800   13.0 turns  70.7% stall
                    #   MCTS+time  11.1 turns  65.2% stall
                    #
                    # The search is eight times worse than the heuristic it
                    # samples from, at 2.6x the turns, for the same win rate -
                    # and the policy distilled from it inherits that (83.5%).
                    # A heuristic teacher is not a compromise here; it is the
                    # strongest teacher measured, and it needs no search, so
                    # generation costs a fraction of what MCTS costs.
                    inner = OneHotTeacher(StatusBrain())
                elif not record and pilot_brain != 'mcts':
                    # The pilot exists only to produce the team trajectory the
                    # segments resume from, and the trajectory is decided by who
                    # *won*, not by how well the enemy played. Running a search
                    # for that is the phase that cannot use the machine: there
                    # is one pilot per run, so 32 runs pin 32 cores no matter
                    # how many are free, while phase 2 has runs x segments.
                    inner = StatusBrain()
                else:
                    inner = MC.MCTSBrain(iterations=iters,
                                         rollout_brain=StatusBrain(),
                                         allow_switch=True,
                                         seed=seed + battles + 7919 * rep,
                                         regret_matching=False, use_prior=True,
                                         state_keyed=True, reuse_tree=True,
                                         decided_tiebreak=decided_tiebreak,
                                         time_cost=time_cost,
                                         **(adaptive or {}))
                if student_brain is None:
                    brain = (RecordingBrain(inner, X, Y, M, iteration_counts)
                             if record else inner)
                etm = [BT.clone_mon(m) for m in eteam]
                ptm = [BT.clone_mon(m) for m in pteam]
                r = BT.run_battle(brain, StatusBrain(), etm, ptm,
                                  seed=seed * 977 + battles + 104729 * rep)
                if counts is not None:
                    counts['boss' if boss else 'regular'] += len(X) - before
                if prov is not None:
                    outcome = (1 if r['enemy_won'] else
                               -1 if r['player_won'] else 0)
                    for _ in range(before, len(X)):
                        prov.append((1 if boss else 0,
                                     1 if r['enemy_won'] else 0,
                                     outcome))
                if rep or not canonical:
                    continue
                battles += 1
                enemy_wins += r['enemy_won']
                if not r['enemy_won']:
                    player.award([(m['species'], m['level']) for m in eteam],
                                 participants)
                if trace:
                    res = 'LOSS' if r['enemy_won'] else 'win '
                    note = f' [boss x{reps}]' if boss else ''
                    print(f'    {D.TRAINERS[tid]["display"]:<12} {res} '
                          f'L{max(m["level"] for m in eteam)}{note}')

        if trace and trainer_ids:
            boss_lv = [m['level'] for t in trainer_ids if RPG.is_boss(t) and RPG.is_canonical(t, starter)
                       for m in D.TRAINERS[t]['party']]
            top = max(player.levels())
            note = (f'  | boss L{max(boss_lv)} vs player L{top} '
                    f'({top - max(boss_lv):+d})') if boss_lv else ''
            print(f'  [{name}] top L{top}{note}  {player.describe()}')
        elif progress and trainer_ids:
            print(f'{tag}{name:<30} {battles:>3} battles, {len(X):>6,} rows, '
                  f'top L{max(player.levels())}', flush=True)

    if chunk_hi in snapshot_at:
        snapshots[chunk_hi] = (pickle.loads(pickle.dumps(player)),
                               battles, enemy_wins)
    return player, battles, enemy_wins, snapshots


def _weighted_split(n_chunks, segments, weights=None):
    """Split into exactly min(segments, chunks) nonempty contiguous ranges."""
    if not n_chunks:
        return []
    if weights is None:
        weights = [1] * n_chunks
    segments = min(max(1, segments), n_chunks)
    bounds, lo = [], 0
    for seg_idx in range(segments - 1):
        remaining_segments = segments - seg_idx
        max_hi = n_chunks - (remaining_segments - 1)
        target = sum(weights[lo:]) / remaining_segments
        acc, hi = 0, lo
        while hi < max_hi:
            next_acc = acc + weights[hi]
            if hi > lo and abs(target - acc) <= abs(next_acc - target):
                break
            acc = next_acc
            hi += 1
            if acc >= target:
                break
        hi = max(lo + 1, hi)
        bounds.append((lo, hi))
        lo = hi
    bounds.append((lo, n_chunks))
    return bounds


def _pilot_one(args):
    """Cheap sequential walk that snapshots the state each segment needs."""
    (seed, upto, starter, iters, catch, team_size, wild, run_idx,
     boundaries, ros, pilot_brain) = args
    player, battles, wins, snapshots = play(
        seed, iters, [], [], [], upto=upto, starter=starter, catch=catch,
        team_size=team_size, wild_battles=wild, boss_repeat=1, record=False,
        snapshot_at=set(boundaries), pilot_brain=pilot_brain, **ros)
    return (run_idx, snapshots, battles, wins, max(player.levels()))


def _run_segment(args):
    """Full-MCTS contiguous slice resumed from one pilot snapshot."""
    (seed, upto, starter, iters, catch, team_size, wild, boss_repeat,
     run_idx, seg_idx, lo, hi, state, adaptive, ros) = args
    X, Y, M, prov, iteration_counts = [], [], [], [], []
    counts = collections.Counter()
    t0 = time.time()
    base_battles, base_wins = state[1], state[2]
    _player, battles, wins, _ = play(
        seed, iters, X, Y, M, upto=upto, starter=starter, catch=catch,
        team_size=team_size, wild_battles=wild, boss_repeat=boss_repeat,
        counts=counts, prov=prov, chunk_lo=lo, chunk_hi=hi, state=state,
        adaptive=adaptive, iteration_counts=iteration_counts, **ros)
    print(f'  run {run_idx:>3} seg {seg_idx}: chunks {lo}-{hi - 1}, '
          f'{len(X):,} rows, {time.time() - t0:.0f}s', flush=True)
    return (run_idx, seg_idx, np.asarray(X, np.float32),
            np.asarray(Y, np.float32), np.asarray(M, np.float32),
            counts['boss'], counts['regular'], np.asarray(prov, np.int8),
            battles - base_battles, wins - base_wins,
            np.asarray(iteration_counts, np.int32))


def _run_one(args):
    """One unsplit playthrough in a worker."""
    (seed, upto, starter, iters, catch, team_size, wild, boss_repeat,
     run_idx, narrate, adaptive, ros) = args
    X, Y, M, prov, iteration_counts = [], [], [], [], []
    counts = collections.Counter()
    t0 = time.time()
    player, battles, wins, _ = play(
        seed, iters, X, Y, M, upto=upto, starter=starter, catch=catch,
        team_size=team_size, wild_battles=wild, boss_repeat=boss_repeat,
        counts=counts, progress=narrate, tag='    [run 0] ', prov=prov,
        adaptive=adaptive, iteration_counts=iteration_counts, **ros)
    print(f'  run {run_idx:>3} finished: {battles} battles, {len(X):,} rows, '
          f'top L{max(player.levels())}, {time.time() - t0:.0f}s', flush=True)
    return (run_idx, np.asarray(X, np.float32), np.asarray(Y, np.float32),
            np.asarray(M, np.float32), battles, wins, max(player.levels()),
            counts['boss'], counts['regular'], np.asarray(prov, np.int8),
            np.asarray(iteration_counts, np.int32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--upto', default='',
                    help='stop after this chunk; empty walks the whole game '
                         'through the Champion')
    ap.add_argument('--starter', default='SQUIRTLE',
                    choices=['BULBASAUR', 'CHARMANDER', 'SQUIRTLE'])
    ap.add_argument('--rival-variants', default='all',
                    choices=['all', 'matching'],
                    help='record all starter-dependent rival parties or only the matching branch')
    ap.add_argument('--runs', type=int, default=20)
    ap.add_argument('--iters', type=int, default=800,
                    help='MCTS iterations per recorded decision')
    ap.add_argument('--adaptive-iters', action='store_true',
                    help='stop clear, stable root policies early while keeping '
                         '--iters as the hard cap')
    ap.add_argument('--adaptive-min-iters', type=int, default=160,
                    help='minimum simulations before adaptive checks begin')
    ap.add_argument('--adaptive-check-every', type=int, default=40)
    ap.add_argument('--adaptive-stable-checks', type=int, default=3)
    ap.add_argument('--adaptive-top-share', type=float, default=0.45)
    ap.add_argument('--adaptive-margin', type=float, default=0.10)
    ap.add_argument('--team-size', type=int, default=6,
                    help='player party size; the ROM allows up to 6')
    ap.add_argument('--rotate', action=argparse.BooleanOptionalAction, default=True,
                    help='spread the lead across the roster instead of always '
                         'sending the hardest counter. Without it one Pokemon '
                         'that counters most of the roster fronts a large '
                         'share of every decision the AI ever sees')
    ap.add_argument('--roster', default='diverse', choices=['keep', 'diverse'],
                    help="'diverse' retires the least-used party member for an "
                         'unseen species and trains the newcomer to the '
                         "party's median level. The default stops catching "
                         'entirely once the party is full, so the roster '
                         'freezes for the rest of the run')
    ap.add_argument('--spread-grind', action=argparse.BooleanOptionalAction, default=True,
                    help='give the bench a catch-up pass in the grass as well '
                         'as the front, so a rotated-in species is worth using')
    ap.add_argument('--no-catch', action='store_true',
                    help='solo starter, no wild captures')
    ap.add_argument('--boss-repeat', type=int, default=3,
                    help='replay boss classes this many times for data')
    ap.add_argument('--wild', type=int, default=3,
                    help='wild battles per area; the level-curve knob')
    ap.add_argument('--out')
    ap.add_argument('--procs', type=int, default=available_cpus())
    ap.add_argument('--segments', type=int, default=0,
                    help='segments per run. 0 (default) automatically uses '
                         'ceil(procs/runs), 1 disables splitting')
    ap.add_argument('--teacher', default='status', choices=['mcts', 'status'],
                    help="'status' labels with the StatusBrain heuristic "
                         'instead of the search. On 16 real trainer battles '
                         'the heuristic stalls on 7.5%% of turns and the search '
                         'on 70.7%%, at half the turns and the same win rate - '
                         'and it needs no search, so generation is far cheaper')
    ap.add_argument('--time-cost', action='store_true',
                    help='discount the MCTS leaf value by turns so a wasted '
                         'turn costs something. Worth 70.7%% -> 65.2%% stall; '
                         'only affects --teacher mcts')
    ap.add_argument('--decided-tiebreak', action='store_true',
                    help='when every action the search looked at converges to '
                         'the same value, label the biggest hit instead of '
                         'whatever the visit counts landed on. Fires only where '
                         'the search reports no preference, so it overrides no '
                         'judgement it actually holds. See gen3_mcts.'
                         '_decided_tiebreak for the measurements behind it')
    ap.add_argument('--pilot-brain', default='heuristic',
                    choices=['mcts', 'heuristic'],
                    help="'heuristic' plays the pilot walk with StatusBrain "
                         'instead of a search. There is one pilot per run, so '
                         'phase 1 can only ever use as many cores as there are '
                         'runs - on a 230-CPU box with 32 runs that is 32 busy '
                         'and 198 idle. A heuristic pilot makes the phase '
                         'nearly free. Cost: the trajectory is decided by a '
                         'weaker enemy, so the player wins slightly more and '
                         'the level curve sits a little higher')
    ap.add_argument('--pilot-iters', type=int, default=40,
                    help='search budget for the cheap state-snapshot pilot')
    ap.add_argument('--trace', action='store_true')
    a = ap.parse_args()
    # the roster knobs travel as one dict so adding another does not mean
    # widening three parallel job tuples again
    ros = dict(rival_variants=a.rival_variants, rotate=a.rotate, roster=a.roster, spread=a.spread_grind,
               decided_tiebreak=a.decided_tiebreak, teacher=a.teacher,
               time_cost=a.time_cost)
    if min(a.runs, a.procs, a.iters, a.pilot_iters) < 1 or a.segments < 0:
        raise SystemExit('runs, procs, iters and pilot-iters must be positive; '
                         'segments must be non-negative')
    if a.adaptive_iters and not (1 <= a.adaptive_min_iters <= a.iters):
        raise SystemExit('adaptive-min-iters must be between 1 and --iters')
    if min(a.adaptive_check_every, a.adaptive_stable_checks) < 1:
        raise SystemExit('adaptive check interval and stable checks must be positive')
    if not (0.0 <= a.adaptive_margin <= a.adaptive_top_share <= 1.0):
        raise SystemExit('adaptive thresholds must satisfy 0 <= margin <= '
                         'top-share <= 1')

    adaptive = dict(
        adaptive_min_iterations=(a.adaptive_min_iters if a.adaptive_iters else 0),
        adaptive_check_every=a.adaptive_check_every,
        adaptive_stable_checks=a.adaptive_stable_checks,
        adaptive_top_share=a.adaptive_top_share,
        adaptive_margin=a.adaptive_margin)
    if a.adaptive_iters:
        earliest = (a.adaptive_min_iters
                    + (a.adaptive_stable_checks - 1) * a.adaptive_check_every)
        print(f'  adaptive MCTS: cap {a.iters}, earliest stop {earliest}, '
              f'check every {a.adaptive_check_every}, '
              f'{a.adaptive_stable_checks} stable checks')

    X, Y, M, PROV, ITER_COUNTS = [], [], [], [], []
    counts = collections.Counter()
    totals = []
    t0 = time.time()

    force_serial = a.trace or a.procs <= 1 or a.segments == 1
    if force_serial:
        for run_idx in range(a.runs):
            if a.trace:
                print(f'--- run {run_idx} ---')
            player, battles, wins, _ = play(
                1000 + run_idx, a.iters, X, Y, M, upto=a.upto,
                starter=a.starter, trace=a.trace, catch=not a.no_catch,
                team_size=a.team_size, wild_battles=a.wild,
                boss_repeat=a.boss_repeat, counts=counts,
                progress=(not a.trace and run_idx == 0), tag='    [run 0] ',
                prov=PROV, adaptive=adaptive, iteration_counts=ITER_COUNTS,
                **ros)
            totals.append((battles, wins, max(player.levels())))
            if not a.trace:
                print(f'  run {run_idx:>3} finished: {battles} battles, '
                      f'{len(X):,} rows total, top L{max(player.levels())}, '
                      f'{time.time() - t0:.0f}s', flush=True)
    else:
        segments = a.segments or max(1, -(-a.procs // a.runs))
        chunks = chunk_list(a.upto, a.starter, a.rival_variants)
        if segments > 1:
            # Boss repetitions dominate cost, so include them in the split.
            weights = []
            for _name, kind, trainer_ids, _wild in chunks:
                cost = sum(a.boss_repeat if (RPG.is_boss(tid) or
                           kind in ('GYM', 'E4')) else 1
                           for tid in trainer_ids)
                weights.append(max(1, cost))
            bounds = _weighted_split(len(chunks), segments, weights)
            segments = len(bounds)

        if segments > 1:
            tasks = a.runs * segments
            print(f'  splitting {a.runs} runs into {segments} segments each '
                  f'-> {tasks} full-search tasks on {a.procs} CPUs')
            boundaries = sorted({lo for lo, _hi in bounds} | {bounds[-1][1]})
            pilot_jobs = [(1000 + run_idx, a.upto, a.starter,
                           a.pilot_iters, not a.no_catch, a.team_size,
                           a.wild, run_idx, boundaries, ros, a.pilot_brain)
                          for run_idx in range(a.runs)]
            print(f'  phase 1: {a.runs} cheap pilot walks at '
                  f'{a.pilot_iters} iterations')
            snapshots_by_run, pilot_stats = {}, {}
            with Pool(min(a.procs, len(pilot_jobs))) as pool:
                for run_idx, snapshots, battles, wins, top in \
                        pool.imap_unordered(_pilot_one, pilot_jobs):
                    snapshots_by_run[run_idx] = snapshots
                    pilot_stats[run_idx] = (battles, wins, top)
            pilot_elapsed = time.time() - t0

            segment_jobs = []
            for run_idx in range(a.runs):
                for seg_idx, (lo, hi) in enumerate(bounds):
                    segment_jobs.append((
                        1000 + run_idx, a.upto, a.starter, a.iters,
                        not a.no_catch, a.team_size, a.wild, a.boss_repeat,
                        run_idx, seg_idx, lo, hi,
                        snapshots_by_run[run_idx][lo], adaptive, ros))
            print(f'  phase 2: {len(segment_jobs)} full-search segments '
                  f'across {a.procs} CPUs')
            collected = {}
            segment_totals = collections.defaultdict(
                lambda: [0, 0])
            with Pool(min(a.procs, len(segment_jobs))) as pool:
                done = 0
                for run_idx, seg_idx, x, y, m, nb, nr, pv, battles, wins, itc in \
                        pool.imap_unordered(_run_segment, segment_jobs):
                    collected[(run_idx, seg_idx)] = (x, y, m, pv, itc)
                    counts['boss'] += nb
                    counts['regular'] += nr
                    segment_totals[run_idx][0] += battles
                    segment_totals[run_idx][1] += wins
                    done += 1
                    rows = sum(len(part[0]) for part in collected.values())
                    elapsed = time.time() - t0
                    eta = elapsed / done * (len(segment_jobs) - done)
                    print(f'  == {done}/{len(segment_jobs)} segments, '
                          f'{rows:,} rows, {elapsed:.0f}s elapsed, '
                          f'eta {eta:.0f}s', flush=True)

            parts = [collected[(run_idx, seg_idx)]
                     for run_idx in range(a.runs)
                     for seg_idx in range(len(bounds))
                     if len(collected[(run_idx, seg_idx)][0])]
            if parts:
                X = np.vstack([part[0] for part in parts])
                Y = np.vstack([part[1] for part in parts])
                M = np.vstack([part[2] for part in parts])
                provenance = [part[3] for part in parts if len(part[3])]
                PROV = np.vstack(provenance) if provenance else PROV
                ITER_COUNTS = np.concatenate([part[4] for part in parts])
            totals = [(segment_totals[run_idx][0],
                       segment_totals[run_idx][1],
                       pilot_stats[run_idx][2])
                      for run_idx in range(a.runs)]
            total_elapsed = time.time() - t0
            print(f'  pilot phase used '
                  f'{100 * pilot_elapsed / max(1e-9, total_elapsed):.0f}% '
                  f'of wall time; reconstructed rows in run/segment order')
        else:
            jobs = [(1000 + run_idx, a.upto, a.starter, a.iters,
                     not a.no_catch, a.team_size, a.wild, a.boss_repeat,
                     run_idx, run_idx == 0, adaptive, ros)
                    for run_idx in range(a.runs)]
            collected = {}
            with Pool(min(a.procs, len(jobs))) as pool:
                done = 0
                for run_idx, x, y, m, battles, wins, top, nb, nr, pv, itc in \
                        pool.imap_unordered(_run_one, jobs):
                    collected[run_idx] = (x, y, m, pv, itc)
                    counts['boss'] += nb
                    counts['regular'] += nr
                    totals.append((battles, wins, top))
                    done += 1
                    rows = sum(len(part[0]) for part in collected.values())
                    elapsed = time.time() - t0
                    eta = elapsed / done * (len(jobs) - done)
                    print(f'  == {done}/{a.runs} runs, {rows:,} rows, '
                          f'{elapsed:.0f}s elapsed, eta {eta:.0f}s', flush=True)
            parts = [collected[run_idx] for run_idx in range(a.runs)
                     if len(collected[run_idx][0])]
            if parts:
                X = np.vstack([part[0] for part in parts])
                Y = np.vstack([part[1] for part in parts])
                M = np.vstack([part[2] for part in parts])
                PROV = np.vstack([part[3] for part in parts if len(part[3])])
                ITER_COUNTS = np.concatenate([part[4] for part in parts])

    battles = sum(total[0] for total in totals)
    wins = sum(total[1] for total in totals)
    print(f'\n{a.runs} playthroughs{" to " + a.upto if a.upto else ""}, '
          f'{battles} battles, {len(X):,} recorded decisions '
          f'in {time.time() - t0:.0f}s')
    print(f'  enemy win rate across the stretch: '
          f'{100 * wins / max(1, battles):.1f}%')
    total_rows = max(1, counts['boss'] + counts['regular'])
    print(f'  decisions from boss battles: {counts["boss"]:,} '
          f'({100 * counts["boss"] / total_rows:.1f}%), regular '
          f'{counts["regular"]:,} (--boss-repeat {a.boss_repeat})')
    levels = [total[2] for total in totals]
    if levels:
        print(f'  player top level at the end: min {min(levels)}, '
              f'median {sorted(levels)[len(levels) // 2]}, max {max(levels)}')
    ITER_COUNTS = np.asarray(ITER_COUNTS, np.int32)
    if a.adaptive_iters and len(ITER_COUNTS):
        full = int((ITER_COUNTS >= a.iters).sum())
        print(f'  adaptive iterations: mean {ITER_COUNTS.mean():.1f}, '
              f'median {np.median(ITER_COUNTS):.1f}, min {ITER_COUNTS.min()}, '
              f'max {ITER_COUNTS.max()}, full budget '
              f'{full:,}/{len(ITER_COUNTS):,} '
              f'({100 * full / len(ITER_COUNTS):.1f}%)')

    if a.out:
        X = np.asarray(X, np.float32)
        Y = np.asarray(Y, np.float32)
        M = np.asarray(M, np.float32)
        C.validate_dataset(X, Y, M, a.out)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        prov_array = np.asarray(PROV, np.int8).reshape(-1, 3)
        outcome = (prov_array[:, 2] if len(prov_array)
                   else np.empty(0, np.int8))
        np.savez_compressed(
            a.out, X=X, Y=Y, M=M,
            format_version=np.int64(C.FORMAT_VERSION),
            feature_schema=np.str_(C.SCHEMA),
            pool_version=np.int64(C.POOL_VERSION),
            pipeline_stage=np.str_('raw'),
            source=np.str_(f'playthrough:{a.starter}:{a.upto or "full"}:rivals-{a.rival_variants}'),
            prov=prov_array, outcome=outcome,
            generation_segments=np.int64(
                1 if force_serial else (segments if 'segments' in locals() else 1)),
            pilot_iterations=np.int64(
                a.pilot_iters if not force_serial and segments > 1 else 0),
            generation_iterations=np.int64(a.iters),
            adaptive_iterations=np.int8(a.adaptive_iters),
            adaptive_min_iterations=np.int64(
                a.adaptive_min_iters if a.adaptive_iters else 0),
            adaptive_check_every=np.int64(a.adaptive_check_every),
            adaptive_stable_checks=np.int64(a.adaptive_stable_checks),
            adaptive_top_share=np.float32(a.adaptive_top_share),
            adaptive_margin=np.float32(a.adaptive_margin),
            adaptive_mean_iterations=np.float32(
                ITER_COUNTS.mean() if len(ITER_COUNTS) else a.iters),
            adaptive_full_budget_fraction=np.float32(
                (ITER_COUNTS >= a.iters).mean() if len(ITER_COUNTS) else 1.0),
            generation_elapsed_seconds=np.float64(time.time() - t0))
        print(f'  wrote {a.out}: {len(X):,} rows')


if __name__ == '__main__':
    main()

"""Evaluate a FireRed policy against the trainers it will actually face.

`nn_benchmark_g3.py` scores a policy on held-out rows and on battles drawn from
the training distribution. Neither catches the failure that matters most: a
policy that locks onto one non-damaging move and never attacks. It loses, so the
win rate looks merely bad rather than broken, and the battle ends the same way
whether the AI fought or stood still.

The Gen 1 version of this tool found exactly that. The shipped `nn60_c70` model
picked DISABLE on 100% of its turns against a Route 3 Lass - 1,800 consecutive
decisions across six battles, never once attacking, every battle running to the
turn cap - while the POOL benchmark scored it 33.8% and called it healthy.

So this evaluates on the deployment distribution: real FireRed trainer parties, in game
order, against a player team carried forward by `rom_player_g3`. It reports the
things that make a policy unplayable rather than merely suboptimal:

  stall          a non-damaging move chosen while a damaging one was available
  stall|LOSING   the same, restricted to positions where the AI is behind on HP.
                 Stalling while ahead is a tempo choice; stalling while behind
                 is the AI declining to fight back.
  capped         battles that hit the turn cap without resolving

    python rom_eval_g3.py out/nn_model.npz --battles 120
"""
import argparse
import json
import collections
import os
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gen3_battle as BT
import gen3_data as D
import nn_playthrough_g3 as NP
from gen3_cpu import available_cpus
from nn_brains_g3 import NNBrain, StatusBrain, GreedyBrain


class Audit:
    """Runs a brain and records whether it is actually fighting."""

    def __init__(self, inner):
        self.inner = inner
        self.n = self.stalled = 0
        self.n_lose = self.stalled_lose = 0
        self.n_win = self.stalled_win = 0
        self.moves = collections.Counter()
        # "stall" alone cannot tell a Swords Dance from a policy that never
        # attacks at all. Setting up is one or two turns and then a hit; the
        # broken behaviour is a run of non-damaging turns that never ends.
        self.attacks = 0            # turns that actually dealt damage
        self.run = self.max_run = 0  # consecutive non-damaging turns

    @staticmethod
    def _frac(team):
        tot = sum(m['maxhp'] for m in team.mons)
        return sum(m['hp'] for m in team.mons) / max(1, tot)

    def choose(self, side, other, field, rng):
        a = self.inner.choose(side, other, field, rng)
        me = side.cur
        dmg = [BT.expected_damage(D.MOVES[mv], me, other.cur, field)
               for mv in me['moves']]
        self.n += 1
        losing = self._frac(side) < self._frac(other)
        if losing:
            self.n_lose += 1
        else:
            self.n_win += 1
        hit = False
        if isinstance(a, tuple):
            self.moves['(switch)'] += 1
        else:
            self.moves[D.MOVE_NAMES.get(me['moves'][a], str(me['moves'][a]))] += 1
            if a < len(dmg) and dmg[a] > 0:
                hit = True
            elif a < len(dmg) and dmg[a] <= 0 and max(dmg, default=0) > 0:
                self.stalled += 1
                if losing:
                    self.stalled_lose += 1
                else:
                    self.stalled_win += 1
        if hit:
            self.attacks += 1
            self.run = 0
        else:
            self.run += 1
            self.max_run = max(self.max_run, self.run)
        return a


def _make(spec):
    if spec == 'greedy':
        return GreedyBrain()
    if spec == 'status':
        return StatusBrain()
    if spec in ('script', 'script-ai'):
        # The game's own trainer AI. GreedyBrain and StatusBrain are heuristics
        # invented for this project; this is the thing a shipped policy actually
        # replaces, so it is the only baseline the shipping decision turns on.
        import gen3_script_ai as SA
        for name in ('ScriptAI', 'ScriptBrain', 'ScriptAIBrain'):
            cls = getattr(SA, name, None)
            if cls is not None:
                return cls()
        raise SystemExit('gen3_script_ai exposes no known brain class')
    if spec.startswith('mcts'):
        # The teacher itself, playing whole battles rather than labelling single
        # states. Distilled policies reproduce their labels faithfully on the
        # training rows (28.1% non-damaging against the teacher's 29.3%) and
        # then stall on 52.8% of turns in play. Either the teacher does the same
        # once it drives its own trajectory - which makes this distribution
        # drift - or it does not, and the gap is the student's.
        import gen3_mcts as MC
        parts = spec.split(':')
        iters = int(parts[1]) if len(parts) > 1 and parts[1] else 800
        opts = set(parts[2:])
        return MC.MCTSBrain(iterations=iters, rollout_brain=StatusBrain(),
                            allow_switch=True, seed=1234, use_prior=True,
                            state_keyed=True, reuse_tree=True,
                            adaptive_min_iterations=160,
                            adaptive_check_every=40,
                            adaptive_stable_checks=3,
                            time_cost='time' in opts,
                            decided_tiebreak='tb' in opts)
    return NNBrain(spec)


def _one(args):
    (eteam, pteam, seed), spec = args
    au = Audit(_make(spec))
    etm = [BT.clone_mon(m) for m in eteam]
    ptm = [BT.clone_mon(m) for m in pteam]
    r = BT.run_battle(au, StatusBrain(), etm, ptm, seed=seed)
    capped = int(not r['enemy_won'] and not r['player_won'])
    return (int(r['enemy_won']), r['turns'], au.n, au.stalled, au.moves,
            capped, au.n_lose, au.stalled_lose, au.n_win, au.stalled_win,
            au.attacks, au.max_run, int(au.attacks == 0 and au.n > 0))


def evaluate(spec, picked, procs):
    won = turns = n = stalled = capped = 0
    nl = sl = nw = sw = 0
    attacks = never_atk = 0
    runs = []
    moves = collections.Counter()
    with Pool(min(procs, len(picked))) as pool:
        for (w, t, dn, ds, mv, cap, dnl, dsl, dnw, dsw, atk, mr, never
             ) in pool.imap_unordered(_one, [(s, spec) for s in picked]):
            won += w; turns += t; n += dn; stalled += ds
            capped += cap; moves.update(mv)
            nl += dnl; sl += dsl; nw += dnw; sw += dsw
            attacks += atk; runs.append(mr); never_atk += never
    return dict(battles=len(picked), won=won, turns=turns / len(picked),
                decisions=n, stall=100 * stalled / max(1, n),
                stall_lose=100 * sl / max(1, nl),
                stall_win=100 * sw / max(1, nw),
                capped=capped, moves=moves, attacks=attacks,
                attack_share=100 * attacks / max(1, n),
                never_attacked=never_atk,
                med_run=sorted(runs)[len(runs)//2] if runs else 0,
                max_run=max(runs) if runs else 0)


def collect(battles, starter, team_size, wild, rotate, roster, spread):
    """Real (enemy team, player team, seed) triples from a cheap pilot walk.

    Mirrors `nn_playthrough_g3.play` exactly - same chunk order, same level cap,
    same catch and grind calls - but records the parties instead of fighting
    them. The point is that these are the fights a real walk produces, so the
    evaluation distribution is the deployment distribution.
    """
    import random
    import rom_progression_g3 as RPG
    import rom_parties_g3 as RP
    import rom_player_g3 as PL
    import gen3_data as D

    rng = random.Random(1000)
    player = PL.Player(starter=starter, rng=rng)
    chunks = RPG.chunks(upto='', starter=starter, rival_variants='matching')
    fights = []
    for name, kind, trainer_ids, wild_here in chunks:
        local = [m['level'] for t in trainer_ids
                 for m in D.TRAINERS[t]['party']]
        cap = max(local + player.levels() + [5]) + NP.LEVEL_MARGIN
        near = [(lv, sp) for lv, sp in wild_here if lv <= cap]
        player.consider_catch(near, roster=roster)
        player.grind(near, wild, rng, spread=spread)
        player.heal()
        for tid in trainer_ids:
            eteam = RP.build_team(tid, rng)
            if not eteam:
                continue
            pteam, parts = player.battle_team(size=team_size, foe=eteam[0],
                                              rotate=rotate)
            if not pteam:
                continue
            seed = 977 * (len(fights) + 1)
            fights.append(([BT.clone_mon(m) for m in eteam],
                           [BT.clone_mon(m) for m in pteam], seed))
            # Resolve the fight with the heuristic and award experience only on
            # a win, exactly as nn_playthrough_g3.play does. Awarding it
            # unconditionally - which this used to do, for speed - left the
            # player +8.3 levels above the enemy on average against the +1 to
            # +4 a real walk produces, so every policy was being scored on
            # positions more hopeless than it will ever meet, and on a
            # different distribution from the one it was trained on.
            r = BT.run_battle(StatusBrain(), StatusBrain(),
                              [BT.clone_mon(m) for m in eteam],
                              [BT.clone_mon(m) for m in pteam], seed=seed)
            if not r['enemy_won']:
                player.award([(m['species'], m['level']) for m in eteam], parts)
    step = max(1, len(fights) // battles)
    return fights[::step][:battles]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='+',
                    help="model .npz paths, or 'greedy' / 'status' baselines")
    ap.add_argument('--battles', type=int, default=120)
    ap.add_argument('--starter', default='SQUIRTLE')
    ap.add_argument('--team-size', type=int, default=6)
    ap.add_argument('--wild', type=int, default=7)
    ap.add_argument('--rotate', action='store_true', default=True)
    ap.add_argument('--roster', default='diverse')
    ap.add_argument('--spread-grind', action='store_true', default=True)
    ap.add_argument('--procs', type=int, default=available_cpus())
    ap.add_argument('--json', help='write machine-readable stall metrics')
    a = ap.parse_args()

    picked = collect(a.battles, a.starter, a.team_size, a.wild,
                     a.rotate, a.roster, a.spread_grind)
    print(f'{len(picked)} real trainer battles sampled across the walk\n',
          flush=True)
    print(f'  {"model":<24}{"turns":>7}{"attacks":>9}{"never":>7}'
          f'{"run:med":>9}{"run:max":>9}{"stall":>8}{"st|LOSE":>9}{"capped":>8}')
    results = {}
    for spec in a.models:
        r = evaluate(spec, picked, a.procs)
        results[spec] = r
        name = os.path.basename(spec).replace('.npz', '')
        print(f'  {name[:23]:<24}{r["turns"]:>7.1f}{r["attack_share"]:>8.1f}%'
              f'{r["never_attacked"]:>7}{r["med_run"]:>9}{r["max_run"]:>9}'
              f'{r["stall"]:>7.1f}%{r["stall_lose"]:>8.1f}%{r["capped"]:>8}')
    print('\n  attacks  = share of turns that actually dealt damage')
    print('  never    = battles in which it NEVER used a damaging move')
    print('  run:med  = median longest run of consecutive non-damaging turns')
    print('             (setting up is 1-2; a run of 10+ is a policy that has '
          'stopped fighting)')
    print('  stall    = non-damaging move chosen while a damaging one existed')
    if a.json:
        serial = {k: dict(v, moves=dict(v['moves'])) for k, v in results.items()}
        with open(a.json, 'w') as fh:
            json.dump(serial, fh, indent=2)
        print(f'  wrote {a.json}')


if __name__ == '__main__':
    main()

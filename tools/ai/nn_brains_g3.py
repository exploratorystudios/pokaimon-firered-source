"""The reference policies: rollout policy, evaluation opponents, and the net.

`StatusBrain` is the important one. It is the MCTS rollout policy, the player
model during dataset generation, and the benchmark opponent - so it has to be
strong enough that lines look different from one another (a random rollout
makes every line look equally bad and the search learns nothing) while staying
cheap enough to run millions of times.

Its rule is deliberately simple, and in Gen 1 that simple rule beat everything
more elaborate that was tried against it. The Gen 3 version adds the three
things that are free wins in this generation and invisible to a pure damage
policy: setting up when safe, switching out of a losing matchup, and not
throwing status at something that cannot be statused.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen3_battle as BT
import gen3_data as D
import gen3_stats as S
import gen3_status as ST

E = D.EFFECT_IDS


class GreedyBrain:
    """Highest expected damage, no switching. The floor to beat."""
    label = 'greedy'

    def choose(self, side, other, field, rng):
        acts = [a for a in BT.legal_actions(side, allow_switch=False)
                if isinstance(a, int)]
        if not acts:
            return 0
        return max(acts, key=lambda a: BT.expected_damage(
            D.MOVES[side.cur['moves'][a]], side.cur, other.cur, field))


class RandomBrain:
    label = 'random'

    def choose(self, side, other, field, rng):
        acts = BT.legal_actions(side)
        return rng.choice(acts) if acts else 0


class StatusBrain:
    """Damage first, but aware of status, setup and hopeless matchups.

    The rule, in order:

      1. If a move kills this turn on its minimum roll, use it.
      2. If the matchup is hopeless - they two-shot us, we cannot three-shot
         them - and a benched Pokemon trades better, switch.
      3. If the target has no status, we carry a primary sleep or paralysis
         move with a >=50% landing chance after immunities, the target is above
         ~45% HP, and nothing kills this turn - use the status move.
      4. If we are safe this turn (they cannot take more than ~35% of our HP)
         and a setup move is not yet near its cap, set up.
      5. Otherwise hit hardest.

    Rule 3 is the one that mattered most in Gen 1, where the equivalent doubled
    the enemy win rate. In Gen 3 it is worth less on its own because abilities
    block so much of it, which is exactly why the landing check has to run
    through `gen3_status.immune` rather than checking a type chart.
    """
    label = 'status'

    SETUP_EFFECTS = frozenset(x for x in (
        E.get('EFFECT_ATTACK_UP'), E.get('EFFECT_ATTACK_UP_2'),
        E.get('EFFECT_SPECIAL_ATTACK_UP'), E.get('EFFECT_SPECIAL_ATTACK_UP_2'),
        E.get('EFFECT_DEFENSE_UP'), E.get('EFFECT_DEFENSE_UP_2'),
        E.get('EFFECT_SPEED_UP_2'), E.get('EFFECT_DRAGON_DANCE'),
        E.get('EFFECT_BULK_UP'), E.get('EFFECT_CALM_MIND'),
        E.get('EFFECT_COSMIC_POWER')) if x is not None)

    STATUS_EFFECTS = frozenset(x for x in (
        E.get('EFFECT_SLEEP'), E.get('EFFECT_PARALYZE'),
        E.get('EFFECT_WILL_O_WISP'), E.get('EFFECT_TOXIC')) if x is not None)

    def choose(self, side, other, field, rng):
        me, foe = side.cur, other.cur
        acts = BT.legal_actions(side)
        moves = [a for a in acts if isinstance(a, int) and a < len(me['moves'])]
        switches = [a for a in acts if isinstance(a, tuple)]
        if not moves:
            return acts[0] if acts else 0

        weather = field.get('weather', 0)
        screens = BT.screens_against(field, foe.get('_side', 1))

        def dmg(a):
            return BT.expected_damage(D.MOVES[me['moves'][a]], me, foe, field)

        best_dmg = max(moves, key=dmg)

        # 1. a guaranteed kill this turn
        import gen3_damage as G
        for a in moves:
            rec = D.MOVES[me['moves'][a]]
            if not rec['power']:
                continue
            base = G.base_damage(rec, me, foe, weather, False, screens,
                                 BT.air_lock(me, foe))
            if base > 0 and base * 85 // 100 >= foe['hp'] and \
                    G.accuracy(rec, me, foe, weather) >= 0.85:
                return a

        incoming = max((BT.expected_damage(D.MOVES[mv], foe, me, field)
                        for mv in foe['moves']), default=0.0)
        our_best = dmg(best_dmg)

        # 2. a hopeless matchup with a better answer on the bench
        if switches and incoming * 2 >= me['hp'] and our_best * 3 < foe['hp']:
            def bench_score(sw):
                cand = side.mons[sw[1]]
                out = max((BT.expected_damage(D.MOVES[mv], cand, foe, field)
                           for mv in cand['moves']), default=0.0)
                inc = max((BT.expected_damage(D.MOVES[mv], foe, cand, field)
                           for mv in foe['moves']), default=1.0)
                return out / max(1e-6, inc)
            best_sw = max(switches, key=bench_score)
            if bench_score(best_sw) > 1.2:
                return best_sw

        # 3. a status move that will actually land and buy a turn
        if not foe.get('status') and foe['hp'] * 100 > foe['maxhp'] * 45:
            safeguard = field['sides'][foe.get('_side', 1)].get('safeguard', 0) > 0
            for a in moves:
                rec = D.MOVES[me['moves'][a]]
                if rec['effect'] not in self.STATUS_EFFECTS:
                    continue
                chance, status = ST.landing_chance(rec, foe, weather, safeguard)
                if status is None or chance < 0.5:
                    continue
                if G.accuracy(rec, me, foe, weather) < 0.5:
                    continue
                return a

        # 4. free turn: set up rather than chip
        if incoming * 100 < me['hp'] * 35:
            for a in moves:
                rec = D.MOVES[me['moves'][a]]
                if rec['effect'] not in self.SETUP_EFFECTS:
                    continue
                # skip a boost that is already at or near the cap, which is
                # where the Gen 1 policy wasted 85% of its stat moves
                changes = S.stat_changes(rec['effect'])
                if all(S.stage_of(me, st) + dl > S.MAX_STAGE
                       or S.stage_of(me, st) >= 4
                       for st, dl, on_self in changes if on_self):
                    continue
                return a

        return best_dmg


class NNBrain:
    """The learned policy, in float. Matches the ROM's argmax, not its arithmetic.

    `nn_fixed_sim_g3.py` is the one that reproduces the ROM exactly; this is the
    fast path used during training and evaluation.
    """
    label = 'NN'

    def __init__(self, path, label='NN'):
        import numpy as np
        import nn_contract_g3 as C
        m = np.load(path)
        C.validate_model(m, path)
        self.W1 = m['W1'].astype('float32') * float(m['W1_scale'])
        self.b1 = m['b1'].astype('float32') * float(m['b1_scale'])
        self.W2 = m['W2'].astype('float32') * float(m['W2_scale'])
        self.b2 = m['b2'].astype('float32') * float(m['b2_scale'])
        self.label = label

    def choose(self, side, other, field, rng):
        import numpy as np
        import nn_features_g3 as NF
        acts = BT.legal_actions(side)
        if len(acts) <= 1:
            return acts[0] if acts else 0
        x = np.asarray(NF.extract(side, other, field), dtype='float32')
        out = np.maximum(0.0, x @ self.W1 + self.b1) @ self.W2 + self.b2
        best, bv = None, -1e18
        for a in acts:
            i = BT.action_index(side, a)
            if i is not None and out[i] > bv:
                best, bv = a, out[i]
        return best if best is not None else acts[0]


BRAINS = {'greedy': GreedyBrain, 'random': RandomBrain, 'status': StatusBrain}

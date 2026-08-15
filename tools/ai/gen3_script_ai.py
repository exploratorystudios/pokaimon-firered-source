"""The game's own trainer AI, reimplemented well enough to benchmark against.

This is the baseline that decides whether shipping is worth it, and it was
missing from the benchmark until embarrassingly late. `GreedyBrain` and
`StatusBrain` are heuristics invented for this project; beating them is a
research result. The thing the learned policy actually *replaces* is
`src/battle_ai_script_commands.c` driving `data/battle_ai_scripts.s`, and
beating **that** is the shipping decision. A policy can lose to StatusBrain and
still be a large improvement to the game.

Scope, honestly stated
----------------------
This reimplements the three scripts the game gives its competent trainers:

    AI_SCRIPT_CHECK_BAD_MOVE   discourage moves that do nothing
    AI_SCRIPT_TRY_TO_FAINT     prefer moves that KO, and the strongest move
    AI_SCRIPT_CHECK_VIABILITY  per-effect adjustments

It is an **approximation**, not a transliteration. `battle_ai_scripts.s` is
~2000 lines of assembly macros with dozens of effect-specific branches; what is
here covers the branches that fire in ordinary play - the KO check, the "not
most powerful move" penalty, type immunities, redundant status, redundant stat
boosts, healing at high HP, and the common setup/status effects. Rarely-taken
branches are omitted.

Where that matters: an omitted penalty makes this baseline look *better* than
the real AI, so a policy that beats this is very likely to beat the real one.
An omitted bonus does the reverse. The net direction is not provable from here,
so treat a narrow win over this baseline as unproven and a wide one as real.
The unambiguous test is two ROMs in an emulator, which is out of scope for the
Python harness.

Scores start at 100, exactly as `BattleAI_SetupAIData` initialises them, and the
highest scorer wins with ties broken at random - the same rule as
`ChooseMoveOrAction_Singles`.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen3_abilities as AB
import gen3_battle as BT
import gen3_damage as G
import gen3_data as D
import gen3_stats as S
import gen3_status as ST

E = D.EFFECT_IDS
T = D.TYPE_IDS
A = D.ABILITY_IDS

BASE_SCORE = 100

# EFFECT -> the stat it raises on the user, for the redundancy checks the real
# AI does in AI_CV_AttackUp and friends.
_SELF_UP = {
    E.get('EFFECT_ATTACK_UP'): S.ATK, E.get('EFFECT_ATTACK_UP_2'): S.ATK,
    E.get('EFFECT_DEFENSE_UP'): S.DEF, E.get('EFFECT_DEFENSE_UP_2'): S.DEF,
    E.get('EFFECT_SPEED_UP_2'): S.SPE,
    E.get('EFFECT_SPECIAL_ATTACK_UP'): S.SPA,
    E.get('EFFECT_SPECIAL_ATTACK_UP_2'): S.SPA,
    E.get('EFFECT_SPECIAL_DEFENSE_UP_2'): S.SPD,
}
_SELF_UP.pop(None, None)

_FOE_DOWN = {
    E.get('EFFECT_ATTACK_DOWN'): S.ATK, E.get('EFFECT_ATTACK_DOWN_2'): S.ATK,
    E.get('EFFECT_DEFENSE_DOWN'): S.DEF, E.get('EFFECT_DEFENSE_DOWN_2'): S.DEF,
    E.get('EFFECT_SPEED_DOWN'): S.SPE, E.get('EFFECT_SPEED_DOWN_2'): S.SPE,
    E.get('EFFECT_ACCURACY_DOWN'): S.ACC,
    E.get('EFFECT_SPECIAL_DEFENSE_DOWN_2'): S.SPD,
}
_FOE_DOWN.pop(None, None)

_HEAL = {E.get(k) for k in ('EFFECT_RESTORE_HP', 'EFFECT_SOFTBOILED',
                            'EFFECT_MORNING_SUN', 'EFFECT_SYNTHESIS',
                            'EFFECT_MOONLIGHT', 'EFFECT_REST')} - {None}

_STATUS_EFFECTS = {E.get(k) for k in ('EFFECT_SLEEP', 'EFFECT_PARALYZE',
                                      'EFFECT_TOXIC', 'EFFECT_POISON',
                                      'EFFECT_WILL_O_WISP')} - {None}


class ScriptAIBrain:
    """An approximation of the vanilla Emerald trainer AI.

    `flags` selects which scripts run, mirroring a trainer's `aiFlags`. The
    default is the set the game gives gym leaders and the Elite Four.
    """
    label = 'script-ai'

    def __init__(self, check_bad_move=True, try_to_faint=True,
                 check_viability=True, label=None):
        self.check_bad_move = check_bad_move
        self.try_to_faint = try_to_faint
        self.check_viability = check_viability
        if label:
            self.label = label

    # ---------------------------------------------------------- the scripts

    def _cbm(self, score, rec, me, foe, field):
        """AI_CheckBadMove: discourage what provably accomplishes nothing."""
        # A move the target is immune to. The real script drops this hard.
        if rec['power'] > 0:
            if G.type_effectiveness(rec, me, foe) == 0.0 or AB.absorbs(foe, rec):
                return score - 10
        # Status that cannot land: already statused, immune, or Safeguard.
        if rec['effect'] in _STATUS_EFFECTS:
            safeguard = field['sides'][foe.get('_side', 1)].get('safeguard', 0) > 0
            chance, status = ST.landing_chance(rec, foe, field.get('weather', 0),
                                               safeguard)
            if status is None or chance <= 0.0:
                score -= 10
        # Healing at high HP is discouraged (AI_CV_Heal-ish).
        if rec['effect'] in _HEAL and me['hp'] * 100 > me['maxhp'] * 90:
            score -= 8
        # A stat boost already at the cap does nothing.
        stat = _SELF_UP.get(rec['effect'])
        if stat is not None and S.stage_of(me, stat) >= S.MAX_STAGE:
            score -= 10
        stat = _FOE_DOWN.get(rec['effect'])
        if stat is not None and S.stage_of(foe, stat) <= -S.MAX_STAGE:
            score -= 10
        # Explosion-style self-KO when it will not finish the job.
        if rec['effect'] == E.get('EFFECT_EXPLOSION'):
            score -= 2
        return score

    def _ttf(self, score, rec, me, foe, field, best_damage):
        """AI_TryToFaint: reward a KO, penalise anything not the strongest move."""
        if rec['power'] < 2:
            return score
        dmg = BT.expected_damage(rec, me, foe, field)
        acc = G.accuracy(rec, me, foe, field.get('weather', 0))
        if dmg >= foe['hp'] and acc >= 0.5:
            score += 4
            # priority is what the real script encourages when it can finish
            if rec['priority'] > 0:
                score += 1
        elif dmg < best_damage:
            score -= 1                    # MOVE_NOT_MOST_POWERFUL
        eff = G.type_effectiveness(rec, me, foe)
        if eff >= 4.0:
            score += 1
        return score

    def _cv(self, score, rec, me, foe, field):
        """AI_CheckViability: the per-effect adjustments, abridged."""
        eff = rec['effect']

        if eff == E.get('EFFECT_SLEEP'):
            score += 1 if not foe.get('status') else -2
        elif eff in (E.get('EFFECT_TOXIC'), E.get('EFFECT_POISON')):
            # discouraged when the target is nearly dead anyway
            score += 1 if foe['hp'] * 2 > foe['maxhp'] else -2
        elif eff == E.get('EFFECT_PARALYZE'):
            score += 1 if BT.effective_speed(foe, field) > \
                BT.effective_speed(me, field) else -1
        elif eff in _SELF_UP:
            # setup is discouraged when hurt, encouraged at full health
            if me['hp'] * 100 < me['maxhp'] * 60:
                score -= 2
            else:
                score += 1
        elif eff in _FOE_DOWN:
            score += 1 if me['hp'] * 100 > me['maxhp'] * 70 else -2
        elif eff in _HEAL:
            if me['hp'] * 100 < me['maxhp'] * 40:
                score += 2
            else:
                score -= 2
        elif eff == E.get('EFFECT_DREAM_EATER'):
            score += 1 if foe.get('status') == ST.SLEEP else -8
        elif eff == E.get('EFFECT_ABSORB'):
            score += 1
        elif eff in (E.get('EFFECT_LIGHT_SCREEN'), E.get('EFFECT_REFLECT')):
            score += 1 if me.get('turns_out', 0) == 0 else -2
        elif eff == E.get('EFFECT_PROTECT'):
            score -= 1 if me.get('protect_streak', 0) else 0
        elif eff == E.get('EFFECT_EXPLOSION'):
            score -= 1
        elif eff == E.get('EFFECT_ROAR'):
            score -= 2
        return score

    # -------------------------------------------------------------- choose

    def choose(self, side, other, field, rng):
        me, foe = side.cur, other.cur
        acts = [a for a in BT.legal_actions(side, allow_switch=False)
                if isinstance(a, int) and a < len(me['moves'])]
        if not acts:
            return 0

        damages = {a: BT.expected_damage(D.MOVES[me['moves'][a]], me, foe, field)
                   for a in acts}
        best_damage = max(damages.values(), default=0.0)

        scores = {}
        for a in acts:
            rec = D.MOVES[me['moves'][a]]
            sc = BASE_SCORE
            if self.check_bad_move:
                sc = self._cbm(sc, rec, me, foe, field)
            if self.try_to_faint:
                sc = self._ttf(sc, rec, me, foe, field, best_damage)
            if self.check_viability:
                sc = self._cv(sc, rec, me, foe, field)
            scores[a] = sc

        top = max(scores.values())
        best = [a for a in acts if scores[a] == top]
        # ChooseMoveOrAction_Singles breaks ties at random.
        return best[rng.randrange(len(best))] if len(best) > 1 else best[0]


class ScriptAIDumbBrain(ScriptAIBrain):
    """Only CHECK_BAD_MOVE, which is what ordinary route trainers get.

    Most of the 777 trainers in the game carry this alone, so it is the honest
    baseline for "what a player actually fights most of the time".
    """
    label = 'script-ai (basic)'

    def __init__(self):
        super().__init__(check_bad_move=True, try_to_faint=False,
                         check_viability=False)


if __name__ == '__main__':
    import random
    import nn_benchmark_g3 as B
    from gen3_cpu import available_cpus
    from nn_brains_g3 import GreedyBrain, RandomBrain, StatusBrain
    pool = B.benchmark_pool(120, 0)
    for brain in (RandomBrain(), ScriptAIDumbBrain(), ScriptAIBrain(),
                  GreedyBrain(), StatusBrain()):
        r = B.run(brain, pool, procs=available_cpus())
        print(f'  {r["label"]:<22} {100*r["win_rate"]:5.1f}%  '
              f'{r["mean_turns"]:5.1f} turns')

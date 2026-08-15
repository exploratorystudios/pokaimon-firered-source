"""Feature extraction for the learned Emerald policy.

Single source of truth: the trainer, the dataset generator and the C
implementation in `src/battle_ai_policy.c` must all agree exactly. A mismatch
here degrades accuracy silently and looks like a bad model rather than a bad
feature pipeline, so it lives in one place and has its own differential test
(`nn_feature_difftest_g3.py`).

Everything is a ratio in roughly [0, 1.5], so the policy transfers across level
and stat scales rather than memorising particular Pokemon. Nothing is a raw
species id: a policy that learns "Gyarados is dangerous" cannot generalise to
the Pokemon it has not seen, and Emerald has 386.

Layout (116 features)
---------------------
    0..63    4 moves x 16:
             0  expected damage vs the target's remaining HP
             1  expected damage vs the target's full bar
             2  guaranteed KO (minimum roll kills)
             3  likely KO (expected damage kills)
             4  accuracy, including stages, weather and abilities
             5  is a healing move
             6  status landing probability, after immunities
             7  raises own offence
             8  raises own defence/speed
             9  lowers a foe stat
            10  priority, normalised
            11  the move would be resisted or blocked outright
            12  makes contact (matters against Static/Rough Skin/Flame Body)
            13  is a multi-hit move
            14  has recoil or a self-inflicted drawback
            15  is currently unusable (Disable/Taunt/Torment/no PP)

    64..66   incoming threat: vs remaining HP, vs full bar, lethal now
    67,68    own / foe HP fraction
    69..74   own then foe status (asleep, paralysed, other)
    75,76    own sleep counter, foe sleep counter (turns/7)
    77,78    own toxic counter, foe toxic counter
    79..92   own then foe stat stages, 7 each, as (stage + 6) / 12
    93       our side moves first
    94,95    own / foe Pokemon remaining, /6
    96       best bench matchup relative to the current one
    97       second-best bench matchup relative to the current one
    98..102  per-switch-slot: that bench Pokemon's matchup, 5 slots
    103,104  own / foe held item is present
    105,106  own / foe has a damage-relevant ability
    107..110 weather one-hot beyond none (rain, sun, sand, hail)
    111,112  reflect / light screen up against us
    113      safeguard protecting the foe
    114      spikes on our side
    115      our active Pokemon is trapped and cannot switch

The output head is 4 moves + 5 switch slots, sized up front. Retrofitting an
output head is worse than retrofitting inputs, and this one is wide enough for
a full team.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen3_abilities as AB
import gen3_battle as BT
import gen3_damage as G
import gen3_data as D
import gen3_effects as EF
import gen3_items as IT
import gen3_stats as S
import gen3_status as ST
from nn_contract_g3 import MAX_SWITCH, NFEAT, NMOVES, NOUT, PER_MOVE

A = D.ABILITY_IDS
T = D.TYPE_IDS
E = D.EFFECT_IDS

HEAL_EFFECTS = frozenset(x for x in (
    E.get('EFFECT_RESTORE_HP'), E.get('EFFECT_SOFTBOILED'),
    E.get('EFFECT_MORNING_SUN'), E.get('EFFECT_SYNTHESIS'),
    E.get('EFFECT_MOONLIGHT'), E.get('EFFECT_REST'),
    E.get('EFFECT_SWALLOW'), E.get('EFFECT_WISH')) if x is not None)

RECOIL_EFFECTS = frozenset(x for x in (
    E.get('EFFECT_RECOIL'), E.get('EFFECT_DOUBLE_EDGE'),
    E.get('EFFECT_EXPLOSION'), E.get('EFFECT_RECOIL_IF_MISS'),
    E.get('EFFECT_OVERHEAT'), E.get('EFFECT_SUPERPOWER'),
    E.get('EFFECT_MEMENTO'), E.get('EFFECT_BELLY_DRUM')) if x is not None)

MULTIHIT_EFFECTS = frozenset(x for x in (
    E.get('EFFECT_MULTI_HIT'), E.get('EFFECT_DOUBLE_HIT'),
    E.get('EFFECT_TWINEEDLE'), E.get('EFFECT_TRIPLE_KICK'),
    E.get('EFFECT_BEAT_UP')) if x is not None)

# Abilities that change how much damage is dealt or taken. The policy does not
# need to know *which* ability - it needs to know that the usual arithmetic does
# not apply, which is enough to make it hedge.
DAMAGE_ABILITIES = frozenset(x for x in (
    A.get('ABILITY_LEVITATE'), A.get('ABILITY_WONDER_GUARD'),
    A.get('ABILITY_FLASH_FIRE'), A.get('ABILITY_VOLT_ABSORB'),
    A.get('ABILITY_WATER_ABSORB'), A.get('ABILITY_THICK_FAT'),
    A.get('ABILITY_HUGE_POWER'), A.get('ABILITY_PURE_POWER'),
    A.get('ABILITY_GUTS'), A.get('ABILITY_MARVEL_SCALE'),
    A.get('ABILITY_INTIMIDATE'), A.get('ABILITY_STURDY'),
    A.get('ABILITY_BATTLE_ARMOR'), A.get('ABILITY_SHELL_ARMOR'),
    A.get('ABILITY_OVERGROW'), A.get('ABILITY_BLAZE'),
    A.get('ABILITY_TORRENT'), A.get('ABILITY_SWARM')) if x is not None)

MAX_PRIORITY = 5.0


def _clip(x, hi=1.5):
    return max(0.0, min(hi, x))


def incoming(me, foe, field):
    """The foe's best expected damage against us."""
    return max((BT.expected_damage(D.MOVES[mv], foe, me, field)
                for mv in foe['moves']), default=0.0)


def _matchup(me, foe, field):
    """How favourably `me` trades with `foe`: damage out over damage in."""
    out = max((BT.expected_damage(D.MOVES[mv], me, foe, field)
               for mv in me['moves']), default=0.0)
    inc = max((BT.expected_damage(D.MOVES[mv], foe, me, field)
               for mv in foe['moves']), default=0.0)
    return out / max(1e-6, inc)


def _min_roll(rec, att, dfd, field):
    """The lowest damage a connecting, non-critical hit can do.

    A KO feature built on *expected* damage reads a 100-damage move at 70%
    accuracy as 70 and never registers it as lethal. The guaranteed-KO column
    has to use the minimum roll or it means nothing.
    """
    base = G.base_damage(rec, att, dfd, field.get('weather', 0), False,
                         BT.screens_against(field, dfd.get('_side', 1)),
                         BT.air_lock(att, dfd))
    if base <= 0:
        return 0
    return max(1, base * 85 // 100)


def extract(side, other, field=None):
    """Feature vector for the side about to act."""
    field = field or BT.new_field()
    me, foe = side.cur, other.cur
    weather = field.get('weather', 0)
    f = []

    for i in range(NMOVES):
        if i >= len(me['moves']):
            f += [0.0] * PER_MOVE
            continue
        mv = me['moves'][i]
        rec = D.MOVES[mv]
        exp = BT.expected_damage(rec, me, foe, field)
        worst = _min_roll(rec, me, foe, field)
        acc = G.accuracy(rec, me, foe, weather)
        safeguard = field['sides'][foe.get('_side', 1)].get('safeguard', 0) > 0
        chance, _status = ST.landing_chance(rec, foe, weather, safeguard)

        # Stat effects, properly represented. A single "raises a stat" flag
        # cannot distinguish Swords Dance from Sand-Attack, and a policy that
        # cannot tell them apart uses both at the +-6 cap where they do nothing.
        off_up = def_up = foe_down = 0.0
        for stat, delta, on_self in S.stat_changes(rec['effect']):
            mag = min(1.0, abs(delta) / 2.0)
            if S.is_secondary_stat_effect(rec['effect']):
                mag *= 0.4
            if on_self and delta > 0:
                if stat in (S.ATK, S.SPA):
                    off_up = max(off_up, mag)
                else:
                    def_up = max(def_up, mag)
            elif not on_self and delta < 0:
                foe_down = max(foe_down, mag)

        tmul = G.type_effectiveness(rec, me, foe) if rec['power'] else 1.0
        blocked = 1.0 if (rec['power'] and (tmul < 1.0 or
                                            AB.absorbs(foe, rec))) else 0.0

        f += [
            _clip(exp / max(1, foe['hp'])),
            _clip(exp / max(1, foe['maxhp'])),
            1.0 if worst >= foe['hp'] and worst > 0 else 0.0,
            1.0 if exp >= foe['hp'] and exp > 0 else 0.0,
            acc,
            1.0 if rec['effect'] in HEAL_EFFECTS else 0.0,
            chance,
            off_up,
            def_up,
            foe_down,
            (rec['priority'] + MAX_PRIORITY) / (2 * MAX_PRIORITY),
            blocked,
            1.0 if rec['flags'] & AB.CONTACT_FLAG else 0.0,
            1.0 if rec['effect'] in MULTIHIT_EFFECTS else 0.0,
            1.0 if rec['effect'] in RECOIL_EFFECTS else 0.0,
            0.0 if EF.usable(me, mv) else 1.0,
        ]

    # How hard the opponent hits us. Without this the policy cannot tell a safe
    # turn from a lethal one, which is what every setup, heal and switch
    # decision actually turns on.
    inc = incoming(me, foe, field)
    f += [_clip(inc / max(1, me['hp'])),
          _clip(inc / max(1, me['maxhp'])),
          1.0 if inc >= me['hp'] and inc > 0 else 0.0]

    f += [me['hp'] / me['maxhp'], foe['hp'] / foe['maxhp']]

    def status_bits(m):
        s = m.get('status')
        return [1.0 if s == ST.SLEEP else 0.0,
                1.0 if s == ST.PARALYSIS else 0.0,
                1.0 if s in (ST.POISON, ST.TOXIC, ST.BURN, ST.FREEZE) else 0.0]

    f += status_bits(me) + status_bits(foe)
    # Graded counters, not flags. The remaining sleep turns are the difference
    # between a free turn and a wasted one, and the ROM has the counter anyway.
    f += [min(1.0, me.get('sleep_turns', 0) / 7.0),
          min(1.0, foe.get('sleep_turns', 0) / 7.0)]
    f += [min(1.0, me.get('toxic_counter', 0) / 15.0),
          min(1.0, foe.get('toxic_counter', 0) / 15.0)]

    def stage_bits(m):
        st = m.get('stages', {})
        # (stage + 6) / 12, not stage / 6: the fixed-point input domain in the
        # ROM is unsigned and clamps at zero, so the obvious encoding maps every
        # stat *drop* onto the same value as neutral and makes Screech and
        # Intimidate invisible.
        return [(st.get(k, 0) + 6) / 12.0 for k in
                (S.ATK, S.DEF, S.SPE, S.SPA, S.SPD, S.ACC, S.EVA)]

    f += stage_bits(me) + stage_bits(foe)

    f += [1.0 if BT.effective_speed(me, field, foe) >=
          BT.effective_speed(foe, field, me) else 0.0]

    f += [len(side.alive()) / 6.0, len(other.alive()) / 6.0]

    bench_slots = side.bench()[:MAX_SWITCH]
    cur_ratio = _matchup(me, foe, field)
    bench_ratios = [_matchup(side.mons[i], foe, field) for i in bench_slots]
    ranked = sorted(bench_ratios, reverse=True)
    for k in range(2):
        val = ranked[k] if k < len(ranked) else cur_ratio
        f.append(_clip(val / max(1e-6, cur_ratio), 3.0) / 3.0)
    # Per-slot matchup, aligned with the switch output slots so the policy can
    # tell slot 2 from slot 4 rather than only "somebody on the bench is good".
    for k in range(MAX_SWITCH):
        val = bench_ratios[k] if k < len(bench_ratios) else 0.0
        f.append(_clip(val / max(1e-6, cur_ratio), 3.0) / 3.0
                 if k < len(bench_ratios) else 0.0)

    f += [1.0 if me.get('item') else 0.0, 1.0 if foe.get('item') else 0.0]
    f += [1.0 if me.get('ability') in DAMAGE_ABILITIES else 0.0,
          1.0 if foe.get('ability') in DAMAGE_ABILITIES else 0.0]

    f += [1.0 if weather == w else 0.0 for w in (1, 2, 3, 4)]

    my_side = field['sides'][me.get('_side', 0)]
    foe_side = field['sides'][foe.get('_side', 1)]
    f += [1.0 if foe_side.get('reflect', 0) > 0 else 0.0,
          1.0 if foe_side.get('light_screen', 0) > 0 else 0.0,
          1.0 if foe_side.get('safeguard', 0) > 0 else 0.0,
          1.0 if my_side.get('spikes', 0) > 0 else 0.0]

    trapped = (me.get('mean_looked') or me.get('trapped', 0) > 0
               or AB.traps(me, foe))
    f += [1.0 if trapped else 0.0]

    assert len(f) == NFEAT, f'feature count drifted: {len(f)} != {NFEAT}'
    return f


def action_index(side, act):
    """Map an action onto a fixed output slot. Delegates to the sim so the
    dataset, the trainer and the ROM cannot disagree about slot meaning."""
    return BT.action_index(side, act)


def action_for_index(side, idx):
    return BT.action_for_index(side, idx)


def feature_names():
    """Human-readable column names, for ablations and disagreement dumps."""
    per_move = ['dmg_vs_hp', 'dmg_vs_max', 'certain_ko', 'likely_ko', 'accuracy',
                'is_heal', 'status_chance', 'self_off_up', 'self_def_up',
                'foe_stat_down', 'priority', 'blocked', 'contact', 'multihit',
                'recoil', 'unusable']
    names = [f'move{i}_{n}' for i in range(NMOVES) for n in per_move]
    names += ['inc_vs_hp', 'inc_vs_max', 'inc_lethal', 'my_hp', 'foe_hp']
    for who in ('my', 'foe'):
        names += [f'{who}_asleep', f'{who}_para', f'{who}_other_status']
    names += ['my_sleep_turns', 'foe_sleep_turns', 'my_toxic', 'foe_toxic']
    for who in ('my', 'foe'):
        names += [f'{who}_stage_{s}' for s in
                  ('atk', 'def', 'spe', 'spa', 'spd', 'acc', 'eva')]
    names += ['moves_first', 'my_alive', 'foe_alive',
              'bench_best', 'bench_second']
    names += [f'bench_slot{k}' for k in range(MAX_SWITCH)]
    names += ['my_item', 'foe_item', 'my_ability', 'foe_ability',
              'weather_rain', 'weather_sun', 'weather_sand', 'weather_hail',
              'foe_reflect', 'foe_lightscreen', 'foe_safeguard', 'my_spikes',
              'trapped']
    assert len(names) == NFEAT, f'{len(names)} != {NFEAT}'
    return names

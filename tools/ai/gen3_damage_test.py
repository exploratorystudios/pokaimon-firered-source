"""Differential test for the damage formula against hand-computed Gen 3 values.

Each case here was worked out from `CalculateBaseDamage` in `src/pokemon.c` and
`TypeCalc` in `src/battle_script_commands.c` by hand, in the game's order. The
order is the whole point: every step truncates to an integer, so folding the
multipliers together gives different answers - often by enough to flip a kill.

The sequence the game uses, and that these cases pin down:

    base = (((2*L/5 + 2) * Power * A) / D) / 50
    burn halves physical
    Reflect / Light Screen halve
    max(1)
    weather                <- inside CalculateBaseDamage
    Flash Fire
    +2                     <- CalculateBaseDamage returns here
    x2 for a critical hit  <- applied by the caller
    x1.5 STAB              <- inside TypeCalc
    x type effectiveness
    x (100 - rand%16)/100  <- applied later still

Getting `+2` on the wrong side of the crit doubling is a 2-damage error that
compounds through STAB and effectiveness into 6, which is exactly the size that
turns a guaranteed kill into a 15% survival.

    python gen3_damage_test.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen3_damage as G
import gen3_data as D
import gen3_stats as S

T = D.TYPE_IDS
E = D.EFFECT_IDS
A = D.ABILITY_IDS


def mon(**kw):
    m = dict(hp=200, maxhp=200, atk=200, spe=100, spa=100, spd=100, level=50,
             types=[T['TYPE_NORMAL']], status=None, stages={}, ability=0,
             item=0, species=1, friendship=70)
    m['def'] = 100
    m.update(kw)
    return m


def move(power=100, ty='TYPE_FIGHTING', eff='EFFECT_HIT', acc=100, prio=0,
         flags=0, sec=0):
    return dict(effect=E[eff], power=power, type=T[ty], accuracy=acc, pp=10,
                priority=prio, secondary_chance=sec, flags=flags, target=0,
                name='TEST')


CASES = []


def case(name, expected, fn):
    CASES.append((name, expected, fn))


# ---- the base formula
# (2*50/5 + 2) = 22; 22*100*200/100/50 = 88; +2 = 90; Fighting vs Normal is 2x
case('base, super effective', 180,
     lambda: G.base_damage(move(), mon(), mon()))
# crit doubles after the +2, then type effectiveness applies
case('critical hit', 360,
     lambda: G.base_damage(move(), mon(), mon(), crit=True))
# STAB is 15/10 and lands after the crit step
case('STAB, neutral', 135,
     lambda: G.base_damage(move(ty='TYPE_NORMAL'), mon(), mon()))
# Reflect halves before the +2: 88/2 = 44, +2 = 46, x2 type = 92
case('Reflect', 92,
     lambda: G.base_damage(move(), mon(), mon(), screens=(True, False)))
# burn halves the physical branch identically
case('burn', 92,
     lambda: G.base_damage(move(), mon(status='brn'), mon()))
# Guts does two things at once: it suppresses the burn halving *and* gives its
# own 1.5x to Attack, so this is higher than the unburned baseline, not equal to
# it. Attack 200 -> 300; 22*100*300/100/50 = 132; +2 = 134; x2 type = 268.
case('burn with Guts', 268,
     lambda: G.base_damage(move(), mon(status='brn',
                                       ability=A['ABILITY_GUTS']), mon()))
# Light Screen is the special-side mirror; Water is a special type in Gen 3
case('Light Screen', 24,
     lambda: G.base_damage(move(ty='TYPE_WATER'), mon(), mon(),
                           screens=(False, True)))

# ---- weather, applied before the +2
case('Water in rain', 68,
     lambda: G.base_damage(move(ty='TYPE_WATER'), mon(), mon(),
                           weather=G.WEATHER_RAIN))
case('Fire in rain', 24,
     lambda: G.base_damage(move(ty='TYPE_FIRE'), mon(), mon(),
                           weather=G.WEATHER_RAIN))
case('Fire in sun', 68,
     lambda: G.base_damage(move(ty='TYPE_FIRE'), mon(), mon(),
                           weather=G.WEATHER_SUN))

# ---- abilities
# Thick Fat halves Special Attack, not the damage, and Fire is special in Gen 3
case('Thick Fat vs Fire', 24,
     lambda: G.base_damage(move(ty='TYPE_FIRE'), mon(),
                           mon(ability=A['ABILITY_THICK_FAT'])))
case('Levitate vs Ground', 0,
     lambda: G.base_damage(move(ty='TYPE_GROUND'), mon(),
                           mon(ability=A['ABILITY_LEVITATE'])))
case('Volt Absorb vs Electric', 0,
     lambda: G.base_damage(move(ty='TYPE_ELECTRIC'), mon(),
                           mon(ability=A['ABILITY_VOLT_ABSORB'])))
# Wonder Guard blocks anything not super effective
case('Wonder Guard vs neutral', 0,
     lambda: G.base_damage(move(ty='TYPE_NORMAL'), mon(),
                           mon(ability=A['ABILITY_WONDER_GUARD'])))
case('Wonder Guard vs super effective', 180,
     lambda: G.base_damage(move(), mon(),
                           mon(ability=A['ABILITY_WONDER_GUARD'])))
# Huge Power doubles the physical attacking stat
case('Huge Power', 356,
     lambda: G.base_damage(move(), mon(ability=A['ABILITY_HUGE_POWER']), mon()))

# ---- held items
case('Choice Band', 268,
     lambda: G.base_damage(move(), mon(item=D.ITEM_IDS['ITEM_CHOICE_BAND']),
                           mon()))

# ---- stat stages
# +2 Attack doubles the stat: 200 -> 400, so the base doubles too
case('+2 attack', 356,
     lambda: G.base_damage(move(), mon(stages={S.ATK: 2}), mon()))
# a crit ignores the attacker's own drops
case('-2 attack, non-crit', 92,
     lambda: G.base_damage(move(), mon(stages={S.ATK: -2}), mon()))
case('-2 attack, crit ignores it', 360,
     lambda: G.base_damage(move(), mon(stages={S.ATK: -2}), mon(), crit=True))
# a crit ignores the defender's boosts
case('+2 defence, crit ignores it', 360,
     lambda: G.base_damage(move(), mon(), mon(stages={S.DEF: 2}), crit=True))

# ---- fixed-damage effects bypass the formula entirely
case('Seismic Toss', 50,
     lambda: G.base_damage(move(power=1, eff='EFFECT_LEVEL_DAMAGE'),
                           mon(), mon()))
case('Dragon Rage', 40,
     lambda: G.base_damage(move(power=1, eff='EFFECT_DRAGON_RAGE'),
                           mon(), mon()))
case('Sonic Boom', 20,
     lambda: G.base_damage(move(power=1, eff='EFFECT_SONICBOOM'),
                           mon(), mon()))
case('Super Fang', 100,
     lambda: G.base_damage(move(power=1, eff='EFFECT_SUPER_FANG'),
                           mon(), mon(hp=200)))

# ---- the type chart, read from the game's own table
def _chart(atk, defs):
    return D.type_multiplier(T[atk], [T[d] for d in defs])


case('Ice vs Dragon/Flying', 4.0,
     lambda: _chart('TYPE_ICE', ['TYPE_DRAGON', 'TYPE_FLYING']))
case('Electric vs Ground', 0.0,
     lambda: _chart('TYPE_ELECTRIC', ['TYPE_GROUND']))
case('Ghost vs Normal', 0.0, lambda: _chart('TYPE_GHOST', ['TYPE_NORMAL']))
case('Normal vs Steel', 0.5, lambda: _chart('TYPE_NORMAL', ['TYPE_STEEL']))
case('Dark vs Psychic', 2.0, lambda: _chart('TYPE_DARK', ['TYPE_PSYCHIC']))
case('Psychic vs Dark', 0.0, lambda: _chart('TYPE_PSYCHIC', ['TYPE_DARK']))
case('Fire vs Water/Flying', 0.5,
     lambda: _chart('TYPE_FIRE', ['TYPE_WATER', 'TYPE_FLYING']))

# ---- the Gen 3 stat formula
_BLAZ = D.SPECIES_IDS['SPECIES_BLAZIKEN']
_ADAMANT = D.NATURE_IDS['NATURE_ADAMANT']
# ((2*80 + 31) * 50)/100 + 50 + 10
case('Blaziken L50 HP (31 IV)', 155,
     lambda: S.compute_stat(_BLAZ, S.HP, 50, 31, 0))
# (((2*120 + 31) * 50)/100 + 5) * 1.1
case('Blaziken L50 Atk, Adamant', 154,
     lambda: S.compute_stat(_BLAZ, S.ATK, 50, 31, 0, _ADAMANT))
# (((2*110 + 31) * 50)/100 + 5) * 0.9
case('Blaziken L50 SpA, Adamant', 117,
     lambda: S.compute_stat(_BLAZ, S.SPA, 50, 31, 0, _ADAMANT))

# ---- stage multipliers
case('stage +2 doubles', 200, lambda: S.modify(100, 2))
case('stage -2 halves', 50, lambda: S.modify(100, -2))
case('stage +6 is x4', 400, lambda: S.modify(100, 6))
case('stage -6 is x1/4', 25, lambda: S.modify(100, -6))


def main():
    failures = []
    for name, expected, fn in CASES:
        try:
            got = fn()
        except Exception as exc:                        # noqa: BLE001
            failures.append((name, expected, f'{type(exc).__name__}: {exc}'))
            continue
        ok = abs(got - expected) < 1e-9 if isinstance(expected, float) \
            else got == expected
        if not ok:
            failures.append((name, expected, got))

    print(f'{len(CASES) - len(failures)}/{len(CASES)} damage cases pass')
    for name, expected, got in failures:
        print(f'  FAIL {name}: expected {expected}, got {got}')
    raise SystemExit(1 if failures else 0)


if __name__ == '__main__':
    main()

"""The Gen 3 damage calculation, including everything that modifies it.

Transcribed from `CalculateBaseDamage` and `TypeCalc` in
`src/battle_script_commands.c` / `src/battle_util.c`, in the same order the game
applies them. Order matters: each step truncates to an integer, so folding the
multipliers together gives different answers than the game does - often by
enough to flip a kill.

The sequence is:

    1. pick the attack/defence pair from the move's *type* (Gen 3 has no
       per-move physical/special split)
    2. ability and held-item modifiers on the raw stats
    3. base = (((2*L/5 + 2) * Power * A) / D) / 50
    4. burn halves physical damage
    5. Reflect / Light Screen
    6. +2
    7. weather
    8. STAB, then type effectiveness
    9. random 85-100%

Criticals in Gen 3 double the damage and ignore the defender's positive
defensive stages and the attacker's negative offensive ones, plus screens - so
a crit is computed by rerunning the whole thing with those suppressed rather
than by multiplying the result.
"""
import os
import sys
from functools import lru_cache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen3_data as D
import gen3_stats as S

A = D.ABILITY_IDS
H = D.HOLD_IDS
T = D.TYPE_IDS
E = D.EFFECT_IDS

WEATHER_NONE, WEATHER_RAIN, WEATHER_SUN, WEATHER_SANDSTORM, WEATHER_HAIL = range(5)

# Gen 3 crit stage -> probability. Stage rises with high-crit moves, Focus
# Energy (+2 here, unlike the Gen 1 bug that made crits rarer), Scope Lens and
# the species-specific crit items.
CRIT_CHANCE = [1 / 16, 1 / 8, 1 / 4, 1 / 3, 1 / 2]

# Moves that are physical or special by *type* in Gen 3.
def is_physical(move_type):
    return not D.is_special(move_type)


# ------------------------------------------------------------ raw stat hooks

def _pinch_ability(m, move_type):
    """Overgrow / Blaze / Torrent / Swarm: 1.5x on the matching type at <=1/3 HP."""
    pairs = {A.get('ABILITY_OVERGROW'): T['TYPE_GRASS'],
             A.get('ABILITY_BLAZE'): T['TYPE_FIRE'],
             A.get('ABILITY_TORRENT'): T['TYPE_WATER'],
             A.get('ABILITY_SWARM'): T['TYPE_BUG']}
    want = pairs.get(m.get('ability'))
    if want is not None and want == move_type and m['hp'] * 3 <= m['maxhp']:
        return 1.5
    return 1.0


def attack_stat(att, move_type, crit=False):
    """Attacking stat after stages, abilities and held items."""
    phys = is_physical(move_type)
    stat = S.ATK if phys else S.SPA
    raw = att['atk'] if phys else att['spa']
    stage = S.stage_of(att, stat)
    if crit and stage < 0:
        stage = 0                    # crits ignore the attacker's own drops
    val = S.modify(raw, stage)

    ab = att.get('ability')
    if phys and ab in (A.get('ABILITY_HUGE_POWER'), A.get('ABILITY_PURE_POWER')):
        val *= 2
    if phys and ab == A.get('ABILITY_HUSTLE'):
        val = val * 3 // 2
    if phys and ab == A.get('ABILITY_GUTS') and att.get('status'):
        val = val * 3 // 2

    he, _ = D.hold_effect(att.get('item', 0))
    species = att.get('species')
    if he == H.get('HOLD_EFFECT_CHOICE_BAND') and phys:
        val = val * 3 // 2
    if he == H.get('HOLD_EFFECT_THICK_CLUB') and phys and species in (
            D.SPECIES_IDS.get('SPECIES_CUBONE'), D.SPECIES_IDS.get('SPECIES_MAROWAK')):
        val *= 2
    if he == H.get('HOLD_EFFECT_LIGHT_BALL') and not phys and \
            species == D.SPECIES_IDS.get('SPECIES_PIKACHU'):
        val *= 2
    if he == H.get('HOLD_EFFECT_DEEP_SEA_TOOTH') and not phys and \
            species == D.SPECIES_IDS.get('SPECIES_CLAMPERL'):
        val *= 2
    if he == H.get('HOLD_EFFECT_SOUL_DEW') and not phys and species in (
            D.SPECIES_IDS.get('SPECIES_LATIOS'), D.SPECIES_IDS.get('SPECIES_LATIAS')):
        val = val * 3 // 2
    return max(1, int(val))


def defense_stat(dfd, move_type, crit=False):
    phys = is_physical(move_type)
    stat = S.DEF if phys else S.SPD
    raw = dfd['def'] if phys else dfd['spd']
    stage = S.stage_of(dfd, stat)
    if crit and stage > 0:
        stage = 0                    # crits ignore the defender's boosts
    val = S.modify(raw, stage)

    if not phys and dfd.get('ability') == A.get('ABILITY_MARVEL_SCALE'):
        pass                          # Marvel Scale is Defence only
    if phys and dfd.get('ability') == A.get('ABILITY_MARVEL_SCALE') and dfd.get('status'):
        val = val * 3 // 2

    he, _ = D.hold_effect(dfd.get('item', 0))
    species = dfd.get('species')
    if he == H.get('HOLD_EFFECT_METAL_POWDER') and phys and \
            species == D.SPECIES_IDS.get('SPECIES_DITTO'):
        val *= 2
    if he == H.get('HOLD_EFFECT_DEEP_SEA_SCALE') and not phys and \
            species == D.SPECIES_IDS.get('SPECIES_CLAMPERL'):
        val *= 2
    if he == H.get('HOLD_EFFECT_SOUL_DEW') and not phys and species in (
            D.SPECIES_IDS.get('SPECIES_LATIOS'), D.SPECIES_IDS.get('SPECIES_LATIAS')):
        val = val * 3 // 2
    # Sandstorm gives Rock types a 1.5x Special Defence boost in Gen 3.
    if not phys and dfd.get('_weather') == WEATHER_SANDSTORM and \
            T['TYPE_ROCK'] in dfd['types']:
        val = val * 3 // 2
    return max(1, int(val))


# --------------------------------------------------------------- move power

_TYPE_POWER_ITEM = {
    'BUG': 'HOLD_EFFECT_BUG_POWER', 'STEEL': 'HOLD_EFFECT_STEEL_POWER',
    'GROUND': 'HOLD_EFFECT_GROUND_POWER', 'ROCK': 'HOLD_EFFECT_ROCK_POWER',
    'GRASS': 'HOLD_EFFECT_GRASS_POWER', 'DARK': 'HOLD_EFFECT_DARK_POWER',
    'FIGHTING': 'HOLD_EFFECT_FIGHTING_POWER',
    'ELECTRIC': 'HOLD_EFFECT_ELECTRIC_POWER', 'WATER': 'HOLD_EFFECT_WATER_POWER',
    'FLYING': 'HOLD_EFFECT_FLYING_POWER', 'POISON': 'HOLD_EFFECT_POISON_POWER',
    'ICE': 'HOLD_EFFECT_ICE_POWER', 'GHOST': 'HOLD_EFFECT_GHOST_POWER',
    'PSYCHIC': 'HOLD_EFFECT_PSYCHIC_POWER', 'FIRE': 'HOLD_EFFECT_FIRE_POWER',
    'DRAGON': 'HOLD_EFFECT_DRAGON_POWER', 'NORMAL': 'HOLD_EFFECT_NORMAL_POWER',
}
_POWER_ITEM_FOR_TYPE = {T[f'TYPE_{k}']: H.get(v)
                        for k, v in _TYPE_POWER_ITEM.items() if f'TYPE_{k}' in T}


def move_power(rec, att, dfd, weather=WEATHER_NONE):
    """Base power after the variable-power effects and item boosts."""
    eff, power = rec['effect'], rec['power']
    mt = rec['type']

    if eff == E.get('EFFECT_FLAIL') or eff == E.get('EFFECT_ENDEAVOR'):
        if eff == E.get('EFFECT_FLAIL'):
            # Reversal / Flail: power from remaining HP, 48ths.
            r = att['hp'] * 48 // max(1, att['maxhp'])
            power = (200 if r < 2 else 150 if r < 5 else 100 if r < 10
                     else 80 if r < 17 else 40 if r < 33 else 20)
    elif eff == E.get('EFFECT_ERUPTION'):
        power = max(1, rec['power'] * att['hp'] // max(1, att['maxhp']))
    elif eff == E.get('EFFECT_LOW_KICK'):
        power = 60                    # weight-based; species weights are not in
                                      # the battle tables, so use the mean
    elif eff == E.get('EFFECT_RETURN'):
        power = max(1, att.get('friendship', 70) * 10 // 25)
    elif eff == E.get('EFFECT_FRUSTRATION'):
        power = max(1, (255 - att.get('friendship', 70)) * 10 // 25)
    elif eff == E.get('EFFECT_MAGNITUDE'):
        power = 71                    # expectation over the magnitude table
    elif eff == E.get('EFFECT_PRESENT'):
        power = 52                    # expectation, ignoring the heal branch
    elif eff == E.get('EFFECT_ROLLOUT'):
        power = rec['power'] * (1 << min(4, att.get('rollout', 0)))
        if att.get('defense_curl'):
            power *= 2
    elif eff == E.get('EFFECT_FURY_CUTTER'):
        power = rec['power'] * (1 << min(4, att.get('fury_cutter', 0)))
    elif eff == E.get('EFFECT_SPIT_UP'):
        power = 100 * att.get('stockpile', 0)
    elif eff == E.get('EFFECT_WEATHER_BALL'):
        power = rec['power'] * (2 if weather != WEATHER_NONE else 1)
    elif eff == E.get('EFFECT_HIDDEN_POWER'):
        power = 50                    # IV-derived; the sim uses the mean
    elif eff == E.get('EFFECT_REVENGE'):
        power = rec['power'] * (2 if att.get('was_hit_this_turn') else 1)
    elif eff == E.get('EFFECT_FACADE'):
        power = rec['power'] * (2 if att.get('status') else 1)
    elif eff == E.get('EFFECT_SMELLINGSALT'):
        power = rec['power'] * (2 if dfd.get('status') == 'par' else 1)

    he, param = D.hold_effect(att.get('item', 0))
    if he and he == _POWER_ITEM_FOR_TYPE.get(mt):
        power = power * (100 + param) // 100
    if att.get('ability') == A.get('ABILITY_THICK_FAT'):
        pass                          # Thick Fat is defensive; handled below
    return max(1, int(power))


# ------------------------------------------------------------- immunity/type

def type_effectiveness(rec, att, dfd):
    """Type multiplier including the ability-granted immunities.

    Returns 0.0 for an immunity; the caller must treat that as "the move does
    nothing" rather than as zero damage, because a 0x hit still consumes the
    turn but never triggers secondary effects.
    """
    mt = rec['type']
    ab = dfd.get('ability')
    if ab == A.get('ABILITY_LEVITATE') and mt == T['TYPE_GROUND']:
        return 0.0
    if ab == A.get('ABILITY_FLASH_FIRE') and mt == T['TYPE_FIRE']:
        return 0.0
    if ab == A.get('ABILITY_VOLT_ABSORB') and mt == T['TYPE_ELECTRIC']:
        return 0.0
    if ab == A.get('ABILITY_WATER_ABSORB') and mt == T['TYPE_WATER']:
        return 0.0
    if ab == A.get('ABILITY_SOUNDPROOF') and rec['effect'] in (
            E.get('EFFECT_UPROAR'), E.get('EFFECT_PERISH_SONG')):
        return 0.0

    mul = D.type_multiplier(mt, dfd['types'])
    # Foresight and Scrappy-style overrides: Normal/Fighting hit Ghost.
    if mul == 0.0 and dfd.get('foresight') and mt in (T['TYPE_NORMAL'],
                                                      T['TYPE_FIGHTING']):
        mul = D.type_multiplier(mt, [t for t in dfd['types']
                                     if t != T['TYPE_GHOST']]) or 1.0
    if ab == A.get('ABILITY_WONDER_GUARD') and mul <= 1.0 and rec['power'] > 0:
        return 0.0
    return mul


def _apply_weather(dmg, rec, weather, air_lock=False):
    """Weather, applied with the game's integer ops and in its position:
    inside CalculateBaseDamage, *before* the +2 and before the crit doubling."""
    if air_lock or weather == WEATHER_NONE:
        return dmg
    mt = rec['type']
    if weather == WEATHER_RAIN:
        if mt == T['TYPE_FIRE']:
            dmg //= 2
        elif mt == T['TYPE_WATER']:
            dmg = (15 * dmg) // 10
    elif weather == WEATHER_SUN:
        if mt == T['TYPE_FIRE']:
            dmg = (15 * dmg) // 10
        elif mt == T['TYPE_WATER']:
            dmg //= 2
    # Any weather but sun halves Solar Beam.
    if rec['effect'] == E.get('EFFECT_SOLAR_BEAM') and weather in (
            WEATHER_RAIN, WEATHER_SANDSTORM, WEATHER_HAIL):
        dmg //= 2
    return dmg


# ---------------------------------------------------------------- core calc

def base_damage(rec, att, dfd, weather=WEATHER_NONE, crit=False,
                screens=(False, False), air_lock=False):
    """Damage before the 85-100% roll. 0 means the move cannot damage."""
    power = move_power(rec, att, dfd, weather)
    mt = rec['type']
    eff = rec['effect']

    # Fixed-damage moves bypass the whole formula.
    if eff == E.get('EFFECT_LEVEL_DAMAGE'):
        return att['level']
    if eff == E.get('EFFECT_DRAGON_RAGE'):
        return 40
    if eff == E.get('EFFECT_SONICBOOM'):
        return 20
    if eff == E.get('EFFECT_PSYWAVE'):
        return max(1, att['level'] * 3 // 4)     # mean of the 0.5-1.5 spread
    if eff == E.get('EFFECT_SUPER_FANG'):
        return max(1, dfd['hp'] // 2)
    if eff == E.get('EFFECT_ENDEAVOR'):
        return max(0, dfd['hp'] - att['hp'])
    if eff == E.get('EFFECT_OHKO'):
        return dfd['hp']
    if rec['power'] == 0:
        return 0

    tmul = type_effectiveness(rec, att, dfd)
    if tmul == 0.0:
        return 0

    phys = is_physical(mt)
    a = attack_stat(att, mt, crit)
    dfd = dict(dfd, _weather=weather)
    d = defense_stat(dfd, mt, crit)
    # Thick Fat is a halving of the attacker's Special Attack, not of the
    # damage - and Fire and Ice are both special types in Gen 3, so it never
    # touches the physical branch.
    if not phys and dfd.get('ability') == A.get('ABILITY_THICK_FAT') and \
            mt in (T['TYPE_FIRE'], T['TYPE_ICE']):
        a //= 2
    if eff == E.get('EFFECT_EXPLOSION'):
        d = max(1, d // 2)

    dmg = (((2 * att['level'] // 5 + 2) * power * max(1, a)) // max(1, d)) // 50

    if phys and att.get('status') == 'brn' and \
            att.get('ability') != A.get('ABILITY_GUTS'):
        dmg //= 2

    reflect, light_screen = screens
    if not crit and ((phys and reflect) or (not phys and light_screen)):
        dmg //= 2

    if dmg == 0:
        dmg = 1
    if mt == T.get('TYPE_MYSTERY'):
        dmg = 0

    dmg = _apply_weather(dmg, rec, weather, air_lock)
    if att.get('flash_fire') and mt == T['TYPE_FIRE']:
        dmg = (15 * dmg) // 10

    dmg += 2                              # CalculateBaseDamage returns here
    if crit:
        dmg *= 2                          # gCritMultiplier, applied by the caller

    if mt in att['types']:                # STAB, inside TypeCalc
        dmg = dmg * 15 // 10

    dmg = int(dmg * tmul)
    return max(0, dmg)


def crit_stage(att, rec):
    """Gen 3 crit stage from the move, Focus Energy, ability and item."""
    if att.get('ability') in (A.get('ABILITY_BATTLE_ARMOR'),
                              A.get('ABILITY_SHELL_ARMOR')):
        return None                       # defender-side; handled by caller
    stage = 0
    if rec['effect'] in (E.get('EFFECT_HIGH_CRITICAL'),
                         E.get('EFFECT_SKY_ATTACK'),
                         E.get('EFFECT_BLAZE_KICK'),
                         E.get('EFFECT_POISON_TAIL')):
        stage += 1
    if att.get('focus_energy'):
        stage += 2
    he, _ = D.hold_effect(att.get('item', 0))
    if he == H.get('HOLD_EFFECT_SCOPE_LENS'):
        stage += 1
    if he == H.get('HOLD_EFFECT_LUCKY_PUNCH') and \
            att.get('species') == D.SPECIES_IDS.get('SPECIES_CHANSEY'):
        stage += 2
    if he == H.get('HOLD_EFFECT_STICK') and \
            att.get('species') == D.SPECIES_IDS.get('SPECIES_FARFETCHD'):
        stage += 2
    return min(4, stage)


def crit_probability(att, dfd, rec):
    if dfd.get('ability') in (A.get('ABILITY_BATTLE_ARMOR'),
                              A.get('ABILITY_SHELL_ARMOR')):
        return 0.0
    st = crit_stage(att, rec)
    return CRIT_CHANCE[min(4, st or 0)]


def accuracy(rec, att, dfd, weather=WEATHER_NONE):
    """Probability the move connects, 0..1."""
    eff = rec['effect']
    if eff in (E.get('EFFECT_ALWAYS_HIT'), E.get('EFFECT_FAKE_OUT'),
               E.get('EFFECT_HELPING_HAND')) or rec['accuracy'] == 0:
        return 1.0
    if dfd.get('locked_on'):
        return 1.0
    if eff == E.get('EFFECT_OHKO'):
        if att['level'] < dfd['level']:
            return 0.0
        return min(1.0, (rec['accuracy'] + att['level'] - dfd['level']) / 100.0)

    acc = rec['accuracy'] / 100.0
    if eff == E.get('EFFECT_THUNDER'):
        if weather == WEATHER_RAIN:
            return 1.0
        if weather == WEATHER_SUN:
            acc = 0.5

    ab_a, ab_d = att.get('ability'), dfd.get('ability')
    if ab_a == A.get('ABILITY_COMPOUND_EYES'):
        acc *= 1.3
    if ab_a == A.get('ABILITY_HUSTLE') and is_physical(rec['type']):
        acc *= 0.8
    if ab_d == A.get('ABILITY_SAND_VEIL') and weather == WEATHER_SANDSTORM:
        acc *= 0.8

    ignore_eva = ab_a in (A.get('ABILITY_KEEN_EYE'),) or \
        rec['effect'] == E.get('EFFECT_FORESIGHT')
    acc *= S.accuracy_multiplier(att, dfd, ignore_evasion=ignore_eva)

    he, param = D.hold_effect(dfd.get('item', 0))
    if he == H.get('HOLD_EFFECT_EVASION_UP'):
        acc = acc * (100 - param) // 100 if isinstance(acc, int) else \
            acc * (100 - param) / 100
    return max(0.0, min(1.0, acc))


# ------------------------------------------------------- damage distribution

@lru_cache(maxsize=400_000)
def _roll_buckets(base, buckets):
    """The 85-100% roll, collapsed to `buckets` equally likely outcomes.

    The game rolls one of 16 values. MCTS does not need all 16 - three buckets
    (low, mid, high) preserve the decision-relevant spread at a fifth of the
    branching - but the exact 16 are available for difference-testing against
    the ROM.
    """
    if base <= 0:
        return ((1.0, 0),)
    vals = [max(1, base * (100 - r) // 100) for r in range(16)]
    if buckets >= 16:
        return tuple((1 / 16, v) for v in vals)
    out, per = [], 16 // buckets
    for i in range(buckets):
        chunk = vals[i * per:(i + 1) * per] or [vals[-1]]
        out.append((len(chunk) / 16.0, sum(chunk) // len(chunk)))
    return tuple(out)


def damage_distribution(rec, att, dfd, weather=WEATHER_NONE, screens=(False, False),
                        buckets=3, air_lock=False, model_accuracy=True):
    """[(probability, damage), ...] covering crit, roll and (optionally) miss."""
    if rec['power'] == 0 and rec['effect'] not in _FIXED_DAMAGE_EFFECTS:
        return ((1.0, 0),)
    pc = crit_probability(att, dfd, rec)
    acc = accuracy(rec, att, dfd, weather) if model_accuracy else 1.0

    out = []
    if acc < 1.0:
        out.append((1.0 - acc, 0))
    for is_crit, weight in ((False, 1.0 - pc), (True, pc)):
        if weight <= 0:
            continue
        base = base_damage(rec, att, dfd, weather, is_crit, screens, air_lock)
        for p, dmg in _roll_buckets(int(base), buckets):
            out.append((acc * weight * p, dmg))
    return tuple(out)


_FIXED_DAMAGE_EFFECTS = frozenset(x for x in (
    E.get('EFFECT_LEVEL_DAMAGE'), E.get('EFFECT_DRAGON_RAGE'),
    E.get('EFFECT_SONICBOOM'), E.get('EFFECT_PSYWAVE'),
    E.get('EFFECT_SUPER_FANG'), E.get('EFFECT_ENDEAVOR'),
    E.get('EFFECT_OHKO')) if x is not None)


def expected_damage(rec, att, dfd, weather=WEATHER_NONE, screens=(False, False),
                    air_lock=False):
    dist = damage_distribution(rec, att, dfd, weather, screens,
                               buckets=3, air_lock=air_lock)
    hits = _hit_multiplier(rec)
    return sum(p * d for p, d in dist) * hits


def _hit_multiplier(rec):
    """Expected number of hits for the multi-hit families."""
    eff = rec['effect']
    if eff == E.get('EFFECT_MULTI_HIT'):
        return 3.0                    # 2,3 at 3/8 each; 4,5 at 1/8 each
    if eff in (E.get('EFFECT_DOUBLE_HIT'), E.get('EFFECT_TWINEEDLE')):
        return 2.0
    if eff == E.get('EFFECT_TRIPLE_KICK'):
        return 2.0                    # rising power, but ~2 connect on average
    if eff == E.get('EFFECT_BEAT_UP'):
        return 2.0
    return 1.0

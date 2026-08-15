"""Stat calculation and stat stages, Gen 3 rules.

Gen 3 is where individual values, effort values and natures all became real, so
a Pokemon is no longer determined by its species and level. The sim carries all
three because trainer parties in `trainer_parties.h` specify an `iv` byte and
the game derives nature from personality - a Pokemon built without them is off
by enough to change which moves kill.

Stage tables are the Gen 3 ones and differ from Gen 1: accuracy and evasion use
thirds (3/9 .. 9/3), not the Gen 1 percentages.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen3_data as D

HP, ATK, DEF, SPE, SPA, SPD, ACC, EVA = 0, 1, 2, 3, 4, 5, 6, 7
STAT_NAMES = {HP: 'hp', ATK: 'atk', DEF: 'def', SPE: 'spe',
              SPA: 'spa', SPD: 'spd', ACC: 'acc', EVA: 'eva'}
BATTLE_STATS = (ATK, DEF, SPE, SPA, SPD, ACC, EVA)

# gNatureStatTable indexes stats 1..5 in the STAT_* order, which is
# ATK, DEF, SPEED, SPATK, SPDEF - note Speed sits third, before the special
# stats. The sim uses the same numbering so nature lookups need no remapping.
assert D.STAT_IDS['STAT_ATK'] == ATK and D.STAT_IDS['STAT_SPEED'] == SPE
assert D.STAT_IDS['STAT_SPATK'] == SPA and D.STAT_IDS['STAT_SPDEF'] == SPD

# stage -6..+6 -> (numerator, denominator)
MAIN_RATIOS = [(2, 8), (2, 7), (2, 6), (2, 5), (2, 4), (2, 3), (2, 2),
               (3, 2), (4, 2), (5, 2), (6, 2), (7, 2), (8, 2)]
ACC_RATIOS = [(3, 9), (3, 8), (3, 7), (3, 6), (3, 5), (3, 4), (3, 3),
              (4, 3), (5, 3), (6, 3), (7, 3), (8, 3), (9, 3)]

MAX_STAGE = 6


def base_of(species, stat):
    s = D.SPECIES[species]
    return {HP: s['hp'], ATK: s['atk'], DEF: s['de'], SPE: s['spe'],
            SPA: s['spa'], SPD: s['spd']}[stat]


def nature_multiplier(nature, stat):
    """1.1 / 0.9 / 1.0. HP is never affected."""
    rec = D.NATURES.get(nature)
    if rec is None or stat == HP:
        return 1.0
    if rec['up'] == stat and rec['down'] != stat:
        return 1.1
    if rec['down'] == stat and rec['up'] != stat:
        return 0.9
    return 1.0


def compute_stat(species, stat, level, iv=0, ev=0, nature=None):
    """The Gen 3 stat formula, integer-truncated exactly as the game does."""
    base = base_of(species, stat)
    if stat == HP:
        if base == 1:                     # Shedinja
            return 1
        return ((2 * base + iv + ev // 4) * level) // 100 + level + 10
    val = ((2 * base + iv + ev // 4) * level) // 100 + 5
    if nature is not None:
        val = int(val * nature_multiplier(nature, stat))
    return max(1, val)


def modify(value, stage):
    n, d = MAIN_RATIOS[max(-MAX_STAGE, min(MAX_STAGE, stage)) + MAX_STAGE]
    return max(1, value * n // d)


def stage_of(m, stat):
    return m.get('stages', {}).get(stat, 0)


def effective(m, stat, override=None):
    """A battle stat with its stage applied."""
    raw = m[STAT_NAMES[stat]] if override is None else override
    return modify(raw, stage_of(m, stat))


def accuracy_multiplier(attacker, defender, ignore_evasion=False):
    """Accuracy and evasion stages combine into one multiplier.

    Gen 3 clamps the *net* stage rather than each side separately, which is why
    this takes both mons instead of being two independent lookups.
    """
    net = stage_of(attacker, ACC) - (0 if ignore_evasion else stage_of(defender, EVA))
    n, d = ACC_RATIOS[max(-MAX_STAGE, min(MAX_STAGE, net)) + MAX_STAGE]
    return n / d


def apply_stage(m, stat, delta):
    """Clamped stage change. Returns the change that actually happened."""
    st = m.setdefault('stages', {})
    before = st.get(stat, 0)
    after = max(-MAX_STAGE, min(MAX_STAGE, before + delta))
    st[stat] = after
    return after - before


def clear_stages(m):
    m['stages'] = {}


# --------------------------------------------------------------- stat moves

_STAT_WORDS = [
    ('SPECIAL_ATTACK', SPA), ('SPECIAL_DEFENSE', SPD),
    ('ATTACK', ATK), ('DEFENSE', DEF), ('SPEED', SPE),
    ('ACCURACY', ACC), ('EVASION', EVA),
]


def _parse_effect_name(name):
    """Decode the `EFFECT_<STAT>_<UP|DOWN>[_2][_HIT]` family from its name.

    198 distinct effects appear on real moves and roughly a third of them are
    this one pattern. Deriving them from the constant name rather than listing
    them keeps the table honest: a new effect added to the header is picked up
    with no edit here, and a typo cannot silently create a move that does
    nothing.

    Returns (stat, delta, on_self, secondary) or None.
    """
    if not name.startswith('EFFECT_'):
        return None
    body = name[len('EFFECT_'):]
    secondary = body.endswith('_HIT')
    if secondary:
        body = body[:-len('_HIT')]
    mag = 1
    if body.endswith('_2'):
        mag, body = 2, body[:-2]
    for word, stat in _STAT_WORDS:
        if body == word + '_UP':
            return (stat, mag, True, secondary)
        if body == word + '_DOWN':
            return (stat, -mag, False, secondary)
    return None


# Effects whose stat changes are not expressible as the naming pattern, plus
# the multi-stat setup moves that define competitive Gen 3.
_EXPLICIT = {
    'EFFECT_DRAGON_DANCE': [(ATK, 1, True), (SPE, 1, True)],
    'EFFECT_BULK_UP': [(ATK, 1, True), (DEF, 1, True)],
    'EFFECT_CALM_MIND': [(SPA, 1, True), (SPD, 1, True)],
    'EFFECT_COSMIC_POWER': [(DEF, 1, True), (SPD, 1, True)],
    'EFFECT_DEFENSE_CURL': [(DEF, 1, True)],
    'EFFECT_MINIMIZE': [(EVA, 2, True)],
    'EFFECT_TICKLE': [(ATK, -1, False), (DEF, -1, False)],
    'EFFECT_SUPERPOWER': [(ATK, -1, True), (DEF, -1, True)],
    'EFFECT_OVERHEAT': [(SPA, -2, True)],
    'EFFECT_BELLY_DRUM': [(ATK, 12, True)],       # to +6 from anywhere
    'EFFECT_MEMENTO': [(ATK, -2, False), (SPA, -2, False)],
    'EFFECT_CHARGE': [(SPD, 1, True)],
    'EFFECT_FOCUS_ENERGY': [],                    # crit rate, not a stage
    'EFFECT_SWAGGER': [(ATK, 2, False)],          # plus confusion
    'EFFECT_FLATTER': [(SPA, 1, False)],          # plus confusion
}

# EFFECT_ALL_STATS_UP_HIT (Ancient Power / Silver Wind) raises all five.
_ALL_UP = [(ATK, 1, True), (DEF, 1, True), (SPE, 1, True),
           (SPA, 1, True), (SPD, 1, True)]


def stat_changes(effect_id):
    """[(stat, delta, on_self), ...] a move's *primary* effect applies."""
    name = D.EFFECT_NAMES.get(effect_id, '')
    if name in _EXPLICIT:
        return list(_EXPLICIT[name])
    if name == 'EFFECT_ALL_STATS_UP_HIT':
        return list(_ALL_UP)
    parsed = _parse_effect_name(name)
    if parsed is None:
        return []
    stat, delta, on_self, _ = parsed
    return [(stat, delta, on_self)]


def is_secondary_stat_effect(effect_id):
    """True when the stat change rides on damage rather than being the move."""
    name = D.EFFECT_NAMES.get(effect_id, '')
    if name == 'EFFECT_ALL_STATS_UP_HIT':
        return True
    parsed = _parse_effect_name(name)
    return bool(parsed and parsed[3])


def primary_stat_effect(effect_id):
    """Compact summary used by the feature extractor: (stat, delta, on_self,
    is_secondary), or None. Multi-stat moves report their largest component."""
    changes = stat_changes(effect_id)
    if not changes:
        return None
    stat, delta, on_self = max(changes, key=lambda c: abs(c[1]))
    return stat, delta, on_self, is_secondary_stat_effect(effect_id)

"""Non-volatile status in Gen 3: what lands, what blocks it, what it costs.

Gen 3 moved a lot of status handling into abilities, which is the main reason a
Gen 1 status heuristic does not transfer. Thunder Wave on a Ground type was the
Gen 1 trap; here the equivalents are Limber, Insomnia, Water Veil, Immunity,
Magma Armor, Synchronize and Safeguard, plus the type immunities that Gen 1
did not have (Steel to poison, Fire to burn).

Status is stored as a short string on the mon (`None`, 'slp', 'psn', 'tox',
'par', 'brn', 'frz') so that logs and feature names stay readable; the counters
live alongside it.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen3_data as D
import gen3_stats as S

A = D.ABILITY_IDS
T = D.TYPE_IDS
E = D.EFFECT_IDS
H = D.HOLD_IDS

NONE, SLEEP, POISON, TOXIC, PARALYSIS, BURN, FREEZE = \
    None, 'slp', 'psn', 'tox', 'par', 'brn', 'frz'

ALL = (SLEEP, POISON, TOXIC, PARALYSIS, BURN, FREEZE)

# Which status each move effect inflicts, and whether it is the point of the
# move (primary) or rides on damage (secondary). Derived from the effect name
# where the naming is regular, listed where it is not.
_PRIMARY = {
    'EFFECT_SLEEP': SLEEP, 'EFFECT_POISON': POISON, 'EFFECT_TOXIC': TOXIC,
    'EFFECT_PARALYZE': PARALYSIS, 'EFFECT_WILL_O_WISP': BURN,
    'EFFECT_YAWN': SLEEP,
}
_SECONDARY = {
    'EFFECT_SLEEP_HIT': SLEEP, 'EFFECT_POISON_HIT': POISON,
    'EFFECT_PARALYZE_HIT': PARALYSIS, 'EFFECT_BURN_HIT': BURN,
    'EFFECT_FREEZE_HIT': FREEZE, 'EFFECT_THAW_HIT': BURN,
    'EFFECT_POISON_FANG': TOXIC, 'EFFECT_TRI_ATTACK': None,   # 1/3 each, below
    'EFFECT_SECRET_POWER': PARALYSIS,
    'EFFECT_BLAZE_KICK': BURN, 'EFFECT_POISON_TAIL': POISON,
}

# Type immunities that exist in Gen 3 and not in Gen 1.
_TYPE_IMMUNE = {
    POISON: ('TYPE_POISON', 'TYPE_STEEL'),
    TOXIC: ('TYPE_POISON', 'TYPE_STEEL'),
    BURN: ('TYPE_FIRE',),
    FREEZE: ('TYPE_ICE',),
}

_ABILITY_IMMUNE = {
    SLEEP: ('ABILITY_INSOMNIA', 'ABILITY_VITAL_SPIRIT'),
    POISON: ('ABILITY_IMMUNITY',),
    TOXIC: ('ABILITY_IMMUNITY',),
    PARALYSIS: ('ABILITY_LIMBER',),
    BURN: ('ABILITY_WATER_VEIL',),
    FREEZE: ('ABILITY_MAGMA_ARMOR',),
}


def move_status(effect_id):
    """(status, is_secondary) a move can inflict, or (None, False)."""
    name = D.EFFECT_NAMES.get(effect_id, '')
    if name in _PRIMARY:
        return _PRIMARY[name], False
    if name in _SECONDARY:
        return _SECONDARY[name], True
    return None, False


def immune(target, status, weather=0, safeguard=False):
    """Why the status cannot land, or None if it can."""
    if status is None:
        return 'no-status-move'
    if target.get('status'):
        return 'already-statused'
    if target.get('substitute'):
        return 'substitute'
    if safeguard:
        return 'safeguard'
    for tname in _TYPE_IMMUNE.get(status, ()):
        if T.get(tname) in target['types']:
            return f'type-immune:{tname}'
    ab = target.get('ability')
    for aname in _ABILITY_IMMUNE.get(status, ()):
        if ab == A.get(aname):
            return f'ability:{aname}'
    # Sun prevents freezing outright.
    if status == FREEZE and weather == 2:
        return 'sun'
    if status == SLEEP and target.get('uproar'):
        return 'uproar'
    return None


def landing_chance(rec, target, weather=0, safeguard=False):
    """(probability, status). Accuracy is *not* folded in - the caller applies
    it, because for a secondary effect the accuracy roll already happened."""
    status, secondary = move_status(rec['effect'])
    if status is None and D.EFFECT_NAMES.get(rec['effect']) != 'EFFECT_TRI_ATTACK':
        return 0.0, None
    if D.EFFECT_NAMES.get(rec['effect']) == 'EFFECT_TRI_ATTACK':
        # 20% to inflict one of burn/freeze/paralysis, chosen uniformly. Report
        # the aggregate chance of *something* landing that is not blocked.
        live = [s for s in (BURN, FREEZE, PARALYSIS)
                if immune(target, s, weather, safeguard) is None]
        return (rec['secondary_chance'] / 100.0) * len(live) / 3.0, \
            (live[0] if live else None)
    if immune(target, status, weather, safeguard) is not None:
        return 0.0, status
    if secondary:
        chance = rec['secondary_chance'] / 100.0
        if rec.get('_serene_grace'):
            chance = min(1.0, chance * 2)
        return chance, status
    return 1.0, status


def apply_status(target, status, rng, source=None):
    """Set status and its counter. Returns True when it took."""
    if status is None or target.get('status'):
        return False
    target['status'] = status
    if status == SLEEP:
        turns = rng.randrange(2, 6)
        if target.get('ability') == A.get('ABILITY_EARLY_BIRD'):
            turns = max(1, turns // 2)
        target['sleep_turns'] = turns
    elif status == TOXIC:
        target['toxic_counter'] = 1
    # Synchronize passes poison, burn and paralysis back to the source.
    if source is not None and target.get('ability') == A.get('ABILITY_SYNCHRONIZE') \
            and status in (POISON, BURN, PARALYSIS) \
            and immune(source, status) is None:
        source['status'] = status
    return True


def cure(m):
    m['status'] = NONE
    m['sleep_turns'] = 0
    m['toxic_counter'] = 0


def effective_speed(m, weather=0, air_lock=False):
    """Speed after paralysis, abilities and items."""
    spe = S.effective(m, S.SPE)
    if m.get('status') == PARALYSIS and m.get('ability') != A.get('ABILITY_QUICK_FEET'):
        spe //= 4
    ab = m.get('ability')
    if not air_lock:
        if ab == A.get('ABILITY_CHLOROPHYLL') and weather == 2:
            spe *= 2
        elif ab == A.get('ABILITY_SWIFT_SWIM') and weather == 1:
            spe *= 2
    he, param = D.hold_effect(m.get('item', 0))
    if he == H.get('HOLD_EFFECT_MACHO_BRACE'):
        spe //= 2
    return max(1, spe)


def can_act(m, rng):
    """Resolve sleep, freeze and paralysis. Returns (can_act, reason)."""
    st = m.get('status')
    if st == SLEEP:
        m['sleep_turns'] = m.get('sleep_turns', 0) - 1
        if m['sleep_turns'] <= 0:
            cure(m)
            return True, 'woke'
        return False, 'asleep'
    if st == FREEZE:
        if rng.random() < 0.2:            # 20% thaw per turn in Gen 3
            cure(m)
            return True, 'thawed'
        return False, 'frozen'
    if st == PARALYSIS and rng.random() < 0.25:
        return False, 'paralysed'
    return True, None


def residual_damage(m):
    """End-of-turn chip from burn, poison and toxic."""
    st = m.get('status')
    if st == BURN:
        return max(1, m['maxhp'] // 8)
    if st == POISON:
        if m.get('ability') == A.get('ABILITY_POISON_HEAL'):
            return 0
        return max(1, m['maxhp'] // 8)
    if st == TOXIC:
        n = m.get('toxic_counter', 1)
        m['toxic_counter'] = min(15, n + 1)
        return max(1, m['maxhp'] * n // 16)
    return 0


def guts_active(m):
    return m.get('ability') == A.get('ABILITY_GUTS') and bool(m.get('status'))

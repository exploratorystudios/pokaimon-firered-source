"""Held-item hooks.

Damage-side items (Choice Band, the type-power items, Thick Club, Light Ball,
Soul Dew, Scope Lens, Metal Powder, Deep Sea *) are applied inside
`gen3_damage.py`. What is here is the timing-based half: Leftovers and Shell
Bell healing, the pinch berries that fire at low HP, the status-curing berries,
Focus Band, Quick Claw, King's Rock and the two herbs.

Emerald trainers hold items far more often than Gen 1 trainers did, and a Sitrus
Berry is worth roughly a turn of chip - enough that a policy blind to items
misjudges kills.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen3_data as D
import gen3_stats as S
import gen3_status as ST

H = D.HOLD_IDS

_CURE_MAP = {
    'HOLD_EFFECT_CURE_PAR': (ST.PARALYSIS,),
    'HOLD_EFFECT_CURE_SLP': (ST.SLEEP,),
    'HOLD_EFFECT_CURE_PSN': (ST.POISON, ST.TOXIC),
    'HOLD_EFFECT_CURE_BRN': (ST.BURN,),
    'HOLD_EFFECT_CURE_FRZ': (ST.FREEZE,),
    'HOLD_EFFECT_CURE_STATUS': ST.ALL,
}
_CURE = {H[k]: v for k, v in _CURE_MAP.items() if k in H}

_STAT_UP = {
    H.get('HOLD_EFFECT_ATTACK_UP'): S.ATK,
    H.get('HOLD_EFFECT_DEFENSE_UP'): S.DEF,
    H.get('HOLD_EFFECT_SPEED_UP'): S.SPE,
    H.get('HOLD_EFFECT_SP_ATTACK_UP'): S.SPA,
    H.get('HOLD_EFFECT_SP_DEFENSE_UP'): S.SPD,
}
_STAT_UP.pop(None, None)


def _consume(m):
    m['item'] = 0


def on_end_of_turn(m):
    """Leftovers. Runs after residual damage, as the game does."""
    he, param = D.hold_effect(m.get('item', 0))
    if he == H.get('HOLD_EFFECT_LEFTOVERS') and 0 < m['hp'] < m['maxhp']:
        m['hp'] = min(m['maxhp'], m['hp'] + max(1, m['maxhp'] * param // 100))
        return 'leftovers'
    return None


def after_damage_dealt(attacker, dealt):
    """Shell Bell drains an eighth of the damage the holder just dealt."""
    he, _ = D.hold_effect(attacker.get('item', 0))
    if he == H.get('HOLD_EFFECT_SHELL_BELL') and dealt > 0:
        attacker['hp'] = min(attacker['maxhp'], attacker['hp'] + max(1, dealt // 8))
        return 'shell-bell'
    return None


def check_pinch(m, rng):
    """Berries that fire once the holder drops below the item's HP threshold.

    Returns a tag, or None. Consumes the item when it fires - a pinch berry is
    a one-shot resource and a policy that treats it as permanent overvalues the
    holder for the rest of the battle.
    """
    if m['hp'] <= 0:
        return None
    he, param = D.hold_effect(m.get('item', 0))
    if not he:
        return None

    if he == H.get('HOLD_EFFECT_RESTORE_HP'):
        # Oran/Sitrus restore a flat amount once HP is at or below half.
        if m['hp'] * 2 <= m['maxhp']:
            m['hp'] = min(m['maxhp'], m['hp'] + param)
            _consume(m)
            return 'berry-heal'
        return None

    if he in _STAT_UP and m['hp'] * 4 <= m['maxhp']:
        S.apply_stage(m, _STAT_UP[he], 1)
        _consume(m)
        return 'berry-stat'

    if he == H.get('HOLD_EFFECT_CRITICAL_UP') and m['hp'] * 4 <= m['maxhp']:
        m['focus_energy'] = True
        _consume(m)
        return 'berry-crit'

    if he == H.get('HOLD_EFFECT_RANDOM_STAT_UP') and m['hp'] * 4 <= m['maxhp']:
        S.apply_stage(m, (S.ATK, S.DEF, S.SPE, S.SPA, S.SPD)[rng.randrange(5)], 2)
        _consume(m)
        return 'berry-random'

    if he in _CURE and m.get('status') in _CURE[he]:
        ST.cure(m)
        _consume(m)
        return 'berry-cure'

    if he == H.get('HOLD_EFFECT_CURE_CONFUSION') and m.get('confusion', 0) > 0:
        m['confusion'] = 0
        _consume(m)
        return 'berry-confusion'

    if he == H.get('HOLD_EFFECT_CURE_ATTRACT') and m.get('attracted'):
        m['attracted'] = False
        _consume(m)
        return 'berry-attract'

    if he == H.get('HOLD_EFFECT_RESTORE_STATS'):
        drops = [k for k, v in m.get('stages', {}).items() if v < 0]
        if drops:
            for k in drops:
                m['stages'][k] = 0
            _consume(m)
            return 'white-herb'
    return None


def survives_ko(m, rng):
    """Focus Band: 1-in-10 to hang on at 1 HP."""
    he, _ = D.hold_effect(m.get('item', 0))
    if he == H.get('HOLD_EFFECT_FOCUS_BAND') and rng.random() < 0.1:
        m['hp'] = 1
        return True
    return False


def quick_claw(m, rng):
    """A 20% chance to move first regardless of speed."""
    he, _ = D.hold_effect(m.get('item', 0))
    return he == H.get('HOLD_EFFECT_QUICK_CLAW') and rng.random() < 0.2


def flinch_chance(m):
    """King's Rock / Razor Fang add a 10% flinch to any damaging move."""
    he, _ = D.hold_effect(m.get('item', 0))
    return 0.1 if he == H.get('HOLD_EFFECT_FLINCH') else 0.0


def evasion_boost(m):
    """Bright Powder reduces the attacker's accuracy by its parameter."""
    he, param = D.hold_effect(m.get('item', 0))
    return param if he == H.get('HOLD_EFFECT_EVASION_UP') else 0

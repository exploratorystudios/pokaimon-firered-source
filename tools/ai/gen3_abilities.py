"""Ability hooks that fire outside the damage formula.

The stat- and type-level abilities (Huge Power, Thick Fat, Levitate, Guts,
Marvel Scale, the pinch boosters) live in `gen3_damage.py` because they are part
of the calculation. What is left is everything that happens *at a moment*: on
switch-in, on contact, on taking a hit, at end of turn.

Abilities are the single largest behavioural difference between Gen 1 and Gen 3
and the reason a Gen 1 policy cannot be transferred. Intimidate alone changes
the value of every switch.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen3_data as D
import gen3_stats as S
import gen3_status as ST

A = D.ABILITY_IDS
T = D.TYPE_IDS
E = D.EFFECT_IDS

WEATHER_NONE, WEATHER_RAIN, WEATHER_SUN, WEATHER_SANDSTORM, WEATHER_HAIL = range(5)

# Abilities that suppress weather entirely.
AIR_LOCK = {A.get('ABILITY_AIR_LOCK'), A.get('ABILITY_CLOUD_NINE')} - {None}

CONTACT_FLAG = D.MOVE_FLAGS.get('FLAG_MAKES_CONTACT', 1)


def _contact(rec):
    """Whether a move makes contact, read from the move's own flag bits."""
    return bool(rec['flags'] & CONTACT_FLAG)


def on_switch_in(m, foe, field):
    """Entry abilities. Returns a list of short tags for the log.

    `field` is the shared battle field dict; weather setters write to it.
    """
    tags = []
    ab = m.get('ability')
    if ab == A.get('ABILITY_INTIMIDATE') and foe is not None and foe['hp'] > 0:
        if foe.get('ability') not in (A.get('ABILITY_CLEAR_BODY'),
                                      A.get('ABILITY_WHITE_SMOKE'),
                                      A.get('ABILITY_HYPER_CUTTER')):
            if S.apply_stage(foe, S.ATK, -1):
                tags.append('intimidate')
    elif ab == A.get('ABILITY_DRIZZLE'):
        field['weather'], field['weather_turns'] = WEATHER_RAIN, 9999
        tags.append('drizzle')
    elif ab == A.get('ABILITY_DROUGHT'):
        field['weather'], field['weather_turns'] = WEATHER_SUN, 9999
        tags.append('drought')
    elif ab == A.get('ABILITY_SAND_STREAM'):
        field['weather'], field['weather_turns'] = WEATHER_SANDSTORM, 9999
        tags.append('sandstream')
    elif ab == A.get('ABILITY_TRACE') and foe is not None:
        traced = foe.get('ability')
        if traced and traced not in (A.get('ABILITY_TRACE'),):
            m['ability'] = traced
            tags.append('trace')
    elif ab == A.get('ABILITY_FORECAST'):
        tags.append('forecast')
    if ab == A.get('ABILITY_TRUANT'):
        m['truant_ready'] = True
    return tags


def on_contact(attacker, defender, rec, rng):
    """Defender's contact abilities fire after a contact move connects."""
    if not _contact(rec):
        return None
    ab = defender.get('ability')
    if ab == A.get('ABILITY_ROUGH_SKIN'):
        attacker['hp'] = max(0, attacker['hp'] - max(1, attacker['maxhp'] // 16))
        return 'rough-skin'
    roll = rng.random()
    if ab == A.get('ABILITY_STATIC') and roll < 0.3:
        if ST.immune(attacker, ST.PARALYSIS) is None:
            ST.apply_status(attacker, ST.PARALYSIS, rng)
            return 'static'
    elif ab == A.get('ABILITY_FLAME_BODY') and roll < 0.3:
        if ST.immune(attacker, ST.BURN) is None:
            ST.apply_status(attacker, ST.BURN, rng)
            return 'flame-body'
    elif ab == A.get('ABILITY_POISON_POINT') and roll < 0.3:
        if ST.immune(attacker, ST.POISON) is None:
            ST.apply_status(attacker, ST.POISON, rng)
            return 'poison-point'
    elif ab == A.get('ABILITY_EFFECT_SPORE') and roll < 0.3:
        pick = [ST.SLEEP, ST.POISON, ST.PARALYSIS][rng.randrange(3)]
        if ST.immune(attacker, pick) is None:
            ST.apply_status(attacker, pick, rng)
            return 'effect-spore'
    elif ab == A.get('ABILITY_CUTE_CHARM') and roll < 0.3:
        attacker['attracted'] = True
        return 'cute-charm'
    return None


def absorbs(defender, rec):
    """Volt Absorb / Water Absorb / Flash Fire turn a hit into a benefit."""
    ab, mt = defender.get('ability'), rec['type']
    if ab == A.get('ABILITY_VOLT_ABSORB') and mt == T['TYPE_ELECTRIC']:
        return 'heal'
    if ab == A.get('ABILITY_WATER_ABSORB') and mt == T['TYPE_WATER']:
        return 'heal'
    if ab == A.get('ABILITY_FLASH_FIRE') and mt == T['TYPE_FIRE']:
        return 'flash-fire'
    return None


def apply_absorption(defender, kind):
    if kind == 'heal':
        defender['hp'] = min(defender['maxhp'],
                             defender['hp'] + max(1, defender['maxhp'] // 4))
    elif kind == 'flash-fire':
        defender['flash_fire'] = True


def blocks_stat_drop(m, stat):
    """Clear Body, White Smoke, Hyper Cutter, Keen Eye and Mist."""
    ab = m.get('ability')
    if m.get('mist'):
        return True
    if ab in (A.get('ABILITY_CLEAR_BODY'), A.get('ABILITY_WHITE_SMOKE')):
        return True
    if ab == A.get('ABILITY_HYPER_CUTTER') and stat == S.ATK:
        return True
    if ab == A.get('ABILITY_KEEN_EYE') and stat == S.ACC:
        return True
    return False


def blocks_flinch(m):
    return m.get('ability') == A.get('ABILITY_INNER_FOCUS')


def secondary_chance_multiplier(m):
    """Serene Grace doubles secondary effect rates; Shield Dust blocks them."""
    if m.get('ability') == A.get('ABILITY_SERENE_GRACE'):
        return 2.0
    return 1.0


def ignores_secondaries(defender):
    return defender.get('ability') == A.get('ABILITY_SHIELD_DUST')


def prevents_ohko(defender):
    return defender.get('ability') == A.get('ABILITY_STURDY')


def traps(defender, attacker):
    """Shadow Tag, Arena Trap and Magnet Pull prevent switching out."""
    ab = attacker.get('ability')
    if ab == A.get('ABILITY_SHADOW_TAG'):
        return True
    if ab == A.get('ABILITY_ARENA_TRAP') and \
            T['TYPE_FLYING'] not in defender['types'] and \
            defender.get('ability') != A.get('ABILITY_LEVITATE'):
        return True
    if ab == A.get('ABILITY_MAGNET_PULL') and T['TYPE_STEEL'] in defender['types']:
        return True
    return False


def on_end_of_turn(m, field, rng):
    """Speed Boost, Shed Skin, Rain Dish."""
    tags = []
    ab = m.get('ability')
    if ab == A.get('ABILITY_SPEED_BOOST') and m.get('turns_out', 0) > 0:
        if S.apply_stage(m, S.SPE, 1):
            tags.append('speed-boost')
    if ab == A.get('ABILITY_SHED_SKIN') and m.get('status') and rng.random() < 1 / 3:
        ST.cure(m)
        tags.append('shed-skin')
    if ab == A.get('ABILITY_RAIN_DISH') and field.get('weather') == WEATHER_RAIN:
        m['hp'] = min(m['maxhp'], m['hp'] + max(1, m['maxhp'] // 16))
        tags.append('rain-dish')
    return tags


def on_switch_out(m):
    """Natural Cure clears status on the way out."""
    if m.get('ability') == A.get('ABILITY_NATURAL_CURE') and m.get('status'):
        ST.cure(m)
        return 'natural-cure'
    return None


def weather_immune(m, weather):
    """Who is spared sandstorm and hail chip."""
    ab = m.get('ability')
    if weather == WEATHER_SANDSTORM:
        if ab in (A.get('ABILITY_SAND_VEIL'),):
            return True
        return any(t in m['types'] for t in
                   (T['TYPE_ROCK'], T['TYPE_GROUND'], T['TYPE_STEEL']))
    if weather == WEATHER_HAIL:
        return T['TYPE_ICE'] in m['types']
    return False


def air_lock_active(*mons):
    return any(m is not None and m.get('ability') in AIR_LOCK for m in mons)

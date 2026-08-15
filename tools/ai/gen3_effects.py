"""Move effects beyond "deal damage, maybe apply a status".

198 distinct effects appear on real Gen 3 moves. They are handled in three
groups:

  * **Stat changes** are derived from the effect's own constant name in
    `gen3_stats.stat_changes`, which covers about a third of them with no table
    here at all.
  * **Mechanically distinct effects** get an explicit handler below. This is
    everything that changes what a turn *is*: Protect, Substitute, the two-turn
    moves, Rest, the healing family, Baton Pass, Counter, Destiny Bond, the
    lock-in moves, Encore/Disable/Taunt, weather, screens, hazards.
  * **Effects with no battle consequence in a trainer fight** are listed in
    `INERT` and deliberately do nothing - Pay Day's coins, Teleport against a
    trainer, Splash. Listing them explicitly is what keeps "unhandled" and
    "handled as a no-op" distinguishable.

`resolve` returns a tag string describing what happened, or `None` to fall
through to the ordinary damage path.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen3_abilities as AB
import gen3_data as D
import gen3_stats as S
import gen3_status as ST

E = D.EFFECT_IDS
T = D.TYPE_IDS
A = D.ABILITY_IDS

WEATHER_NONE, WEATHER_RAIN, WEATHER_SUN, WEATHER_SANDSTORM, WEATHER_HAIL = range(5)


def name_of(effect_id):
    return D.EFFECT_NAMES.get(effect_id, '')


# Effects that resolve to nothing meaningful inside a trainer battle. Kept as
# an explicit list so that "we chose to ignore this" never reads as an
# oversight, and so a coverage report can separate the two.
INERT = {
    'EFFECT_PAY_DAY',            # coins; the damage half still applies
    'EFFECT_SPLASH',
    'EFFECT_TELEPORT',           # fails against a trainer
    'EFFECT_MUD_SPORT',          # halves Electric power; rare enough to skip
    'EFFECT_WATER_SPORT',
    'EFFECT_CAMOUFLAGE',         # terrain-dependent; indoors it is Normal
    'EFFECT_RECYCLE',
    'EFFECT_SNATCH',
    'EFFECT_MAGIC_COAT',
    'EFFECT_GRUDGE',
    'EFFECT_IMPRISON',
    'EFFECT_FOLLOW_ME',          # single battles only
    'EFFECT_HELPING_HAND',       # double battles only
    'EFFECT_PRESENT',            # damage path covers the common branch
    'EFFECT_SECRET_POWER',       # status handled by gen3_status
}

# Two-turn moves: charge on turn one, strike on turn two. Semi-invulnerable
# ones cannot be hit while charging.
CHARGE_EFFECTS = {
    'EFFECT_RAZOR_WIND': False,
    'EFFECT_SKULL_BASH': False,
    'EFFECT_SKY_ATTACK': False,
    'EFFECT_SOLAR_BEAM': False,
    'EFFECT_SEMI_INVULNERABLE': True,
    'EFFECT_FUTURE_SIGHT': False,
}

# Moves that lock the user in and end in confusion.
RAMPAGE = {'EFFECT_RAMPAGE'}

HEAL_HALF = {'EFFECT_RESTORE_HP', 'EFFECT_SOFTBOILED', 'EFFECT_MORNING_SUN',
             'EFFECT_SYNTHESIS', 'EFFECT_MOONLIGHT'}

_WEATHER_MOVE = {
    'EFFECT_RAIN_DANCE': WEATHER_RAIN,
    'EFFECT_SUNNY_DAY': WEATHER_SUN,
    'EFFECT_SANDSTORM': WEATHER_SANDSTORM,
    'EFFECT_HAIL': WEATHER_HAIL,
}


def init(m):
    """Clear the volatile state that does not survive a switch."""
    for key, val in (('confusion', 0), ('substitute', 0), ('charging', None),
                     ('invulnerable', False), ('rampage', 0), ('bide', 0),
                     ('bide_dmg', 0), ('trapped', 0), ('trap_dmg', 0),
                     ('seeded', False), ('protect_streak', 0), ('protecting', False),
                     ('encore', 0), ('encored_move', None), ('disable', 0),
                     ('disabled_move', None), ('taunt', 0), ('torment', False),
                     ('nightmare', False), ('attracted', False), ('flash_fire', False),
                     ('focus_energy', False), ('destiny_bond', False),
                     ('perish', 0), ('rollout', 0), ('fury_cutter', 0),
                     ('stockpile', 0), ('defense_curl', False), ('ingrain', False),
                     ('mean_looked', False), ('locked_on', False),
                     ('foresight', False), ('recharge', False), ('flinched', False),
                     ('uproar', 0), ('turns_out', 0), ('was_hit_this_turn', False),
                     ('mist', False), ('truant_ready', True)):
        m[key] = val
    return m


def healing_fraction(effect_name, weather):
    """Weather-dependent recovery moves heal 2/3 in sun and 1/4 otherwise."""
    if effect_name in ('EFFECT_MORNING_SUN', 'EFFECT_SYNTHESIS', 'EFFECT_MOONLIGHT'):
        if weather == WEATHER_SUN:
            return 2 / 3
        if weather == WEATHER_NONE:
            return 1 / 2
        return 1 / 4
    return 1 / 2


def multi_hit_count(effect_id, rng):
    """2-5 hits weighted 3/8, 3/8, 1/8, 1/8 - the Gen 3 distribution."""
    name = name_of(effect_id)
    if name == 'EFFECT_MULTI_HIT':
        r = rng.random()
        return 2 if r < 0.375 else 3 if r < 0.75 else 4 if r < 0.875 else 5
    if name in ('EFFECT_DOUBLE_HIT', 'EFFECT_TWINEEDLE'):
        return 2
    if name == 'EFFECT_TRIPLE_KICK':
        return 3
    if name == 'EFFECT_BEAT_UP':
        return 2
    return 1


def start_confusion(m, rng):
    if m.get('ability') == A.get('ABILITY_OWN_TEMPO') or m.get('confusion', 0) > 0:
        return False
    m['confusion'] = rng.randrange(2, 6)
    return True


def pre_move(m, rng):
    """Everything that can stop a move before it is chosen or executed.

    Returns (can_act, reason). Ordered as the game resolves them.
    """
    if m.get('recharge'):
        m['recharge'] = False
        return False, 'recharge'
    if m.get('ability') == A.get('ABILITY_TRUANT'):
        if not m.get('truant_ready', True):
            m['truant_ready'] = True
            return False, 'truant'
        m['truant_ready'] = False
    if m.get('flinched'):
        m['flinched'] = False
        return False, 'flinch'
    if m.get('confusion', 0) > 0:
        m['confusion'] -= 1
        if rng.random() < 0.5:
            # Confusion self-hit: a typeless 40-power physical hit on itself.
            hurt = max(1, ((2 * m['level'] // 5 + 2) * 40
                           * S.effective(m, S.ATK)) // max(1, S.effective(m, S.DEF))
                       // 50 + 2)
            m['hp'] = max(0, m['hp'] - hurt)
            return False, 'confused'
    if m.get('attracted') and rng.random() < 0.5:
        return False, 'attract'
    return True, None


def forced_move(m):
    """A move the user has no choice about this turn: charge, rampage, Encore."""
    if m.get('charging') is not None:
        return m['charging']
    if m.get('rampage', 0) > 0:
        return m.get('last_move')
    if m.get('encore', 0) > 0 and m.get('encored_move') is not None:
        return m['encored_move']
    if m.get('uproar', 0) > 0:
        return m.get('last_move')
    return None


def usable(m, move_id):
    """Disable, Taunt and Torment restrict which moves are legal."""
    if m.get('disable', 0) > 0 and m.get('disabled_move') == move_id:
        return False
    if m.get('taunt', 0) > 0 and D.MOVES[move_id]['power'] == 0:
        return False
    if m.get('torment') and m.get('last_move') == move_id:
        return False
    return True


def resolve(me, foe, rec, move_id, field, rng, depth=0):
    """Handle a non-damage-shaped effect. None means "fall through to damage"."""
    name = name_of(rec['effect'])
    if name in INERT:
        return None if rec['power'] else 'inert'

    # ---- protection
    if name == 'EFFECT_PROTECT':
        # Consecutive uses get geometrically less likely to work.
        streak = me.get('protect_streak', 0)
        if rng.random() < (1.0 / (1 << streak)):
            me['protecting'] = True
            me['protect_streak'] = streak + 1
            return 'protect'
        me['protect_streak'] = 0
        return 'fail'
    if name == 'EFFECT_ENDURE':
        streak = me.get('protect_streak', 0)
        if rng.random() < (1.0 / (1 << streak)):
            me['enduring'] = True
            me['protect_streak'] = streak + 1
            return 'endure'
        me['protect_streak'] = 0
        return 'fail'

    # ---- substitute
    if name == 'EFFECT_SUBSTITUTE':
        cost = me['maxhp'] // 4
        if me['hp'] <= cost or me.get('substitute'):
            return 'fail'
        me['hp'] -= cost
        me['substitute'] = cost
        return 'substitute'

    # ---- healing
    if name == 'EFFECT_REST':
        if me['hp'] == me['maxhp'] or ST.immune(me, ST.SLEEP) in ('ability:ABILITY_INSOMNIA',
                                                                  'ability:ABILITY_VITAL_SPIRIT'):
            return 'fail'
        me['hp'] = me['maxhp']
        ST.cure(me)
        me['status'] = ST.SLEEP
        me['sleep_turns'] = 2
        return 'rest'
    if name in HEAL_HALF:
        if me['hp'] >= me['maxhp']:
            return 'fail'
        frac = healing_fraction(name, field.get('weather', WEATHER_NONE))
        me['hp'] = min(me['maxhp'], me['hp'] + max(1, int(me['maxhp'] * frac)))
        return 'heal'
    if name == 'EFFECT_WISH':
        me['wish'] = 2
        return 'wish'
    if name == 'EFFECT_SWALLOW':
        n = me.get('stockpile', 0)
        if not n:
            return 'fail'
        frac = {1: 1 / 4, 2: 1 / 2, 3: 1.0}[min(3, n)]
        me['hp'] = min(me['maxhp'], me['hp'] + max(1, int(me['maxhp'] * frac)))
        me['stockpile'] = 0
        return 'heal'
    if name == 'EFFECT_STOCKPILE':
        if me.get('stockpile', 0) >= 3:
            return 'fail'
        me['stockpile'] = me.get('stockpile', 0) + 1
        return 'stockpile'
    if name == 'EFFECT_PAIN_SPLIT':
        total = me['hp'] + foe['hp']
        me['hp'] = min(me['maxhp'], total // 2)
        foe['hp'] = min(foe['maxhp'], total // 2)
        return 'pain-split'
    if name == 'EFFECT_BELLY_DRUM':
        cost = me['maxhp'] // 2
        if me['hp'] <= cost:
            return 'fail'
        me['hp'] -= cost
        me.setdefault('stages', {})[S.ATK] = S.MAX_STAGE
        return 'belly-drum'

    # ---- field state
    if name in _WEATHER_MOVE:
        field['weather'] = _WEATHER_MOVE[name]
        field['weather_turns'] = 5
        return 'weather'
    if name in ('EFFECT_LIGHT_SCREEN', 'EFFECT_REFLECT'):
        key = 'light_screen' if name == 'EFFECT_LIGHT_SCREEN' else 'reflect'
        side = field['sides'][me['_side']]
        if side.get(key, 0) > 0:
            return 'fail'
        side[key] = 5
        return 'screen'
    if name == 'EFFECT_SAFEGUARD':
        side = field['sides'][me['_side']]
        if side.get('safeguard', 0) > 0:
            return 'fail'
        side['safeguard'] = 5
        return 'safeguard'
    if name == 'EFFECT_MIST':
        me['mist'] = True
        return 'mist'
    if name == 'EFFECT_SPIKES':
        side = field['sides'][1 - me['_side']]
        if side.get('spikes', 0) >= 1:
            return 'fail'          # Gen 3 Spikes has a single layer
        side['spikes'] = 1
        return 'spikes'
    if name == 'EFFECT_RAPID_SPIN':
        field['sides'][me['_side']]['spikes'] = 0
        me['seeded'] = False
        me['trapped'] = 0
        return None                # damage still applies
    if name == 'EFFECT_HAZE':
        S.clear_stages(me)
        S.clear_stages(foe)
        return 'haze'

    # ---- lock-ins and restrictions
    if name == 'EFFECT_ENCORE':
        if foe.get('last_move') is None or foe.get('encore', 0) > 0:
            return 'fail'
        foe['encore'] = rng.randrange(3, 7)
        foe['encored_move'] = foe['last_move']
        return 'encore'
    if name == 'EFFECT_DISABLE':
        if foe.get('last_move') is None or foe.get('disable', 0) > 0:
            return 'fail'
        foe['disable'] = rng.randrange(2, 6)
        foe['disabled_move'] = foe['last_move']
        return 'disable'
    if name == 'EFFECT_TAUNT':
        if foe.get('taunt', 0) > 0:
            return 'fail'
        foe['taunt'] = 2
        return 'taunt'
    if name == 'EFFECT_TORMENT':
        foe['torment'] = True
        return 'torment'
    if name == 'EFFECT_MEAN_LOOK':
        foe['mean_looked'] = True
        return 'mean-look'
    if name == 'EFFECT_NIGHTMARE':
        if foe.get('status') != ST.SLEEP:
            return 'fail'
        foe['nightmare'] = True
        return 'nightmare'
    if name == 'EFFECT_ATTRACT':
        foe['attracted'] = True
        return 'attract'
    if name == 'EFFECT_LEECH_SEED':
        if T['TYPE_GRASS'] in foe['types'] or foe.get('seeded'):
            return 'fail'
        foe['seeded'] = True
        return 'seed'
    if name == 'EFFECT_PERISH_SONG':
        for m in (me, foe):
            if not m.get('perish'):
                m['perish'] = 4
        return 'perish'
    if name == 'EFFECT_DESTINY_BOND':
        me['destiny_bond'] = True
        return 'destiny-bond'
    if name == 'EFFECT_LOCK_ON':
        foe['locked_on'] = True
        return 'lock-on'
    if name == 'EFFECT_FORESIGHT':
        foe['foresight'] = True
        return 'foresight'
    if name == 'EFFECT_FOCUS_ENERGY':
        me['focus_energy'] = True
        return 'focus'
    if name == 'EFFECT_DEFENSE_CURL':
        me['defense_curl'] = True
        S.apply_stage(me, S.DEF, 1)
        return 'curl'
    if name == 'EFFECT_INGRAIN':
        me['ingrain'] = True
        return 'ingrain'
    if name == 'EFFECT_UPROAR':
        me['uproar'] = 3
        return None
    if name in ('EFFECT_REFRESH',):
        if me.get('status') in (ST.PARALYSIS, ST.POISON, ST.TOXIC, ST.BURN):
            ST.cure(me)
            return 'refresh'
        return 'fail'
    if name == 'EFFECT_HEAL_BELL':
        for m in field['sides'][me['_side']].get('party', ()):
            ST.cure(m)
        ST.cure(me)
        return 'heal-bell'
    if name == 'EFFECT_PSYCH_UP':
        me['stages'] = dict(foe.get('stages', {}))
        return 'psych-up'
    if name == 'EFFECT_ROLE_PLAY':
        if foe.get('ability'):
            me['ability'] = foe['ability']
        return 'role-play'
    if name == 'EFFECT_SKILL_SWAP':
        me['ability'], foe['ability'] = foe.get('ability'), me.get('ability')
        return 'skill-swap'
    if name == 'EFFECT_CURSE':
        if T['TYPE_GHOST'] in me['types']:
            me['hp'] = max(1, me['hp'] - me['maxhp'] // 2)
            foe['cursed'] = True
            return 'curse'
        S.apply_stage(me, S.ATK, 1)
        S.apply_stage(me, S.DEF, 1)
        S.apply_stage(me, S.SPE, -1)
        return 'curse-stat'

    # ---- item interaction
    if name in ('EFFECT_KNOCK_OFF',):
        foe['item'] = 0
        return None
    if name == 'EFFECT_THIEF':
        if not me.get('item') and foe.get('item'):
            me['item'], foe['item'] = foe['item'], 0
        return None
    if name == 'EFFECT_TRICK':
        me['item'], foe['item'] = foe.get('item', 0), me.get('item', 0)
        return 'trick'

    # ---- forced switches
    if name == 'EFFECT_ROAR':
        # Against a trainer this drags in a random healthy benched Pokemon.
        return 'forced-switch'

    # ---- retaliation
    if name in ('EFFECT_COUNTER', 'EFFECT_MIRROR_COAT'):
        want_phys = name == 'EFFECT_COUNTER'
        taken = me.get('phys_taken' if want_phys else 'spec_taken', 0)
        if taken <= 0:
            return 'fail'
        foe['hp'] = max(0, foe['hp'] - taken * 2)
        return 'counter'
    if name == 'EFFECT_BIDE':
        if me.get('bide', 0) <= 0:
            me['bide'] = 2
            me['bide_dmg'] = 0
            return 'bide'
        me['bide'] -= 1
        if me['bide'] > 0:
            return 'bide'
        foe['hp'] = max(0, foe['hp'] - 2 * me.get('bide_dmg', 0))
        me['bide_dmg'] = 0
        return 'hit'

    # ---- two-turn moves
    if name in CHARGE_EFFECTS:
        if name == 'EFFECT_SOLAR_BEAM' and \
                field.get('weather') == WEATHER_SUN:
            return None                    # fires immediately in sun
        if me.get('charging') == move_id:
            me['charging'] = None
            me['invulnerable'] = False
            return None
        me['charging'] = move_id
        me['invulnerable'] = CHARGE_EFFECTS[name]
        if name == 'EFFECT_SKULL_BASH':
            S.apply_stage(me, S.DEF, 1)
        return 'charge'

    if name in RAMPAGE:
        if me.get('rampage', 0) <= 0:
            me['rampage'] = rng.randrange(2, 4)
        me['rampage'] -= 1
        if me['rampage'] <= 0:
            start_confusion(me, rng)
        return None

    # ---- copy moves
    if name == 'EFFECT_MIRROR_MOVE':
        copied = foe.get('last_move')
        if copied is None or depth >= 2:
            return 'fail'
        return ('recurse', copied)
    if name in ('EFFECT_METRONOME', 'EFFECT_NATURE_POWER', 'EFFECT_ASSIST'):
        if depth >= 2:
            return 'fail'
        return ('recurse', rng.choice(_metronome_pool()))
    if name == 'EFFECT_SLEEP_TALK':
        if me.get('status') != ST.SLEEP or depth >= 2:
            return 'fail'
        pool = [mv for mv in me['moves']
                if D.MOVES[mv]['effect'] not in _NO_SLEEP_TALK]
        if not pool:
            return 'fail'
        return ('recurse', rng.choice(pool))
    if name == 'EFFECT_SNORE':
        if me.get('status') != ST.SLEEP:
            return 'fail'
        return None
    if name in ('EFFECT_MIMIC', 'EFFECT_SKETCH', 'EFFECT_TRANSFORM',
                'EFFECT_CONVERSION', 'EFFECT_CONVERSION_2'):
        return 'fail'                      # no lasting benefit inside one battle

    if name == 'EFFECT_MEMENTO':
        S.apply_stage(foe, S.ATK, -2)
        S.apply_stage(foe, S.SPA, -2)
        me['hp'] = 0
        return 'memento'
    if name == 'EFFECT_SPITE':
        return 'spite'
    if name == 'EFFECT_BATON_PASS':
        return 'baton-pass'
    if name == 'EFFECT_FAKE_OUT':
        if me.get('turns_out', 0) > 0:
            return 'fail'
        foe['flinched'] = not AB.blocks_flinch(foe)
        return None
    if name == 'EFFECT_FOCUS_PUNCH':
        if me.get('was_hit_this_turn'):
            return 'fail'
        return None
    if name == 'EFFECT_EXPLOSION':
        return None                        # damage path halves Defence, then
                                           # the caller faints the user
    return None


_NO_SLEEP_TALK = frozenset(x for x in (
    E.get('EFFECT_SLEEP_TALK'), E.get('EFFECT_BIDE'), E.get('EFFECT_FOCUS_PUNCH'),
    E.get('EFFECT_SEMI_INVULNERABLE'), E.get('EFFECT_SOLAR_BEAM'),
    E.get('EFFECT_RAZOR_WIND'), E.get('EFFECT_SKULL_BASH'),
    E.get('EFFECT_SKY_ATTACK')) if x is not None)

_POOL = None


def _metronome_pool():
    """Damaging moves that resolve without recursion or their own bookkeeping.

    Restricting the pool keeps Metronome from inventing strategies the policy
    could never reproduce, which would show up as unexplainable teacher labels.
    """
    global _POOL
    if _POOL is None:
        skip = {E.get(k) for k in (
            'EFFECT_METRONOME', 'EFFECT_MIRROR_MOVE', 'EFFECT_ASSIST',
            'EFFECT_SLEEP_TALK', 'EFFECT_NATURE_POWER', 'EFFECT_BIDE',
            'EFFECT_RAMPAGE', 'EFFECT_SEMI_INVULNERABLE', 'EFFECT_OHKO',
            'EFFECT_EXPLOSION', 'EFFECT_TRANSFORM', 'EFFECT_FUTURE_SIGHT')}
        _POOL = [mid for mid, rec in D.MOVES.items()
                 if rec['power'] > 0 and rec['effect'] not in skip and mid]
    return _POOL


def end_of_turn(m, foe, field, rng):
    """Residual effects in the Gen 3 order. Returns a list of tags."""
    tags = []
    if m['hp'] <= 0:
        return tags

    # weather chip
    weather = field.get('weather', WEATHER_NONE)
    if weather in (WEATHER_SANDSTORM, WEATHER_HAIL) and \
            not AB.weather_immune(m, weather) and \
            not AB.air_lock_active(m, foe):
        m['hp'] = max(0, m['hp'] - max(1, m['maxhp'] // 16))
        tags.append('weather-chip')
    if m['hp'] <= 0:
        return tags

    if m.get('ingrain'):
        m['hp'] = min(m['maxhp'], m['hp'] + max(1, m['maxhp'] // 16))
        tags.append('ingrain')

    dmg = ST.residual_damage(m)
    if dmg:
        m['hp'] = max(0, m['hp'] - dmg)
        tags.append('status-chip')
    if m['hp'] <= 0:
        return tags

    if m.get('nightmare') and m.get('status') == ST.SLEEP:
        m['hp'] = max(0, m['hp'] - max(1, m['maxhp'] // 4))
        tags.append('nightmare')
    if m.get('cursed'):
        m['hp'] = max(0, m['hp'] - max(1, m['maxhp'] // 4))
        tags.append('curse')
    if m['hp'] <= 0:
        return tags

    if m.get('seeded') and foe is not None and foe['hp'] > 0:
        drain = max(1, m['maxhp'] // 8)
        m['hp'] = max(0, m['hp'] - drain)
        if foe.get('ability') == A.get('ABILITY_LIQUID_OOZE'):
            pass
        else:
            foe['hp'] = min(foe['maxhp'], foe['hp'] + drain)
        tags.append('leech-seed')

    if m.get('trapped', 0) > 0:
        m['trapped'] -= 1
        m['hp'] = max(0, m['hp'] - m.get('trap_dmg', 0))
        tags.append('trap-chip')

    if m.get('wish', 0) > 0:
        m['wish'] -= 1
        if m['wish'] == 0 and m['hp'] > 0:
            m['hp'] = min(m['maxhp'], m['hp'] + m['maxhp'] // 2)
            tags.append('wish')

    # timers
    for key in ('encore', 'disable', 'taunt', 'uproar'):
        if m.get(key, 0) > 0:
            m[key] -= 1
            if key == 'encore' and m[key] == 0:
                m['encored_move'] = None
            if key == 'disable' and m[key] == 0:
                m['disabled_move'] = None

    if m.get('perish', 0) > 0:
        m['perish'] -= 1
        if m['perish'] == 0:
            m['hp'] = 0
            tags.append('perish')

    m['protecting'] = False
    m['enduring'] = False
    m['was_hit_this_turn'] = False
    m['phys_taken'] = 0
    m['spec_taken'] = 0
    m['turns_out'] = m.get('turns_out', 0) + 1
    return tags

"""Full-fidelity Gen 3 single-battle simulator.

Layered the same way as the Gen 1 sim this replaces - damage, status, stages,
switching, then everything else - but with the four things Gen 3 added that
change play outright:

  * **abilities**, which alter damage, immunity, speed, status and switching
  * **held items**, which are on most Emerald trainer Pokemon
  * **natures / IVs / EVs**, so a species no longer determines its stats
  * **weather and screens** as persistent field state

The action space is 4 moves plus up to 5 switch targets, so the policy can
express any legal choice on a full six-Pokemon team. The Gen 1 policy had two
switch slots and physically could not name the third bench Pokemon.

Not modelled, and absent from every Emerald trainer party: double battles,
Future Sight's delayed hit, Beat Up's per-party damage, and the weight-based
half of Low Kick (species weights are not in the battle tables).
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen3_abilities as AB
import gen3_damage as G
import gen3_data as D
import gen3_effects as EF
import gen3_items as IT
import gen3_stats as S
import gen3_status as ST

E = D.EFFECT_IDS
T = D.TYPE_IDS
A = D.ABILITY_IDS

NMOVES = 4
MAX_SWITCH = 5
NOUT = NMOVES + MAX_SWITCH
MAX_TURNS = 300

WEATHER_NONE, WEATHER_RAIN, WEATHER_SUN, WEATHER_SANDSTORM, WEATHER_HAIL = range(5)


# ------------------------------------------------------------ construction

def make_mon(species, level, moves, ability=None, item=0, nature=None,
             ivs=31, evs=0, friendship=70, name=None):
    """Build a battle-ready Pokemon from species data.

    `ivs` and `evs` may be a single number applied to every stat or a dict
    keyed by the `gen3_stats` stat constants.
    """
    info = D.SPECIES[species]
    iv = ivs if isinstance(ivs, dict) else {k: ivs for k in range(6)}
    ev = evs if isinstance(evs, dict) else {k: evs for k in range(6)}
    if ability is None:
        ability = info['abilities'][0]
    if nature is None:
        nature = D.NATURE_IDS.get('NATURE_HARDY', 0)

    def stat(k):
        return S.compute_stat(species, k, level, iv.get(k, 0), ev.get(k, 0), nature)

    hp = S.compute_stat(species, S.HP, level, iv.get(S.HP, 0), ev.get(S.HP, 0))
    m = dict(
        name=name or D.SPECIES_NAMES.get(species, str(species)),
        species=species, level=level,
        hp=hp, maxhp=hp,
        atk=stat(S.ATK), spe=stat(S.SPE), spa=stat(S.SPA), spd=stat(S.SPD),
        types=[t for t in info['types']],
        moves=[mv for mv in moves if mv],
        ability=ability, item=item, nature=nature, friendship=friendship,
        status=ST.NONE, sleep_turns=0, toxic_counter=0, stages={},
        base_ability=ability, base_types=[t for t in info['types']],
        last_move=None, _side=0,
    )
    m['def'] = stat(S.DEF)
    return EF.init(m)


def reset(m):
    """A fresh copy at full health with all volatile and non-volatile state
    cleared - what starting a new battle does, not what switching does."""
    c = dict(m)
    c['hp'] = c['maxhp']
    c['stages'] = {}
    c['types'] = list(m.get('base_types', m['types']))
    c['ability'] = m.get('base_ability', m.get('ability'))
    c['item'] = m.get('base_item', m.get('item', 0))
    c['base_item'] = c['item']
    ST.cure(c)
    return EF.init(c)


def clone_mon(m):
    c = dict(m)
    c['stages'] = dict(m.get('stages', {}))
    c['moves'] = list(m['moves'])
    c['types'] = list(m['types'])
    return c


# ------------------------------------------------------------------- teams

class Team:
    """One side: its Pokemon, which is active, and its side-wide field state."""

    def __init__(self, mons, side=0):
        self.mons = [reset(m) for m in mons]
        for m in self.mons:
            m['_side'] = side
        self.active = 0
        self.side = side

    @property
    def cur(self):
        return self.mons[self.active]

    def alive(self):
        return [i for i, m in enumerate(self.mons) if m['hp'] > 0]

    def bench(self):
        return [i for i in self.alive() if i != self.active]

    def switch_to(self, i, field=None, foe=None):
        out = self.mons[self.active]
        AB.on_switch_out(out)
        S.clear_stages(out)
        # Baton Pass would carry stages; nothing else does.
        EF.init(out)
        self.active = i
        inm = self.mons[i]
        inm['turns_out'] = 0
        if field is not None:
            self._entry_hazards(inm, field)
            if inm['hp'] > 0:
                AB.on_switch_in(inm, foe, field)

    def _entry_hazards(self, m, field):
        spikes = field['sides'][self.side].get('spikes', 0)
        if spikes and T['TYPE_FLYING'] not in m['types'] and \
                m.get('ability') != A.get('ABILITY_LEVITATE'):
            m['hp'] = max(0, m['hp'] - max(1, m['maxhp'] // 8))

    def force_next(self, field=None, foe=None):
        live = self.alive()
        if not live:
            return False
        if self.cur['hp'] <= 0:
            self.switch_to(live[0], field, foe)
        return True


def new_field():
    return dict(weather=WEATHER_NONE, weather_turns=0,
                sides=[dict(reflect=0, light_screen=0, safeguard=0, spikes=0),
                       dict(reflect=0, light_screen=0, safeguard=0, spikes=0)])


def clone_team(team):
    t = Team.__new__(Team)
    t.mons = [clone_mon(m) for m in team.mons]
    t.active = team.active
    t.side = team.side
    return t


def clone_field(field):
    return dict(weather=field['weather'], weather_turns=field['weather_turns'],
                sides=[dict(s) for s in field['sides']])


# ------------------------------------------------------------------ helpers

def air_lock(a, b):
    return AB.air_lock_active(a, b)


def effective_speed(m, field, foe=None):
    return ST.effective_speed(m, field.get('weather', WEATHER_NONE),
                              air_lock(m, foe))


def screens_against(field, defender_side):
    s = field['sides'][defender_side]
    return (s.get('reflect', 0) > 0, s.get('light_screen', 0) > 0)


def expected_damage(rec, att, dfd, field=None):
    """Expected damage in the current field state - the number every heuristic
    and every feature is built on."""
    field = field or new_field()
    return G.expected_damage(rec, att, dfd, field.get('weather', WEATHER_NONE),
                             screens_against(field, dfd.get('_side', 1)),
                             air_lock(att, dfd))


def legal_actions(side, allow_switch=True, trapped_by=None):
    """Move indices plus ('switch', slot) for each healthy benched Pokemon.

    Restricted by Disable, Taunt, Torment and by whatever the mon is locked
    into; if nothing is legal the mon Struggles, represented as move 0.
    """
    m = side.cur
    forced = EF.forced_move(m)
    if forced is not None and forced in m['moves']:
        acts = [m['moves'].index(forced)]
    else:
        acts = [i for i, mv in enumerate(m['moves'][:NMOVES]) if EF.usable(m, mv)]
        if not acts:
            acts = [0] if m['moves'] else []
    if allow_switch and forced is None:
        blocked = m.get('mean_looked') or m.get('trapped', 0) > 0 or \
            (trapped_by is not None and AB.traps(m, trapped_by))
        if not blocked:
            acts += [('switch', i) for i in side.bench()[:MAX_SWITCH]]
    return acts


def action_index(side, act):
    """Map an action onto a fixed output slot.

    Switch targets are addressed by position in the *living bench*, so slot
    `NMOVES + k` means the same thing regardless of which Pokemon is active or
    how many have already fainted.
    """
    if not isinstance(act, tuple):
        return act if act < NMOVES else None
    bench = side.bench()
    if act[1] not in bench:
        return None
    pos = bench.index(act[1])
    return NMOVES + pos if pos < MAX_SWITCH else None


def action_for_index(side, idx):
    if idx < NMOVES:
        return idx if idx < len(side.cur['moves']) else None
    bench = side.bench()
    pos = idx - NMOVES
    if pos >= len(bench):
        return None
    return ('switch', bench[pos])


def action_name(side, act):
    if isinstance(act, tuple):
        return 'SWITCH'
    mv = side.cur['moves']
    return D.MOVE_NAMES.get(mv[act], '?') if act < len(mv) else '?'


# ------------------------------------------------------------ move execution

def sample_damage(rec, att, dfd, field, rng, crit=None):
    """One damage roll, including the accuracy and crit rolls."""
    acc = G.accuracy(rec, att, dfd, field.get('weather', WEATHER_NONE))
    if rng.random() > acc:
        return None                        # missed
    if crit is None:
        crit = rng.random() < G.crit_probability(att, dfd, rec)
    base = G.base_damage(rec, att, dfd, field.get('weather', WEATHER_NONE),
                         crit, screens_against(field, dfd.get('_side', 1)),
                         air_lock(att, dfd))
    if base <= 0:
        return 0
    return max(1, base * (100 - rng.randrange(16)) // 100)


def _deal(att, dfd, dmg, rec, field):
    """Apply damage through Substitute, Endure and Focus Band."""
    if dmg <= 0:
        return 0
    if dfd.get('substitute', 0) > 0:
        absorbed = min(dmg, dfd['substitute'])
        dfd['substitute'] -= absorbed
        return 0                            # nothing reaches the Pokemon
    before = dfd['hp']
    dfd['hp'] = max(0, dfd['hp'] - dmg)
    dealt = before - dfd['hp']
    dfd['was_hit_this_turn'] = True
    if G.is_physical(rec['type']):
        dfd['phys_taken'] = dfd.get('phys_taken', 0) + dealt
    else:
        dfd['spec_taken'] = dfd.get('spec_taken', 0) + dealt
    if dfd['hp'] == 0 and dfd.get('enduring'):
        dfd['hp'] = 1
    return dealt


def resolve_move(me, foe, idx, field, rng, depth=0):
    """Execute one move. Returns a short tag describing the outcome."""
    if not isinstance(idx, int) or not 0 <= idx < len(me['moves']):
        raise ValueError(f'illegal move index {idx!r} for {me["name"]} '
                         f'with moves {me["moves"]}')
    return _resolve_move_id(me, foe, me['moves'][idx], field, rng, depth)


def _resolve_move_id(me, foe, move_id, field, rng, depth=0):
    rec = D.MOVES[move_id]
    me['last_move'] = move_id
    name = D.EFFECT_NAMES.get(rec['effect'], '')

    tag = EF.resolve(me, foe, rec, move_id, field, rng, depth)
    if isinstance(tag, tuple) and tag[0] == 'recurse':
        return _resolve_move_id(me, foe, tag[1], field, rng, depth + 1)
    if tag is not None:
        return tag

    # The target protected itself this turn.
    if foe.get('protecting') and rec['target'] != D.MOVE_TARGETS.get(
            'MOVE_TARGET_USER', 2):
        return 'protected'

    # Primary stat moves.
    changes = S.stat_changes(rec['effect'])
    if changes and rec['power'] == 0 and not S.is_secondary_stat_effect(rec['effect']):
        if any(not on_self for _, _, on_self in changes):
            if rng.random() > G.accuracy(rec, me, foe,
                                         field.get('weather', WEATHER_NONE)):
                return 'miss'
        moved = False
        for stat, delta, on_self in changes:
            target = me if on_self else foe
            if not on_self and AB.blocks_stat_drop(target, stat):
                continue
            moved |= bool(S.apply_stage(target, stat, delta))
        if name == 'EFFECT_SWAGGER':
            EF.start_confusion(foe, rng)
        if name == 'EFFECT_FLATTER':
            EF.start_confusion(foe, rng)
        return 'stage' if moved else 'fail'

    safeguard = field['sides'][foe.get('_side', 1)].get('safeguard', 0) > 0
    weather = field.get('weather', WEATHER_NONE)
    chance, status = ST.landing_chance(rec, foe, weather, safeguard)

    # Pure status moves.
    if rec['power'] == 0:
        if status is None:
            return 'fail'
        if rng.random() > G.accuracy(rec, me, foe, weather):
            return 'miss'
        if chance and rng.random() < chance:
            ST.apply_status(foe, status, rng, source=me)
            return 'status'
        return 'fail'

    # ---- damaging moves
    absorb = AB.absorbs(foe, rec)
    if absorb:
        AB.apply_absorption(foe, absorb)
        return 'absorbed'
    if G.type_effectiveness(rec, me, foe) == 0.0:
        return 'immune'
    if name == 'EFFECT_OHKO' and AB.prevents_ohko(foe):
        return 'sturdy'

    hits = EF.multi_hit_count(rec['effect'], rng)
    total = 0
    for _ in range(hits):
        dmg = sample_damage(rec, me, foe, field, rng)
        if dmg is None:
            if name == 'EFFECT_RECOIL_IF_MISS':
                me['hp'] = max(0, me['hp'] - me['maxhp'] // 2)
            return 'miss' if total == 0 else 'hit'
        total += _deal(me, foe, dmg, rec, field)
        if foe['hp'] <= 0:
            break

    if name == 'EFFECT_ROLLOUT':
        me['rollout'] = min(4, me.get('rollout', 0) + 1)
    if name == 'EFFECT_FURY_CUTTER':
        me['fury_cutter'] = min(4, me.get('fury_cutter', 0) + 1)

    if total and name in ('EFFECT_RECOIL', 'EFFECT_DOUBLE_EDGE'):
        frac = 4 if name == 'EFFECT_RECOIL' else 3
        me['hp'] = max(0, me['hp'] - max(1, total // frac))
    if total and name in ('EFFECT_ABSORB', 'EFFECT_DREAM_EATER'):
        if name == 'EFFECT_DREAM_EATER' and foe.get('status') != ST.SLEEP:
            return 'fail'
        me['hp'] = min(me['maxhp'], me['hp'] + max(1, total // 2))
    if name == 'EFFECT_EXPLOSION':
        me['hp'] = 0
    if name == 'EFFECT_RECHARGE' and foe['hp'] > 0:
        me['recharge'] = True
    if name == 'EFFECT_SUPERPOWER':
        S.apply_stage(me, S.ATK, -1)
        S.apply_stage(me, S.DEF, -1)
    if name == 'EFFECT_OVERHEAT':
        S.apply_stage(me, S.SPA, -2)
    if name == 'EFFECT_TRAP' and total:
        foe['trapped'] = rng.randrange(2, 6)
        foe['trap_dmg'] = max(1, foe['maxhp'] // 16)

    IT.after_damage_dealt(me, total)
    if total:
        AB.on_contact(me, foe, rec, rng)

    # Secondary effects only fire if the target survived and is not Shield Dust.
    if foe['hp'] > 0 and total and not AB.ignores_secondaries(foe):
        smul = AB.secondary_chance_multiplier(me)
        if chance and rng.random() < min(1.0, chance * smul):
            ST.apply_status(foe, status, rng, source=me)
        sec = S.stat_changes(rec['effect'])
        if sec and S.is_secondary_stat_effect(rec['effect']):
            if rng.random() < min(1.0, (rec['secondary_chance'] / 100.0) * smul):
                for stat, delta, on_self in sec:
                    target = me if on_self else foe
                    if not on_self and AB.blocks_stat_drop(target, stat):
                        continue
                    S.apply_stage(target, stat, delta)
        if name in ('EFFECT_FLINCH_HIT', 'EFFECT_FLINCH_MINIMIZE_HIT'):
            if rng.random() < min(1.0, (rec['secondary_chance'] / 100.0) * smul):
                foe['flinched'] = not AB.blocks_flinch(foe)
        elif rng.random() < IT.flinch_chance(me):
            foe['flinched'] = not AB.blocks_flinch(foe)
        if name in ('EFFECT_CONFUSE_HIT',) and \
                rng.random() < min(1.0, (rec['secondary_chance'] / 100.0) * smul):
            EF.start_confusion(foe, rng)

    if foe['hp'] <= 0 and IT.survives_ko(foe, rng):
        pass
    if foe['hp'] <= 0 and foe.get('destiny_bond'):
        me['hp'] = 0
    return 'hit'


# ------------------------------------------------------------------- a turn

def _priority(side, act, field, foe_mon, rng):
    """Turn order key: (bracket, speed, tiebreak). Higher goes first."""
    if isinstance(act, tuple):
        return (10, 0, 0)                  # switches resolve before all moves
    m = side.cur
    mv = m['moves'][act] if act < len(m['moves']) else 0
    prio = D.MOVES.get(mv, {}).get('priority', 0)
    speed = effective_speed(m, field, foe_mon)
    quick = 1 if IT.quick_claw(m, rng) else 0
    return (prio + quick * 6, speed, rng.random())


def step(E_team, P_team, ea, pa, field, rng):
    """Advance one turn. Returns False once a side is wiped out."""
    order = [(E_team, ea, P_team), (P_team, pa, E_team)]
    keys = [_priority(s, a, field, o.cur, rng) for s, a, o in order]
    if keys[1] > keys[0]:
        order.reverse()

    for side, act, other in order:
        if isinstance(act, tuple):
            side.switch_to(act[1], field, other.cur)

    for side, act, other in order:
        if isinstance(act, tuple) or side.cur['hp'] <= 0 or other.cur['hp'] <= 0:
            continue
        ok, _ = ST.can_act(side.cur, rng)
        if not ok:
            continue
        ok, _ = EF.pre_move(side.cur, rng)
        if not ok:
            continue
        if other.cur.get('invulnerable'):
            continue
        forced = EF.forced_move(side.cur)
        if forced is not None and forced in side.cur['moves']:
            act = side.cur['moves'].index(forced)
        if not isinstance(act, int) or act >= len(side.cur['moves']):
            continue
        tag = resolve_move(side.cur, other.cur, act, field, rng)
        if tag == 'forced-switch':
            live = [i for i in other.bench()]
            if live:
                other.switch_to(rng.choice(live), field, side.cur)

    # end of turn, in speed order
    tail = sorted((E_team, P_team),
                  key=lambda s: effective_speed(s.cur, field), reverse=True)
    for side in tail:
        other = P_team if side is E_team else E_team
        EF.end_of_turn(side.cur, other.cur, field, rng)
        if side.cur['hp'] > 0:
            IT.on_end_of_turn(side.cur)
            AB.on_end_of_turn(side.cur, field, rng)
            IT.check_pinch(side.cur, rng)

    if field.get('weather_turns', 0) > 0:
        field['weather_turns'] -= 1
        if field['weather_turns'] == 0:
            field['weather'] = WEATHER_NONE
    for s in field['sides']:
        for key in ('reflect', 'light_screen', 'safeguard'):
            if s.get(key, 0) > 0:
                s[key] -= 1

    return (E_team.force_next(field, P_team.cur)
            and P_team.force_next(field, E_team.cur))


def run_battle(ebrain, pbrain, eteam, pteam, seed, usage=None, log=None):
    """Play one battle to a conclusion. Mirrors the Gen 1 harness's return
    shape so the evaluation tooling ports unchanged."""
    rng = random.Random(seed)
    ernd = random.Random(seed ^ 0xE)
    prnd = random.Random(seed ^ 0x50)
    E_team, P_team = Team(eteam, side=0), Team(pteam, side=1)
    field = new_field()
    AB.on_switch_in(E_team.cur, P_team.cur, field)
    AB.on_switch_in(P_team.cur, E_team.cur, field)

    turns = 0
    while turns < MAX_TURNS and E_team.alive() and P_team.alive():
        turns += 1
        ea = ebrain.choose(E_team, P_team, field, ernd)
        pa = pbrain.choose(P_team, E_team, field, prnd)
        if usage is not None:
            key = action_name(E_team, ea)
            usage[key] = usage.get(key, 0) + 1
        if log is not None:
            log.append((turns, action_name(E_team, ea), action_name(P_team, pa)))
        if not step(E_team, P_team, ea, pa, field, rng):
            break

    e_left, p_left = len(E_team.alive()), len(P_team.alive())
    return dict(enemy_won=p_left == 0 and e_left > 0,
                player_won=e_left == 0 and p_left > 0,
                e_left=e_left, p_left=p_left, turns=turns,
                e_hp=[(m['hp'], m['maxhp'], m['status']) for m in E_team.mons],
                p_hp=[(m['hp'], m['maxhp'], m['status']) for m in P_team.mons])

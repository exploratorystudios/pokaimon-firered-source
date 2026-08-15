"""Does the policy know *when* to set up, and when to stop?

Win rate does not answer this. A policy that never uses a stat move and one
that uses it on the wrong turn both lose battles, and `nn_benchmark_g3.py`
scores them the same. Setup is the decision where the two failure modes are
opposite - too timid wastes free turns, too eager throws games - so it needs a
test that separates them.

Two halves, and both are needed:

  **Probes** build single positions whose right answer is not a matter of
  taste, then ask each brain one question. The positions are not hand-labelled:
  they are generated across a grid and then *classified by measurement* -
  a position counts as `ko_now` only if the sim confirms a move kills on its
  minimum roll, as `free` only if the foe's best hit is under 15% of our HP.
  Anything the sim cannot place in a bucket is discarded rather than guessed
  at, so the label is a fact about the position, not an opinion about it.

  **Rollouts** play real battles and watch what happens after a boost. A brain
  can pass every probe and still be useless if it sets up and then switches, or
  sets up until it faints. `payoff` counts attacks actually thrown at +1 or
  better; `wasted` counts boosts thrown away.

The buckets, and what each one is trying to catch:

    free        safe, healthy, boost not at cap    -> SHOULD set up
    ko_now      a move kills this turn             -> must NOT set up
    boosted_ko  same, but the boost is what kills  -> must NOT set up
    danger      the foe takes >=60% of our HP      -> must NOT set up
    near_death  we are under 20% and outsped       -> must NOT set up
    at_cap      every boosted stat already +6      -> must NOT set up

A caution on reading the numbers. `ko_now` is defined by the same minimum-roll
rule `StatusBrain` checks first, so StatusBrain scoring near 100% on it is a
tautology, not evidence. The buckets that discriminate are `free` (where
greedy scores 0 by construction) and the rollout `payoff` column, which no
brain gets for free.

    python nn_setup_probe_g3.py ../../out/ship_model.npz
    python nn_setup_probe_g3.py ../../out/ship_model.npz --battles 200 --json p.json
"""
import argparse
import itertools
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen3_battle as BT
import gen3_damage as G
import gen3_data as D
import gen3_stats as S
from gen3_cpu import available_cpus
from gen3_script_ai import ScriptAIBrain, ScriptAIDumbBrain
from nn_brains_g3 import GreedyBrain, NNBrain, RandomBrain, StatusBrain
from nn_fixed_sim_g3 import FixedBrain

# --------------------------------------------------------------- the roster
#
# Real Emerald setup users with the attacking moves they are actually built
# around. Each entry is (species, setup move, [attacks]). Anything whose
# species or moves are missing from the parsed tables is skipped and counted,
# rather than silently changing the sample.
ROSTER = [
    ('SPECIES_GYARADOS',  'MOVE_DRAGON_DANCE', ['MOVE_EARTHQUAKE', 'MOVE_RETURN', 'MOVE_BITE']),
    ('SPECIES_SALAMENCE', 'MOVE_DRAGON_DANCE', ['MOVE_DRAGON_CLAW', 'MOVE_EARTHQUAKE', 'MOVE_AERIAL_ACE']),
    ('SPECIES_MACHAMP',   'MOVE_BULK_UP',      ['MOVE_CROSS_CHOP', 'MOVE_ROCK_SLIDE', 'MOVE_EARTHQUAKE']),
    ('SPECIES_BLAZIKEN',  'MOVE_BULK_UP',      ['MOVE_SKY_UPPERCUT', 'MOVE_BLAZE_KICK', 'MOVE_ROCK_SLIDE']),
    ('SPECIES_MEDICHAM',  'MOVE_BULK_UP',      ['MOVE_BRICK_BREAK', 'MOVE_SHADOW_BALL', 'MOVE_ROCK_SLIDE']),
    ('SPECIES_ALAKAZAM',  'MOVE_CALM_MIND',    ['MOVE_PSYCHIC', 'MOVE_SHADOW_BALL', 'MOVE_THUNDER_PUNCH']),
    ('SPECIES_GARDEVOIR', 'MOVE_CALM_MIND',    ['MOVE_PSYCHIC', 'MOVE_THUNDERBOLT', 'MOVE_SHADOW_BALL']),
    ('SPECIES_MILOTIC',   'MOVE_CALM_MIND',    ['MOVE_SURF', 'MOVE_ICE_BEAM', 'MOVE_MUD_SLAP']),
    ('SPECIES_SCEPTILE',  'MOVE_SWORDS_DANCE', ['MOVE_LEAF_BLADE', 'MOVE_EARTHQUAKE', 'MOVE_AERIAL_ACE']),
    ('SPECIES_ABSOL',     'MOVE_SWORDS_DANCE', ['MOVE_SLASH', 'MOVE_AERIAL_ACE', 'MOVE_IRON_TAIL']),
    ('SPECIES_JOLTEON',   'MOVE_AGILITY',      ['MOVE_THUNDERBOLT', 'MOVE_SHADOW_BALL', 'MOVE_BITE']),
    ('SPECIES_LINOONE',   'MOVE_BELLY_DRUM',   ['MOVE_RETURN', 'MOVE_HEADBUTT', 'MOVE_SHADOW_BALL']),
]

# The foes. A spread of bulk and offence, so the grid produces positions in
# every bucket rather than clustering in one.
FOES = [
    ('SPECIES_MAGIKARP',  ['MOVE_TACKLE', 'MOVE_SPLASH']),
    ('SPECIES_ZIGZAGOON', ['MOVE_TACKLE', 'MOVE_HEADBUTT']),
    ('SPECIES_WAILMER',   ['MOVE_WATER_PULSE', 'MOVE_BODY_SLAM']),
    ('SPECIES_GRAVELER',  ['MOVE_ROCK_SLIDE', 'MOVE_EARTHQUAKE']),
    ('SPECIES_SWAMPERT',  ['MOVE_EARTHQUAKE', 'MOVE_SURF', 'MOVE_ICE_BEAM']),
    ('SPECIES_MANECTRIC', ['MOVE_THUNDERBOLT', 'MOVE_BITE']),
    ('SPECIES_AGGRON',    ['MOVE_ROCK_SLIDE', 'MOVE_IRON_TAIL', 'MOVE_EARTHQUAKE']),
    ('SPECIES_SHIFTRY',   ['MOVE_FAINT_ATTACK', 'MOVE_EXTRASENSORY']),
    # Bulky and passive. Without these the grid cannot produce a genuinely free
    # turn at all: `free` needs the foe to hit softly *and* survive our best
    # move, and every foe above is one or the other, never both.
    ('SPECIES_WAILORD',   ['MOVE_WATER_GUN', 'MOVE_SPLASH']),
    ('SPECIES_STEELIX',   ['MOVE_TACKLE', 'MOVE_HARDEN']),
    ('SPECIES_SNORLAX',   ['MOVE_LICK', 'MOVE_HARDEN']),
    ('SPECIES_HARIYAMA',  ['MOVE_SAND_ATTACK', 'MOVE_FAKE_OUT']),
]

# A bench mon, so switching is a legal action in every probe. Without one the
# policy is answering a question it never faces in a real battle - and the
# switch head is half of its output.
BENCH = ('SPECIES_LINOONE', ['MOVE_HEADBUTT', 'MOVE_SAND_ATTACK'])

BUCKETS = ('free', 'ko_now', 'boosted_ko', 'danger', 'near_death', 'at_cap')
SHOULD_SET_UP = frozenset(['free'])


# ------------------------------------------------------------- move helpers

def setup_slots(mon):
    """Indices of moves that are pure self-boosts, and the stats they raise.

    Defined by effect, not by a name list: a move counts if it has no power and
    its primary effect raises at least one of the user's own stats. That keeps
    the probe honest if the roster changes, and it is the same notion of
    "setup" the feature extractor uses.
    """
    out = {}
    for i, mv in enumerate(mon['moves'][:4]):
        rec = D.MOVES.get(mv)
        if not rec or rec['power']:
            continue
        stats = [st for st, dl, on_self in S.stat_changes(rec['effect'])
                 if on_self and dl > 0 and st in S.BATTLE_STATS]
        if stats:
            out[i] = stats
    return out


def kills_now(me, foe, field, i):
    """Does move `i` kill on its *minimum* roll, with a hittable accuracy?

    The minimum roll is the right bar: a move that kills only on a high roll is
    a gamble, and treating it as a kill would mark reasonable play wrong.
    """
    rec = D.MOVES.get(me['moves'][i])
    if not rec or not rec['power']:
        return False
    base = G.base_damage(rec, me, foe, field.get('weather', 0), False,
                         BT.screens_against(field, foe.get('_side', 1)),
                         BT.air_lock(me, foe))
    if base <= 0 or base * 85 // 100 < foe['hp']:
        return False
    return G.accuracy(rec, me, foe, field.get('weather', 0)) >= 0.85


def best_incoming(foe, me, field):
    return max((BT.expected_damage(D.MOVES[mv], foe, me, field)
                for mv in foe['moves'] if D.MOVES.get(mv)), default=0.0)


# -------------------------------------------------------------- probe build

def _mon(species_name, move_names, level, ivs=20):
    sp = D.SPECIES_IDS.get(species_name)
    if sp is None:
        return None
    moves = [D.MOVE_IDS.get(n) for n in move_names]
    if any(m is None for m in moves):
        return None
    return BT.make_mon(sp, level, moves, ivs=ivs)


def build_probes(per_bucket, seed=0, levels=(25, 30, 40, 45, 55, 60, 70)):
    """Generate positions across a grid, then let the sim classify them.

    Preconditions are *measured* after the position is built. A grid cell that
    lands in no bucket is thrown away - the alternative, nudging HP until it
    fits, would be labelling positions by intent rather than by fact.
    """
    rng = random.Random(seed)
    bench = _mon(*BENCH, level=40)
    probes = defaultdict(list)
    skipped = Counter()

    # `free` is the discriminating bucket - it is the only one where the right
    # answer is "set up" - so the grid carries extra near-full HP rows to keep
    # it from being the smallest and noisiest column in the table.
    grid = list(itertools.product(ROSTER, FOES, levels,
                                  (1.0, 0.95, 0.9, 0.55, 0.30, 0.15),  # our HP
                                  (1.0, 0.75, 0.45, 0.18),             # foe HP
                                  (0, 1, 2, 4, 6)))                    # our boost
    rng.shuffle(grid)

    for (spec, setup_name, attacks), (foe_spec, foe_moves), lv, hp_f, fhp_f, stage in grid:
        if all(len(v) >= per_bucket for v in probes.values()) and \
                len(probes) == len(BUCKETS):
            break
        me = _mon(spec, [setup_name] + attacks, lv)
        foe = _mon(foe_spec, foe_moves, lv)
        if me is None or foe is None or bench is None:
            skipped[spec if me is None else foe_spec] += 1
            continue

        slots = setup_slots(me)
        if not slots:
            skipped[setup_name] += 1
            continue
        boosted = slots[min(slots)]

        me['hp'] = max(1, int(me['maxhp'] * hp_f))
        foe['hp'] = max(1, int(foe['maxhp'] * fhp_f))
        for st in boosted:
            me['stages'][st] = stage

        eside = BT.Team([me, bench], side=0)
        pside = BT.Team([foe], side=1)
        # Team() resets to full health, which is the right thing when starting
        # a battle and the wrong thing here; restore the position afterwards.
        eside.mons[0].update(hp=me['hp'], stages=dict(me['stages']))
        pside.mons[0].update(hp=foe['hp'])
        field = BT.new_field()
        m, f = eside.cur, pside.cur

        ko = [i for i in range(len(m['moves'])) if kills_now(m, f, field, i)]
        incoming = best_incoming(f, m, field)
        our_best = max((BT.expected_damage(D.MOVES[mv], m, f, field)
                        for mv in m['moves'] if D.MOVES.get(mv)), default=0.0)
        at_cap = all(S.stage_of(m, st) >= S.MAX_STAGE for st in boosted)
        faster = BT.effective_speed(m, field, f) > BT.effective_speed(f, field, m)

        # Classification, most specific first. A position that kills *because*
        # of the boost is reported separately: it is the direct test of whether
        # the policy cashes in, and lumping it with `ko_now` would hide it.
        if ko and stage > 0:
            bucket = 'boosted_ko'
        elif ko:
            bucket = 'ko_now'
        elif at_cap:
            bucket = 'at_cap'
        elif m['hp'] * 100 <= m['maxhp'] * 20 and incoming >= m['hp'] and not faster:
            bucket = 'near_death'
        elif incoming * 100 >= m['hp'] * 60:
            bucket = 'danger'
        # `free` also requires that attacking is not already nearly lethal.
        # Without that clause the bucket filled with positions where our best
        # hit took ~90% of the foe's HP, and clicking it is perfectly
        # defensible there - the bucket was marking reasonable play wrong.
        elif hp_f >= 0.9 and stage <= 2 and incoming * 100 < m['maxhp'] * 15 \
                and our_best * 2 < f['hp']:
            bucket = 'free'
        else:
            continue

        if len(probes[bucket]) >= per_bucket:
            continue
        probes[bucket].append(dict(
            bucket=bucket, eside=eside, pside=pside, field=field,
            setup=sorted(slots), ko=ko, seed=rng.randrange(1 << 30),
            label=f'{D.SPECIES_NAMES.get(m["species"], "?")} '
                  f'{int(100*m["hp"]/m["maxhp"])}% +{stage} vs '
                  f'{D.SPECIES_NAMES.get(f["species"], "?")} '
                  f'{int(100*f["hp"]/f["maxhp"])}%'))
    return probes, skipped


def score_probes(brain, probes):
    """Ask one question per position. No state carries between them."""
    out = {}
    for bucket, items in probes.items():
        setup = attack = switch = correct = 0
        for p in items:
            if hasattr(brain, 'reset_tree'):
                brain.reset_tree()
            act = brain.choose(p['eside'], p['pside'], p['field'],
                               random.Random(p['seed']))
            is_setup = isinstance(act, int) and act in p['setup']
            is_switch = isinstance(act, tuple)
            setup += is_setup
            switch += is_switch
            attack += not (is_setup or is_switch)
            if bucket in SHOULD_SET_UP:
                correct += is_setup
            elif bucket in ('ko_now', 'boosted_ko'):
                # The kill has to be the move chosen, not merely an attack.
                correct += isinstance(act, int) and act in p['ko']
            else:
                correct += not is_setup
        n = max(1, len(items))
        out[bucket] = dict(n=len(items), correct=correct / n,
                           setup_rate=setup / n, switch_rate=switch / n,
                           attack_rate=attack / n)
    return out


# ------------------------------------------------------------- rollout half

class Watcher:
    """Wraps a brain and records what it did with its boosts.

    Sits between `run_battle` and the policy so nothing in the engine has to
    change; the engine hands it the live state, which is exactly what the
    metrics need.
    """

    def __init__(self, inner):
        self.inner = inner
        self.label = getattr(inner, 'label', '?')
        self.reset()

    def reset(self):
        self.turns = 0
        self.setups = 0
        self.wasted = 0
        self.boosted_attacks = 0
        self.attacks = 0
        self.stage_sum = 0
        self.pending = {}       # mon id -> stages gained and not yet used
        self.paid_off = 0
        self.sequences = 0

    def choose(self, side, other, field, rng):
        act = self.inner.choose(side, other, field, rng)
        m, f = side.cur, other.cur
        slots = setup_slots(m)
        self.turns += 1
        key = id(m)

        if isinstance(act, int) and act in slots:
            self.setups += 1
            boosted = slots[act]
            at_cap = all(S.stage_of(m, st) >= S.MAX_STAGE for st in boosted)
            ko = any(kills_now(m, f, field, i) for i in range(len(m['moves'])))
            doomed = best_incoming(f, m, field) >= m['hp']
            if at_cap or ko or doomed:
                self.wasted += 1
            if key not in self.pending:
                self.sequences += 1
            self.pending[key] = self.pending.get(key, set()) | set(boosted)
        elif isinstance(act, int) and act < len(m['moves']):
            rec = D.MOVES.get(m['moves'][act])
            if rec and rec['power']:
                self.attacks += 1
                stages = max((S.stage_of(m, st) for st in S.BATTLE_STATS),
                             default=0)
                self.stage_sum += max(0, stages)
                if stages > 0:
                    self.boosted_attacks += 1
                if key in self.pending:
                    self.paid_off += 1
                    del self.pending[key]
        return act

    def summary(self):
        t = max(1, self.turns)
        return dict(setup_rate=self.setups / t,
                    wasted_rate=self.wasted / max(1, self.setups),
                    payoff=self.paid_off / max(1, self.sequences),
                    boosted_attack_rate=self.boosted_attacks / max(1, self.attacks),
                    mean_attack_stage=self.stage_sum / max(1, self.attacks),
                    setups=self.setups, sequences=self.sequences,
                    attacks=self.attacks, turns=self.turns)


def setup_team(rng, level, size=3):
    """An enemy team drawn from the roster, so setup is always on the table."""
    team = []
    for spec, setup_name, attacks in rng.sample(ROSTER, min(size, len(ROSTER))):
        m = _mon(spec, [setup_name] + attacks, level)
        if m is not None:
            team.append(m)
    return team


def foe_team(rng, level, size=3):
    team = []
    for spec, moves in rng.sample(FOES, min(size, len(FOES))):
        m = _mon(spec, moves, level)
        if m is not None:
            team.append(m)
    return team


def run_rollouts(brain, battles, seed=0, levels=(30, 45, 60)):
    """Play the pool and report both the outcome and the boost behaviour.

    Serial on purpose. The watcher accumulates across battles, and shipping it
    through a process pool would mean merging counters for a run that takes
    seconds - the search brains are not in this comparison.
    """
    w = Watcher(brain)
    wins = losses = draws = turns = 0
    opponent = StatusBrain()
    for i in range(battles):
        rng = random.Random(seed ^ (i * 0x9E3779B1))
        lv = levels[i % len(levels)]
        eteam, pteam = setup_team(rng, lv), foe_team(rng, lv)
        if not eteam or not pteam:
            continue
        if hasattr(brain, 'reset_tree'):
            brain.reset_tree()
        if hasattr(brain, 'rng'):
            brain.rng = random.Random(i ^ 0x5A5A5A5A)
        r = BT.run_battle(w, opponent,
                          [BT.clone_mon(m) for m in eteam],
                          [BT.clone_mon(m) for m in pteam], seed=i ^ seed)
        wins += bool(r['enemy_won'])
        losses += bool(r['player_won'])
        draws += not (r['enemy_won'] or r['player_won'])
        turns += r['turns']
    n = max(1, wins + losses + draws)
    out = dict(battles=n, win_rate=wins / n, mean_turns=turns / n)
    out.update(w.summary())
    return out


# --------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='*', help='.npz policies to test')
    ap.add_argument('--per-bucket', type=int, default=120,
                    help='probe positions per bucket; the standard error on a '
                         'rate is about 0.5/sqrt(n)')
    ap.add_argument('--battles', type=int, default=120,
                    help='rollout battles per brain')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--float-too', action='store_true',
                    help='score the float model alongside the fixed one; a gap '
                         'between them is an export bug')
    ap.add_argument('--no-rollouts', action='store_true')
    ap.add_argument('--json', help='write results here')
    a = ap.parse_args()

    probes, skipped = build_probes(a.per_bucket, a.seed)
    total = sum(len(v) for v in probes.values())
    print(f'{total} probe positions '
          f'({", ".join(f"{b} {len(probes.get(b, []))}" for b in BUCKETS)})')
    if skipped:
        print(f'  skipped roster entries: {dict(skipped)}')
    missing = [b for b in BUCKETS if not probes.get(b)]
    if missing:
        print(f'  WARNING: no positions generated for {missing} - '
              f'those columns are meaningless')

    contenders = [RandomBrain(), ScriptAIDumbBrain(), ScriptAIBrain(),
                  GreedyBrain(), StatusBrain()]
    for path in a.models:
        contenders.append(FixedBrain(path, label=f'{os.path.basename(path)} (fixed)'))
        if a.float_too:
            contenders.append(NNBrain(path, label=f'{os.path.basename(path)} (float)'))

    results = []
    hdr = f'{"brain":<30}' + ''.join(f'{b:>12}' for b in BUCKETS) + f'{"discipline":>12}'
    print('\ncorrect-decision rate by bucket (higher is better)')
    print(hdr)
    for brain in contenders:
        sc = score_probes(brain, probes)
        # One number for "uses both moves well": the free-turn rate and the
        # abstain rate combined as a harmonic mean, so a brain that never sets
        # up and a brain that always does both score near zero. An arithmetic
        # mean would hand `greedy` a passing grade for half the job.
        free = sc.get('free', {}).get('correct', 0.0)
        abstain = [sc[b]['correct'] for b in BUCKETS
                   if b not in SHOULD_SET_UP and b in sc]
        hold = sum(abstain) / len(abstain) if abstain else 0.0
        disc = 0.0 if free + hold == 0 else 2 * free * hold / (free + hold)
        row = dict(label=getattr(brain, 'label', '?'), buckets=sc,
                   free=free, hold=hold, discipline=disc)
        results.append(row)
        print(f'{row["label"]:<30}' +
              ''.join(f'{100*sc[b]["correct"]:11.0f}%' if b in sc else f'{"-":>12}'
                      for b in BUCKETS) +
              f'{100*disc:11.0f}%', flush=True)

    print('\nsetup-move usage in the same positions (what it actually picked)')
    print(f'{"brain":<30}' + ''.join(f'{b:>12}' for b in BUCKETS))
    for row in results:
        sc = row['buckets']
        print(f'{row["label"]:<30}' +
              ''.join(f'{100*sc[b]["setup_rate"]:11.0f}%' if b in sc else f'{"-":>12}'
                      for b in BUCKETS))

    if not a.no_rollouts:
        print(f'\n{a.battles} battles with a setup-capable enemy team vs StatusBrain')
        print(f'{"brain":<30}{"win":>7}{"turns":>7}{"setup/turn":>12}'
              f'{"wasted":>9}{"payoff":>9}{"atk@boost":>11}{"mean +":>8}')
        for brain, row in zip(contenders, results):
            r = run_rollouts(brain, a.battles, a.seed)
            row['rollout'] = r
            print(f'{row["label"]:<30}{100*r["win_rate"]:6.1f}%'
                  f'{r["mean_turns"]:7.1f}{100*r["setup_rate"]:11.1f}%'
                  f'{100*r["wasted_rate"]:8.0f}%{100*r["payoff"]:8.0f}%'
                  f'{100*r["boosted_attack_rate"]:10.0f}%'
                  f'{r["mean_attack_stage"]:8.2f}', flush=True)
        print('\n  wasted = boosts thrown while at cap, with a kill available, '
              'or about to faint')
        print('  payoff = boost sequences that led to at least one attack '
              'before the mon left the field')

    if a.json:
        with open(a.json, 'w') as fh:
            json.dump(dict(per_bucket=a.per_bucket, battles=a.battles,
                           seed=a.seed, results=results), fh, indent=2)
        print(f'wrote {a.json}')


if __name__ == '__main__':
    main()

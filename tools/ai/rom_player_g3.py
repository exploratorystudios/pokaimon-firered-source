"""A simulated player who walks FireRed and gets stronger doing it.

The point is the *distribution*, not the player. A policy trained on balanced
6v6 teams meets none of the states it will actually face: a real playthrough
is lopsided, under-levelled in places, carries a half-evolved team, and hands
the enemy AI positions that a curated pool never produces. This is the thing
that made the Gen 1 dataset work and it is the same idea here.

Everything the player does is driven by ROM tables:

  * levels come from the growth curve in `experience_tables.h`
  * moves come from the level-up learnset, four at a time, oldest replaced
  * evolutions come from `evolution.h` and fire at the right level
  * catches come from the route's own encounter table

Nature and IVs are where a player is *not* the ROM: a real player's team has
whatever the game rolled. Those are sampled per Pokemon and held fixed, so a
run is reproducible from its seed. EVs stay at zero - modelling their accrual
needs the per-species yields and a model of what the player chose to fight, and
getting it half-right would bias the curve more than leaving it out.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen3_battle as BT
import gen3_data as D
import gen3_stats as S

EVO_LEVEL = None            # resolved below from the constants


def _evo_methods():
    """Evolution method ids that a playthrough can actually reach."""
    import re
    path = os.path.join(D.ROOT, 'include', 'constants', 'pokemon.h')
    with open(path) as fh:
        text = fh.read()
    out = {}
    for name, val in re.findall(r'#define\s+(EVO_\w+)\s+(\d+)', text):
        out[name] = int(val)
    return out


_EVO = _evo_methods()
EVO_LEVEL = _EVO.get('EVO_LEVEL', 4)
# Friendship, item and trade evolutions all happen in a real playthrough, but
# modelling when is guesswork. Level evolutions are exact, and they cover the
# large majority of what a player's team actually does.
LEVEL_METHODS = {v for k, v in _EVO.items()
                 if k in ('EVO_LEVEL', 'EVO_LEVEL_ATK_GT_DEF',
                          'EVO_LEVEL_ATK_EQ_DEF', 'EVO_LEVEL_ATK_LT_DEF',
                          'EVO_LEVEL_SILCOON', 'EVO_LEVEL_CASCOON',
                          'EVO_LEVEL_NINJASK')}

STARTERS = {'BULBASAUR': 'SPECIES_BULBASAUR', 'CHARMANDER': 'SPECIES_CHARMANDER',
            'SQUIRTLE': 'SPECIES_SQUIRTLE'}


def exp_from_defeating(species, level, participants=1, trainer=True):
    """The Gen 3 experience formula.

        exp = baseYield * level / 7 / participants,  x1.5 from a trainer

    Getting the divisor wrong is not a cosmetic error: an earlier version
    multiplied by 3 where it should have divided by 7, and the player arrived at
    the second gym ten levels ahead. `--trace` is what caught it, which is why
    the curve check is the first thing the notebook tells you to read.
    """
    base = D.SPECIES.get(species, {}).get('exp_yield', 60)
    exp = base * level // 7 // max(1, participants)
    if trainer:
        exp = exp * 3 // 2
    return max(1, exp)


class PlayerMon:
    """One Pokemon on the player's team, tracked across the whole run."""

    def __init__(self, species, level, rng, is_starter=False):
        self.species = species
        self.growth = D.SPECIES[species]['growth']
        self.exp = D.growth_exp(self.growth, level)
        self.is_starter = is_starter
        # A player's Pokemon is not the ROM's: nature and IVs are whatever the
        # game rolled, and EVs accumulate from whatever they happened to fight.
        self.nature = rng.randrange(25)
        self.ivs = {k: rng.randrange(16, 32) for k in range(6)}
        self.evs = {k: 0 for k in range(6)}
        abilities = [a for a in D.SPECIES[species]['abilities'] if a]
        self.ability = rng.choice(abilities) if abilities else 0
        self.item = 0
        self.moves = self._learn_moves()
        self.led = 0               # battles led, for rotation
        self.fought = 0            # battles entered at all, for roster turnover

    @property
    def level(self):
        return D.level_from_exp(self.growth, self.exp)

    def _learn_moves(self):
        """The four most recent level-up moves, which is what a player has."""
        lv = self.level
        known = [mv for l, mv in D.LEARNSETS.get(self.species, []) if l <= lv]
        seen, out = set(), []
        for mv in reversed(known):
            if mv in seen:
                continue
            seen.add(mv)
            out.append(mv)
            if len(out) == 4:
                break
        return list(reversed(out)) or [D.MOVE_IDS['MOVE_TACKLE']]

    def gain(self, amount, ev_yield=None):
        before = self.level
        self.exp += amount
        cap = D.growth_exp(self.growth, 100)
        self.exp = min(self.exp, cap)
        if ev_yield:
            for k, v in ev_yield.items():
                self.evs[k] = min(255, self.evs[k] + v)
        if self.level != before:
            self._evolve_if_due()
            self.moves = self._learn_moves()

    def _evolve_if_due(self):
        lv = self.level
        for method, param, target in D.EVOLUTIONS.get(self.species, []):
            if method in LEVEL_METHODS and param and lv >= param:
                if target in D.SPECIES:
                    self.species = target
                    self.growth = D.SPECIES[target]['growth']
                    abilities = [a for a in D.SPECIES[target]['abilities'] if a]
                    if abilities and self.ability not in abilities:
                        self.ability = abilities[0]
                    self._evolve_if_due()      # two-stage lines in one jump
                return

    def battle_mon(self):
        return BT.make_mon(self.species, self.level, self.moves,
                           ability=self.ability, item=self.item,
                           nature=self.nature, ivs=self.ivs, evs=self.evs)


class Player:
    """A team that carries forward across the whole walk."""

    def __init__(self, starter='SQUIRTLE', level=5, max_team=6, catch=True,
                 rng=None):
        import random
        self.rng = rng or random.Random(0)
        sp = D.SPECIES_IDS[STARTERS.get(starter.upper(), 'SPECIES_SQUIRTLE')]
        self.team = [PlayerMon(sp, level, self.rng, is_starter=True)]
        self.max_team = max_team
        self.do_catch = catch
        # What the enemy AI actually met. An unvaried roster is the failure
        # mode that looks like success - the rows are there, they are all the
        # same matchup - so it is measured rather than assumed.
        self.owned = {self.team[0].species}
        self.usage = {}            # species -> trainer battles entered
        self.leads = {}            # species -> trainer battles led

    def levels(self):
        return [m.level for m in self.team] or [5]

    def species(self):
        return [m.species for m in self.team]

    def consider_catch(self, wild, roster='keep'):
        """Add one route-appropriate Pokemon; optionally rotate the roster.

        A player does not catch everything, and a team of six identical-level
        route filler is not what anyone plays. One per area, biased toward the
        higher-level end of what the route offers, matches a real run closely
        enough that the level curve tracks.

        `roster='diverse'` is for data generation rather than realism. The
        default stops dead once the party is full - `len(self.team) >=
        self.max_team` returns immediately - so after six catches the roster
        never changes again and the whole back half of the game is fought by
        the same six Pokemon. Diverse mode instead retires the *least used*
        non-starter for an unseen species, one slot per area, and the newcomer
        arrives trained to the party's median level.

        Both halves matter. Rotating on usage keeps species turning over;
        training the newcomer is what makes it survivable, because a route
        catch dropped into a party twenty levels above it is not a team member,
        it is a free knock out, and the enemy AI would learn from states no
        real player reaches.
        """
        if not self.do_catch or not wild:
            return None
        have = set(self.species())
        options = [(lv, sp) for lv, sp in wild if sp not in have]
        if roster == 'diverse':
            options = [(lv, sp) for lv, sp in options if sp not in self.owned]
        if not options:
            return None
        options.sort()
        lv, sp = options[len(options) * 3 // 4]

        join = max(2, lv)
        if roster == 'diverse' and self.team:
            levels = sorted(m.level for m in self.team)
            join = max(join, levels[len(levels) // 2])

        if len(self.team) < self.max_team:
            mon = PlayerMon(sp, join, self.rng)
            self.team.append(mon)
            self.owned.add(sp)
            return mon
        if roster != 'diverse':
            return None
        # the starter is never rotated out; players do not box it
        droppable = [m for m in self.team if not m.is_starter]
        if not droppable:
            return None
        out = min(droppable, key=lambda m: (m.fought, m.level))
        mon = PlayerMon(sp, join, self.rng)
        self.team[self.team.index(out)] = mon
        self.owned.add(sp)
        return mon

    def award(self, defeated, participants=None):
        """Split experience over the Pokemon that fought."""
        share = participants or self.team
        if not share:
            return
        for species, level in defeated:
            gain = exp_from_defeating(species, level, len(share))
            for mon in share:
                mon.gain(gain)

    def battle_team(self, size=3, foe=None, rotate=False):
        """The Pokemon a player would actually send, best matchup first.

        Real players lead with something that beats what they can see, and the
        rest of the party trails behind. Sorting by level alone produces a
        lead choice no player makes.

        `rotate` spreads the lead across the roster instead of always sending
        the hardest counter. "Hardest counter first" is realistic for a player
        optimising each fight and produces a badly skewed distribution for
        training: one Pokemon that happens to counter most of the roster ends
        up in front of the AI for a large share of every decision it ever sees.
        Rotating orders by fewest battles led, matchup only as a tie-break, and
        the starter still always travels.
        """
        if not self.team:
            return [], []
        ranked = sorted(self.team, key=lambda m: -m.level)
        if foe is not None:
            def score(mon):
                bm = mon.battle_mon()
                out = max((BT.expected_damage(D.MOVES[mv], bm, foe)
                           for mv in bm['moves']), default=0.0)
                inc = max((BT.expected_damage(D.MOVES[mv], foe, bm)
                           for mv in foe['moves']), default=1.0)
                return -(out / max(1e-6, inc)) - mon.level / 100.0
            ranked = sorted(self.team, key=score)
        if rotate:
            base = {id(m): i for i, m in enumerate(ranked)}
            ranked = sorted(ranked, key=lambda m: (m.led, base[id(m)]))
            chosen = ranked[:max(1, size)]
            if not any(m.is_starter for m in chosen):
                starter = [m for m in ranked if m.is_starter][:1]
                if starter:
                    chosen = chosen[:max(0, size - 1)] + starter
        else:
            chosen = ranked[:size]
        self.owned.update(self.species())
        for m in chosen:
            m.fought += 1
            self.usage[m.species] = self.usage.get(m.species, 0) + 1
        if chosen:
            chosen[0].led += 1
            self.leads[chosen[0].species] = \
                self.leads.get(chosen[0].species, 0) + 1
        return [m.battle_mon() for m in chosen], chosen

    def grind(self, wild, battles, rng, spread=False):
        """Wild encounters between trainers - the level-curve knob.

        `spread` adds a second, equal pass aimed at whoever is furthest behind.
        It is additive rather than a redistribution on purpose: dividing the
        same experience over six Pokemon would drop the top of the curve, and
        the `wild` knob is calibrated against the gym leaders through exactly
        that top. So the front of the party gets what it always got and the
        bench catches up on top of it, which is what a player raising a newly
        rotated-in team member actually spends the extra time doing.
        """
        if not wild or battles <= 0 or not self.team:
            return
        for _ in range(battles):
            lv, sp = wild[rng.randrange(len(wild))]
            gain = exp_from_defeating(sp, lv, 1, trainer=False)
            for mon in self.team[:2]:
                mon.gain(gain)
        if not spread:
            return
        for _ in range(battles):
            top = max(m.level for m in self.team)
            behind = [m for m in self.team if m.level < top]
            if not behind:
                break
            worst = min(behind, key=lambda m: m.level)
            lv, sp = wild[rng.randrange(len(wild))]
            worst.gain(exp_from_defeating(sp, lv, 1, trainer=False))

    def heal(self):
        """A Pokemon Centre between areas. Levels and moves persist; nothing
        else does, because `battle_mon` rebuilds from scratch each fight."""
        return

    def describe(self):
        return ', '.join(f'{D.SPECIES_NAMES.get(m.species, "?")[8:]}L{m.level}'
                         for m in self.team)

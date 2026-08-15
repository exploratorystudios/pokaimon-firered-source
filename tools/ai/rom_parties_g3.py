"""Turning `trainer_parties.h` entries into battle-ready Pokemon.

A trainer party in the ROM is deliberately underspecified: most entries give
only a species, a level and an `iv` byte, and the game fills in the rest at
battle start. Reproducing that fill-in is what makes the sim's opponents the
same opponents the player actually meets, rather than a plausible-looking
approximation.

What the game does, and what this reproduces:

  * **moves** - a party with no explicit moveset gets the last four moves it
    would know from its level-up learnset at that level
  * **IVs** - the `iv` byte is 0-255 and scales to the 0-31 range
  * **ability** - chosen from the personality value; slot 0 unless the species
    has no ability there
  * **nature** - also from personality

Personality is random per battle in the real game. Deriving it from the party
slot instead keeps a party reproducible across runs, which matters because the
benchmark has to be comparable between models.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen3_battle as BT
import gen3_data as D

# Trainer classes that the ROM itself treats as serious opponents: the ones
# given the full AI flag set in `trainers.h`. Used to weight dataset generation
# towards states that matter.
AI_CHECK_VIABILITY = 1 << 2


def default_moves(species, level):
    """The four moves the game gives a Pokemon with no explicit moveset."""
    learnset = D.LEARNSETS.get(species, [])
    known = [mv for lv, mv in learnset if lv <= level]
    return known[-4:] if known else [D.MOVE_IDS['MOVE_TACKLE']]


def _personality(species, level, slot):
    """A stable stand-in for the game's random personality value."""
    return (species * 7919 + level * 104729 + slot * 15485863) & 0xFFFFFFFF


def build_mon(entry, slot=0, rng=None):
    """One party entry -> a battle Pokemon."""
    species = entry['species']
    if species not in D.SPECIES:
        return None
    level = max(1, entry['level'])
    moves = [m for m in entry.get('moves', []) if m] or default_moves(species, level)
    iv = min(31, entry.get('iv', 0) * 31 // 255)

    pid = _personality(species, level, slot)
    abilities = [a for a in D.SPECIES[species]['abilities'] if a]
    ability = abilities[pid % len(abilities)] if abilities else 0
    nature = pid % 25

    return BT.make_mon(species, level, moves, ability=ability,
                       item=entry.get('item', 0), nature=nature, ivs=iv, evs=0)


def build_team(trainer_id, rng=None):
    """A full party for one trainer id, or [] if it has none."""
    tr = D.TRAINERS.get(trainer_id)
    if not tr or not tr['party']:
        return []
    team = []
    for i, entry in enumerate(tr['party'][:6]):
        mon = build_mon(entry, i, rng)
        if mon is not None:
            team.append(mon)
    return team


def trainer_teams(min_size=1):
    """Every trainer id with a usable party, excluding the empty placeholder."""
    out = []
    for tid, tr in D.TRAINERS.items():
        if tr['double']:
            continue                     # single battles only
        if len(tr['party']) >= min_size:
            out.append(tid)
    return sorted(out)


def describe(trainer_id):
    tr = D.TRAINERS[trainer_id]
    cls = {v: k for k, v in D.TRAINER_CLASSES.items()}.get(tr['cls'], '?')
    party = ', '.join(f"{D.SPECIES_NAMES.get(e['species'], '?')[8:]}"
                      f"L{e['level']}" for e in tr['party'])
    return f"{tr['display']} ({cls[14:]}): {party}"


if __name__ == '__main__':
    ids = trainer_teams()
    print(f'{len(ids)} single-battle trainers with parties')
    sizes = {}
    for tid in ids:
        sizes[len(D.TRAINERS[tid]['party'])] = \
            sizes.get(len(D.TRAINERS[tid]['party']), 0) + 1
    print('party sizes:', dict(sorted(sizes.items())))
    custom = sum(1 for tid in ids
                 if any(e['moves'] for e in D.TRAINERS[tid]['party']))
    held = sum(1 for tid in ids
               if any(e['item'] for e in D.TRAINERS[tid]['party']))
    print(f'{custom} with custom movesets, {held} holding items')
    for tid in ids[:5]:
        print(' ', describe(tid))

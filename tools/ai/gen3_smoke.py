"""Sanity checks for the Gen 3 sim: battles finish, nothing crashes, and the
mechanics that matter actually fire.

Run before trusting any dataset. A silent mechanical failure here shows up
downstream as an unexplainable model, not as an error.
"""
import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen3_battle as BT
import gen3_damage as G
import gen3_data as D
import gen3_stats as S
import gen3_status as ST
import rom_parties_g3 as RP


class Greedy:
    """Always the highest expected damage; switches only when forced."""
    label = 'greedy'

    def choose(self, side, other, field, rng):
        acts = BT.legal_actions(side, allow_switch=False)
        if not acts:
            return 0
        best, bv = acts[0], -1.0
        for a in acts:
            if not isinstance(a, int):
                continue
            rec = D.MOVES[side.cur['moves'][a]]
            v = BT.expected_damage(rec, side.cur, other.cur, field)
            if v > bv:
                best, bv = a, v
        return best


class Random_:
    label = 'random'

    def choose(self, side, other, field, rng):
        acts = BT.legal_actions(side)
        return rng.choice(acts) if acts else 0


def main():
    print(D.summary())
    rng = random.Random(7)
    pool = RP.trainer_teams()
    print(f'{len(pool)} trainer parties usable')

    tally = Counter()
    turns = []
    fails = 0
    for i in range(300):
        a = RP.build_team(rng.choice(pool), rng)
        b = RP.build_team(rng.choice(pool), rng)
        if not a or not b:
            continue
        try:
            r = BT.run_battle(Greedy(), Random_(), a, b, seed=i)
        except Exception as exc:                       # noqa: BLE001
            fails += 1
            if fails <= 3:
                print(f'  FAIL seed {i}: {type(exc).__name__}: {exc}')
            continue
        tally['enemy' if r['enemy_won'] else
              'player' if r['player_won'] else 'draw'] += 1
        turns.append(r['turns'])

    print(f'battles: {dict(tally)}  failures: {fails}')
    print(f'mean turns: {sum(turns) / max(1, len(turns)):.1f}  '
          f'max: {max(turns) if turns else 0}')
    assert fails == 0, f'{fails} battles raised'
    assert tally['enemy'] > tally['player'], \
        'greedy should beat random; sim is likely wrong'
    stalls = sum(1 for t in turns if t >= BT.MAX_TURNS)
    print(f'turn-limit stalls: {stalls}/{len(turns)}')

    # mechanics probes
    T = D.TYPE_IDS
    ivy = BT.make_mon(D.SPECIES_IDS['SPECIES_GYARADOS'], 50, [D.MOVE_IDS['MOVE_TACKLE']],
                      ability=D.ABILITY_IDS['ABILITY_INTIMIDATE'])
    foe = BT.make_mon(D.SPECIES_IDS['SPECIES_RALTS'], 50, [D.MOVE_IDS['MOVE_TACKLE']])
    field = BT.new_field()
    import gen3_abilities as AB
    AB.on_switch_in(ivy, foe, field)
    assert S.stage_of(foe, S.ATK) == -1, 'Intimidate did not fire'
    print('Intimidate: ok')

    ninjask = BT.make_mon(D.SPECIES_IDS['SPECIES_SHEDINJA'], 30,
                          [D.MOVE_IDS['MOVE_SHADOW_BALL']],
                          ability=D.ABILITY_IDS['ABILITY_WONDER_GUARD'])
    rec = D.MOVES[D.MOVE_IDS['MOVE_TACKLE']]
    assert G.type_effectiveness(rec, foe, ninjask) == 0.0, 'Wonder Guard leaked'
    print('Wonder Guard: ok')

    gk = BT.make_mon(D.SPECIES_IDS['SPECIES_GROUDON'], 50,
                     [D.MOVE_IDS['MOVE_FIRE_BLAST']],
                     ability=D.ABILITY_IDS['ABILITY_DROUGHT'])
    f2 = BT.new_field()
    AB.on_switch_in(gk, foe, f2)
    assert f2['weather'] == BT.WEATHER_SUN, 'Drought did not set sun'
    print('Drought: ok')

    lefto = BT.make_mon(D.SPECIES_IDS['SPECIES_SNORLAX'], 50,
                        [D.MOVE_IDS['MOVE_TACKLE']],
                        item=D.ITEM_IDS['ITEM_LEFTOVERS'])
    lefto['hp'] = lefto['maxhp'] // 2
    before = lefto['hp']
    import gen3_items as IT
    IT.on_end_of_turn(lefto)
    assert lefto['hp'] > before, 'Leftovers did not heal'
    print('Leftovers: ok')

    # status immunities that Gen 1 did not have
    steel = BT.make_mon(D.SPECIES_IDS['SPECIES_SKARMORY'], 50, [1])
    assert ST.immune(steel, ST.POISON) is not None, 'Steel should resist poison'
    fire = BT.make_mon(D.SPECIES_IDS['SPECIES_TORCHIC'], 50, [1])
    assert ST.immune(fire, ST.BURN) is not None, 'Fire should resist burn'
    print('Type status immunities: ok')

    print('\nall smoke checks passed')


if __name__ == '__main__':
    main()

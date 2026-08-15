"""Mask labels that point at actions which provably do nothing.

The teacher searches over legal actions, and a legal action is not always a
meaningful one. Sleep on an already-sleeping target is legal; so is Swords Dance
at +6, Reflect when Reflect is already up, Toxic on a Steel type, and a Ground
move against Levitate. MCTS with a finite budget puts real visit mass on these
because they cost it nothing to try, and the policy then learns to imitate them.

In the Gen 1 pipeline the equivalent pass was worth 8-17 points of win rate: an
unannotated model spent 31.6% of every sleep window re-casting sleep on a
sleeping player. Gen 3 has strictly more ways for an action to be inert -
abilities and Safeguard add a whole category - so this matters more here, not
less.

The pass rewrites the *mask*, not the labels: a masked slot contributes nothing
to the loss instead of contributing a wrong target. Rows where everything is
masked are dropped.

    python nn_annotate_g3.py in.npz out.npz [--min-confidence=0.60]

`--min-confidence` drops rows where the teacher never committed. Labels are MCTS
visit shares; when the winning action holds only a small share, the argmax is
noise rather than judgement - and the policy can amplify it. In the Gen 1
pipeline this was worth more than every other annotation combined (+68% on the
gauntlet, using a twelfth of the data).

**It is not always worth anything.** Measured on a full-game Emerald set of
127,845 rows (10.6 rows per parameter), thresholds 0, 0.50, 0.75 and 0.80 all
tied within 0.6 standard errors over 2000 battles - a 14-battle spread. The same
pass measured a gain on a 45,502-row slice (3.8 rows/param). Filtering removes
label noise, and label noise only dominates when data is scarce; with enough
rows the network already averages over the undecided labels. Sweep it when data
is thin, leave it off when it is not.

This is not an opinion about which action is better. It declines to teach a
preference the teacher does not hold, which is the only class of annotation that
has ever paid here; every "this action is better" rule tried in Gen 1 measured
negative.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nn_contract_g3 as C
from nn_features_g3 import feature_names

NAMES = feature_names()
IDX = {n: i for i, n in enumerate(NAMES)}


def _col(name):
    return IDX[name]


def inert_move_slots(X):
    """Boolean [rows, 4]: this move slot is a provably wasted turn.

    Everything here is read off the feature vector rather than recomputed from
    the battle state, so the rule is exactly what the network can see. A rule
    the network cannot express is not a rule it can learn to avoid.
    """
    rows = len(X)
    out = np.zeros((rows, C.NMOVES), dtype=bool)
    foe_asleep = X[:, _col('foe_asleep')] > 0.5
    foe_para = X[:, _col('foe_para')] > 0.5
    foe_other = X[:, _col('foe_other_status')] > 0.5
    foe_statused = foe_asleep | foe_para | foe_other
    foe_safeguard = X[:, _col('foe_safeguard')] > 0.5
    foe_full = X[:, _col('foe_hp')] > 0.98
    my_full = X[:, _col('my_hp')] > 0.98

    for i in range(C.NMOVES):
        dmg = X[:, _col(f'move{i}_dmg_vs_hp')]
        status_chance = X[:, _col(f'move{i}_status_chance')]
        is_heal = X[:, _col(f'move{i}_is_heal')] > 0.5
        off_up = X[:, _col(f'move{i}_self_off_up')]
        def_up = X[:, _col(f'move{i}_self_def_up')]
        foe_down = X[:, _col(f'move{i}_foe_stat_down')]
        unusable = X[:, _col(f'move{i}_unusable')] > 0.5
        accuracy = X[:, _col(f'move{i}_accuracy')]
        blocked = X[:, _col(f'move{i}_blocked')] > 0.5

        no_damage = dmg <= 1e-6
        is_status_move = (status_chance > 0) & no_damage
        is_stat_move = ((off_up > 0) | (def_up > 0) | (foe_down > 0)) & no_damage

        # a status move that cannot land: already statused, Safeguard up, or the
        # landing chance is zero because of a type or ability immunity
        out[:, i] |= is_status_move & (foe_statused | foe_safeguard |
                                       (status_chance <= 1e-6))
        # healing at full health
        out[:, i] |= is_heal & my_full
        # the move is unusable this turn (Disable, Taunt, Torment)
        out[:, i] |= unusable
        # a damaging move that cannot connect at all
        out[:, i] |= (~no_damage) & (accuracy <= 1e-6)
        # A move the target is immune to, with no status rider to make it worth
        # the turn anyway. Levitate, Wonder Guard, Flash Fire and the absorb
        # abilities all land here, and none of them exist in Gen 1 - this is the
        # category that makes annotation matter more in Gen 3, not less.
        out[:, i] |= blocked & no_damage & (status_chance <= 1e-6)

        # a stat move already at the cap. The stage columns are (stage+6)/12, so
        # +6 reads as 1.0 and -6 as 0.0.
        at_off_cap = ((X[:, _col('my_stage_atk')] > 0.99) &
                      (X[:, _col('my_stage_spa')] > 0.99))
        at_def_cap = ((X[:, _col('my_stage_def')] > 0.99) &
                      (X[:, _col('my_stage_spd')] > 0.99))
        foe_at_floor = ((X[:, _col('foe_stage_atk')] < 0.01) &
                        (X[:, _col('foe_stage_spa')] < 0.01))
        out[:, i] |= is_stat_move & (off_up > 0) & at_off_cap
        out[:, i] |= is_stat_move & (def_up > 0) & at_def_cap
        out[:, i] |= is_stat_move & (foe_down > 0) & foe_at_floor
        # unused move slots read as all-zero and must never be a target
        out[:, i] |= (accuracy <= 1e-6) & no_damage & (status_chance <= 1e-6) \
            & (off_up <= 0) & (def_up <= 0) & (foe_down <= 0) & (~is_heal)
    return out


def inert_switch_slots(X):
    """Boolean [rows, 5]: this switch slot is not a real option."""
    rows = len(X)
    out = np.zeros((rows, C.MAX_SWITCH), dtype=bool)
    trapped = X[:, _col('trapped')] > 0.5
    for k in range(C.MAX_SWITCH):
        # an empty bench slot reads as exactly zero
        out[:, k] |= X[:, _col(f'bench_slot{k}')] <= 1e-6
        out[:, k] |= trapped
    return out


def annotate(X, Y, M):
    """Return a new mask and the fraction of label mass that was removed."""
    M = M.copy()
    bad = np.concatenate([inert_move_slots(X), inert_switch_slots(X)], axis=1)
    removed = float((Y * bad * M).sum()) / max(1e-9, float((Y * M).sum()))
    M[bad] = 0.0
    return M, removed


def confidence(Y, M):
    """Per-row share held by the teacher's preferred *surviving* action.

    Computed after masking, because masking can remove the action that held the
    mass - a row whose confidence came from an inert move is not a confident
    row once that move is masked out.
    """
    kept = Y * M
    tot = kept.sum(axis=1)
    peak = kept.max(axis=1)
    return np.where(tot > 1e-9, peak / np.maximum(tot, 1e-9), 0.0)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    flags = [a for a in sys.argv[1:] if a.startswith('--')]
    if len(args) < 2:
        print(__doc__)
        raise SystemExit(2)
    src, dst = args[0], args[1]
    min_conf = 0.0
    for f in flags:
        if f.startswith('--min-confidence='):
            min_conf = float(f.split('=', 1)[1])
    d = np.load(src, allow_pickle=False)
    C.validate_archive(d, src)
    X, Y, M = d['X'], d['Y'], d['M']
    C.validate_dataset(X, Y, M, src)

    M2, removed = annotate(X, Y, M)
    # Renormalise what survives, then drop rows with nothing left to learn from.
    Y2 = Y * M2
    totals = Y2.sum(axis=1)
    keep = totals > 1e-6
    Y2[keep] /= totals[keep][:, None]

    print(f'{len(X):,} rows in')
    print(f'  {100*removed:.1f}% of label mass pointed at provably inert actions')
    print(f'  {int((~keep).sum()):,} rows had no meaningful action left and are '
          f'dropped ({100*(~keep).mean():.1f}%)')

    if min_conf > 0:
        conf = confidence(Y2, M2)
        undecided = keep & (conf < min_conf)
        keep = keep & (conf >= min_conf)
        print(f'  confidence threshold {min_conf:.2f}: dropping '
              f'{int(undecided.sum()):,} rows where the teacher never committed '
              f'({100*undecided.mean():.1f}%)')
        print(f'  {int(keep.sum()):,} rows survive '
              f'({100*keep.mean():.1f}% of the input)')

    out = {k: d[k] for k in d.files
           if k not in ('X', 'Y', 'M', 'prov', 'outcome')}
    out.update(X=X[keep], Y=Y2[keep], M=M2[keep],
               pipeline_stage=np.str_('annotated'),
               min_confidence=np.float32(min_conf))
    if 'prov' in d and len(d['prov']) == len(X):
        out['prov'] = d['prov'][keep]
    if 'outcome' in d and len(d['outcome']) == len(X):
        out['outcome'] = d['outcome'][keep]
    np.savez_compressed(dst, **out)
    print(f'  wrote {dst}: {int(keep.sum()):,} rows')


if __name__ == '__main__':
    main()

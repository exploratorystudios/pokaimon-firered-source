"""Train the Emerald policy: masked cross-entropy, then int16 quantisation.

Numpy only - the network is 116 -> 96 -> 9 and the dataset is tens of thousands
of rows, so a GPU would spend more time on kernel launches than on arithmetic.
Generation is the expensive half of this pipeline, not training.

Two details that are not cosmetic:

**The loss is masked.** Illegal and provably-inert actions contribute nothing
rather than contributing a zero target. Training a softmax to output zero for an
action that was never available teaches the net about the *action space* instead
of about the position, and the effect compounds because most rows have several
unavailable slots.

**The loss is outcome weighted.** The MCTS visit policy is recorded before the
battle ends. Generation tags every row retrospectively with +1 for an enemy
win, -1 for a loss and 0 for a draw. Winning trajectories are reinforced more
than losing ones without pretending that a loss identifies a counterfactual
correct action. The three weights are CLI options and are stored in the model.

**Quantisation is measured, not assumed.** The ROM runs int16 fixed point, so
the float model is not the model that ships. `--report-quant` prints the
agreement between the two on held-out data; if that number is not ~100% the
exported weights are a different policy from the one that was validated.

    python nn_train_g3.py data.npz model.npz --epochs 400
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nn_contract_g3 as C


def softmax_masked(z, mask):
    z = np.where(mask > 0, z, -1e30)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z) * (mask > 0)
    return e / np.maximum(1e-30, e.sum(axis=1, keepdims=True))


def init_params(rng, nfeat, nhidden, nout):
    # He initialisation on the hidden layer, which is the one with the ReLU.
    W1 = rng.normal(0, np.sqrt(2.0 / nfeat), (nfeat, nhidden)).astype(np.float32)
    b1 = np.zeros(nhidden, np.float32)
    W2 = rng.normal(0, np.sqrt(1.0 / nhidden), (nhidden, nout)).astype(np.float32)
    b2 = np.zeros(nout, np.float32)
    return [W1, b1, W2, b2]


def forward(params, X):
    W1, b1, W2, b2 = params
    h = np.maximum(0.0, X @ W1 + b1)
    return h, h @ W2 + b2


def loss_and_grads(params, X, Y, M, sample_weight=None, train_negatives=False):
    """`train_negatives` stops masking actions out of the loss entirely.

    The mask holds two different things: actions that are illegal, and actions
    that are legal but provably inert. Excluding both from the softmax means the
    inert ones receive no gradient, so their logits stay wherever initialisation
    left them - and the ROM still offers them at decision time. Measured on the
    13 Aug set, the model's unmasked argmax lands on a masked slot 12.8% of the
    time: an untrained score beating every action it was actually taught.

    With this on, every output stays in the softmax and masked actions carry a
    target of zero, which teaches "never pick this" instead of teaching nothing.
    It is the same failure the Gen 1 pruning experiment produced from the other
    direction: removing actions from the label space made the policy choose them
    nearly twice as often.
    """
    W1, b1, W2, b2 = params
    n = len(X)
    h, z = forward(params, X)
    live = np.ones_like(M) if train_negatives else M
    p = softmax_masked(z, live)
    sw = (np.ones(n, np.float32) if sample_weight is None else
          np.asarray(sample_weight, dtype=np.float32))
    if sw.shape != (n,):
        raise ValueError(f'sample_weight expected {(n,)}, got {sw.shape}')
    weighted = sw[:, None]
    loss = -float((weighted * Y * np.log(np.maximum(1e-12, p))).sum()) / n

    dz = (p - Y) * (live > 0) * weighted / n
    gW2 = h.T @ dz
    gb2 = dz.sum(axis=0)
    dh = dz @ W2.T
    dh[h <= 0] = 0.0
    gW1 = X.T @ dh
    gb1 = dh.sum(axis=0)
    return loss, [gW1, gb1, gW2, gb2]


def agreement(params, X, Y, M, sample_weight=None):
    """Teacher argmax agreement, optionally weighted by terminal outcome."""
    _, z = forward(params, X)
    z = np.where(M > 0, z, -1e30)
    pred = z.argmax(axis=1)
    want = np.where(M > 0, Y, -1e30).argmax(axis=1)
    correct = (pred == want).astype(np.float64)
    if sample_weight is None:
        return float(correct.mean())
    sw = np.asarray(sample_weight, dtype=np.float64)
    return float((correct * sw).sum() / np.maximum(1e-12, sw.sum()))


def quantise(params):
    """Symmetric per-tensor int16 quantisation.

    Per-tensor rather than per-channel: the ROM's inner loop reads one scale per
    layer, and per-channel scales would need a divide per output neuron on a CPU
    with no divider. The measured cost of that choice is in `--report-quant`.
    """
    out = {}
    for name, arr in zip(('W1', 'b1', 'W2', 'b2'), params):
        peak = float(np.abs(arr).max()) or 1.0
        scale = peak / 32767.0
        q = np.clip(np.round(arr / scale), -32767, 32767).astype(np.int16)
        out[name] = q
        out[name + '_scale'] = np.float32(scale)
    return out


def dequantise(model):
    return [model['W1'].astype(np.float32) * float(model['W1_scale']),
            model['b1'].astype(np.float32) * float(model['b1_scale']),
            model['W2'].astype(np.float32) * float(model['W2_scale']),
            model['b2'].astype(np.float32) * float(model['b2_scale'])]


def train(X, Y, M, epochs=400, lr=0.05, batch=512, hidden=C.NHIDDEN,
          train_negatives=False,
          weight_decay=1e-5, seed=0, val_frac=0.1, verbose=True,
          sample_weight=None):
    rng = np.random.default_rng(seed)
    n = len(X)
    order = rng.permutation(n)
    # A held-out split by row is optimistic here - rows from one battle are
    # highly correlated - but the dataset does not carry battle ids, so this
    # measures generalisation across positions, not across battles. The
    # gauntlet in nn_benchmark_g3.py is the honest number.
    nval = max(1, int(n * val_frac))
    vi, ti = order[:nval], order[nval:]
    weights = (np.ones(n, np.float32) if sample_weight is None else
               np.asarray(sample_weight, dtype=np.float32))
    if weights.shape != (n,) or not np.isfinite(weights).all() or \
            np.any(weights <= 0):
        raise ValueError('sample weights must be finite, positive, and one per row')
    # Mean-one keeps the learning-rate scale comparable across weight choices.
    weights = weights / weights.mean()
    Xt, Yt, Mt, Wt = X[ti], Y[ti], M[ti], weights[ti]
    Xv, Yv, Mv, Wv = X[vi], Y[vi], M[vi], weights[vi]

    params = init_params(rng, X.shape[1], hidden, Y.shape[1])
    vel = [np.zeros_like(p) for p in params]
    best, best_params = -1.0, [p.copy() for p in params]
    t0 = time.time()

    for ep in range(epochs):
        idx = rng.permutation(len(Xt))
        # cosine decay: the last epochs matter more than the schedule's shape
        cur_lr = lr * 0.5 * (1 + np.cos(np.pi * ep / max(1, epochs)))
        for s in range(0, len(idx), batch):
            b = idx[s:s + batch]
            _, grads = loss_and_grads(params, Xt[b], Yt[b], Mt[b], Wt[b],
                                       train_negatives=train_negatives)
            for i, (p, g) in enumerate(zip(params, grads)):
                if p.ndim == 2:
                    g = g + weight_decay * p
                vel[i] = 0.9 * vel[i] - cur_lr * g
                p += vel[i]
        if (ep + 1) % max(1, epochs // 20) == 0 or ep == epochs - 1:
            va = agreement(params, Xv, Yv, Mv, Wv)
            tl, _ = loss_and_grads(params, Xt[:4096], Yt[:4096], Mt[:4096],
                                   Wt[:4096])
            if va > best:
                best, best_params = va, [p.copy() for p in params]
            if verbose:
                print(f'  epoch {ep+1:>4}/{epochs}  loss {tl:.4f}  '
                      f'val agreement {100*va:.1f}%  '
                      f'({time.time()-t0:.0f}s)', flush=True)
    return best_params, dict(val_agreement=best, n_train=len(Xt), n_val=len(Xv),
                             val_idx=vi)



def archive_outcomes(archive, n):
    """Return signed row outcomes, accepting both new and legacy archives."""
    if 'outcome' in archive:
        out = np.asarray(archive['outcome'], dtype=np.int8)
    elif 'prov' in archive and len(archive['prov']) == n:
        prov = np.asarray(archive['prov'])
        if prov.ndim == 2 and prov.shape[1] >= 3:
            out = prov[:, 2].astype(np.int8)
        elif prov.ndim == 2 and prov.shape[1] >= 2:
            # Legacy archives stored only enemy_won and did not distinguish draws.
            out = np.where(prov[:, 1] > 0, 1, -1).astype(np.int8)
        else:
            return None
    else:
        return None
    if out.shape != (n,) or not np.isin(out, (-1, 0, 1)).all():
        raise ValueError(f'outcome must be {n} signed values in -1, 0, 1')
    return out


def outcome_weights(outcomes, win_weight, loss_weight, draw_weight):
    if outcomes is None:
        return None
    return np.select((outcomes > 0, outcomes < 0),
                     (win_weight, loss_weight),
                     default=draw_weight).astype(np.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data')
    ap.add_argument('out')
    ap.add_argument('--epochs', type=int, default=400)
    ap.add_argument('--lr', type=float, default=0.05)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--hidden', type=int, default=C.NHIDDEN)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--train-negatives', action='store_true',
                    help='keep masked actions in the softmax with a target of '
                         'zero instead of excluding them. Masked-but-legal '
                         'actions otherwise get no gradient and the ROM still '
                         'offers them; see loss_and_grads')
    ap.add_argument('--win-weight', type=float, default=2.0,
                    help='loss multiplier for rows from enemy wins')
    ap.add_argument('--loss-weight', type=float, default=0.5,
                    help='loss multiplier for rows from enemy losses')
    ap.add_argument('--draw-weight', type=float, default=1.0,
                    help='loss multiplier for rows from drawn battles')
    ap.add_argument('--report-quant', action='store_true', default=True)
    a = ap.parse_args()

    d = np.load(a.data, allow_pickle=False)
    C.validate_archive(d, a.data)
    C.check_pool_version(d, a.data)
    X, Y, M = d['X'].astype(np.float32), d['Y'].astype(np.float32), \
        d['M'].astype(np.float32)
    C.validate_dataset(X, Y, M, a.data)
    if min(a.win_weight, a.loss_weight, a.draw_weight) <= 0:
        raise SystemExit('outcome weights must all be positive')
    outcomes = archive_outcomes(d, len(X))
    weights = outcome_weights(outcomes, a.win_weight, a.loss_weight,
                              a.draw_weight)
    if a.hidden != C.NHIDDEN:
        raise SystemExit(f'hidden must be {C.NHIDDEN} to match the ROM '
                         f'(nn_contract_g3.NHIDDEN); got {a.hidden}')

    print(f'{len(X):,} rows, {X.shape[1]} features, {Y.shape[1]} actions')
    legal = M.sum(axis=1)
    print(f'  mean legal actions per row: {legal.mean():.2f} '
          f'(min {int(legal.min())}, max {int(legal.max())})')
    if outcomes is None:
        print('  no row outcomes found: training unweighted')
    else:
        nw, nl, nd = (int((outcomes == value).sum()) for value in (1, -1, 0))
        print(f'  terminal outcomes: {nw:,} win rows, {nl:,} loss rows, '
              f'{nd:,} draw rows')
        print(f'  outcome weights: win {a.win_weight:g}, loss '
              f'{a.loss_weight:g}, draw {a.draw_weight:g}')

    params, info = train(X, Y, M, epochs=a.epochs, lr=a.lr, batch=a.batch,
                         hidden=a.hidden, seed=a.seed, sample_weight=weights,
                         train_negatives=a.train_negatives)
    print(f'\nbest held-out agreement with the teacher: '
          f'{100*info["val_agreement"]:.1f}%')

    model = quantise(params)
    if a.report_quant:
        vi = info['val_idx']
        vw = None if weights is None else weights[vi]
        fa = agreement(params, X[vi], Y[vi], M[vi], vw)
        qa = agreement(dequantise(model), X[vi], Y[vi], M[vi], vw)
        _, zf = forward(params, X[vi])
        _, zq = forward(dequantise(model), X[vi])
        same = float((np.where(M[vi] > 0, zf, -1e30).argmax(1) ==
                      np.where(M[vi] > 0, zq, -1e30).argmax(1)).mean())
        print(f'quantisation: float {100*fa:.1f}% -> int16 {100*qa:.1f}%; '
              f'the two agree on {100*same:.2f}% of held-out decisions')
        if same < 0.99:
            print('  WARNING: the exported model is a measurably different '
                  'policy from the one validated above')

    model.update(C.metadata())
    model['feature_schema'] = np.str_(C.SCHEMA)
    model['val_agreement'] = np.float32(info['val_agreement'])
    model['win_weight'] = np.float32(a.win_weight if outcomes is not None else 1.0)
    model['loss_weight'] = np.float32(a.loss_weight if outcomes is not None else 1.0)
    model['draw_weight'] = np.float32(a.draw_weight if outcomes is not None else 1.0)
    model['outcome_weighted'] = np.int64(outcomes is not None)
    C.validate_model(model, a.out)
    np.savez_compressed(a.out, **model)
    size = sum(v.nbytes for k, v in model.items() if hasattr(v, 'nbytes')
               and v.dtype == np.int16)
    print(f'wrote {a.out}: {size:,} bytes of int16 weights')


if __name__ == '__main__':
    main()

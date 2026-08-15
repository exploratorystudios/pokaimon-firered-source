"""The ROM's arithmetic, reproduced exactly in Python.

`nn_brains_g3.NNBrain` runs the model in float, which is fast and is what
training and evaluation use. It is *not* what the cartridge runs. This module
is: same clamp, same int16 weights, same 32-bit accumulator, same shift, same
integer truncation at every step.

Having both is the point. A policy that benchmarks well in float and plays
differently on hardware is the failure mode that is hardest to notice, because
nothing errors - the ROM just makes worse choices than the numbers promised.
`nn_policy_difftest_g3.py` compares the two on real states and reports the
disagreement rate; anything above a fraction of a percent means the exported
weights are a different policy from the validated one.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nn_contract_g3 as C


def quantise_input(x):
    """Features -> the ROM's input format: Q8, clamped, truncated."""
    q = np.floor(np.asarray(x, dtype=np.float64) * (1 << C.INPUT_Q)).astype(np.int64)
    return np.clip(q, 0, C.IN_CLAMP)


class FixedPolicy:
    """The exported model, evaluated the way `battle_ai_policy.c` evaluates it."""

    def __init__(self, model_path):
        m = np.load(model_path, allow_pickle=False)
        C.validate_model(m, model_path)
        self.W1 = m['W1'].astype(np.int64)
        self.W2 = m['W2'].astype(np.int64)
        s_w1 = float(m['W1_scale'])
        s_w2 = float(m['W2_scale'])
        s_b1 = float(m['b1_scale'])
        s_b2 = float(m['b2_scale'])

        q_in = 1.0 / (1 << C.INPUT_Q)
        exact = q_in * s_w1 / q_in
        self.shift1 = max(0, min(30, int(round(-np.log2(exact)))))

        acc1_scale = q_in * s_w1
        self.b1 = np.clip(np.round(m['b1'].astype(np.float64) * s_b1 / acc1_scale),
                          -(1 << 30), (1 << 30)).astype(np.int64)
        hidden_q_scale = (2.0 ** -self.shift1) * (1 << C.INPUT_Q) / s_w1
        acc2_scale = s_w2 / hidden_q_scale
        self.b2 = np.clip(np.round(m['b2'].astype(np.float64) * s_b2 / acc2_scale),
                          -(1 << 30), (1 << 30)).astype(np.int64)

    def scores(self, x):
        """Raw layer-2 accumulators for one feature vector or a batch."""
        xq = quantise_input(x)
        single = xq.ndim == 1
        if single:
            xq = xq[None, :]
        acc = xq @ self.W1 + self.b1
        # ReLU happens before the shift, exactly as in the C.
        acc = np.maximum(acc, 0)
        hidden = acc >> self.shift1
        out = hidden @ self.W2 + self.b2
        return out[0] if single else out

    def choose_index(self, x, mask=None):
        s = self.scores(x)
        if mask is not None:
            s = np.where(np.asarray(mask) > 0, s, np.iinfo(np.int64).min)
        return int(np.argmax(s))


class FixedBrain:
    """A battle brain that plays exactly what the ROM would play."""
    label = 'NN-fixed'

    def __init__(self, model_path, label='NN-fixed'):
        self.policy = FixedPolicy(model_path)
        self.label = label

    def choose(self, side, other, field, rng):
        import gen3_battle as BT
        import nn_features_g3 as NF
        acts = BT.legal_actions(side)
        if len(acts) <= 1:
            return acts[0] if acts else 0
        x = NF.extract(side, other, field)
        scores = self.policy.scores(x)
        best, bv = None, None
        for a in acts:
            i = BT.action_index(side, a)
            if i is None:
                continue
            if bv is None or scores[i] > bv:
                best, bv = a, scores[i]
        return best if best is not None else acts[0]

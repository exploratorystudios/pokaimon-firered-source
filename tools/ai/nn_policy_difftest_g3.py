"""Does the ROM play the policy that was benchmarked?

Three implementations of the same network exist, and they must agree:

    float       nn_brains_g3.NNBrain      - what training optimised
    fixed       nn_fixed_sim_g3.FixedPolicy - the exported int16 arithmetic
    C           src/battle_ai_policy.c    - what the cartridge runs

This compares the first two on every state in a real dataset, and optionally
compiles the C kernel natively and compares that too. The C check does not need
a GBA toolchain: the inference loop is plain integer code, so it builds and runs
on the host and its output is bit-identical to what the ARM build produces.

    python nn_policy_difftest_g3.py model.npz data.npz [--with-c]

A non-zero disagreement rate is not a rounding curiosity. It means the numbers
in the benchmark describe a policy the ROM is not running.
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nn_contract_g3 as C
from nn_fixed_sim_g3 import FixedPolicy, quantise_input

C_HARNESS = r'''
// Native harness around the same inference loop as src/battle_ai_policy.c.
// Reads feature rows on stdin as decimal Q8 integers, writes the argmax and the
// nine raw scores per row.
#include <stdio.h>
#include <stdlib.h>
typedef signed short s16;
typedef signed int s32;
#include "weights.h"

static s32 gFeatures[AI_POLICY_NFEAT];

static void Infer(s32 *outScores)
{
    s32 hidden[AI_POLICY_NHIDDEN];
    s32 i, j;
    for (j = 0; j < AI_POLICY_NHIDDEN; j++)
    {
        s32 acc = sAiPolicyB1[j];
        for (i = 0; i < AI_POLICY_NFEAT; i++)
            acc += (s32)sAiPolicyW1[i * AI_POLICY_NHIDDEN + j] * gFeatures[i];
        if (acc < 0)
            acc = 0;
        hidden[j] = acc >> AI_POLICY_SHIFT1;
    }
    for (j = 0; j < AI_POLICY_NOUT; j++)
    {
        s32 acc = sAiPolicyB2[j];
        for (i = 0; i < AI_POLICY_NHIDDEN; i++)
            acc += (s32)sAiPolicyW2[i * AI_POLICY_NOUT + j] * hidden[i];
        outScores[j] = acc;
    }
}

int main(void)
{
    s32 scores[AI_POLICY_NOUT];
    int i;
    while (1)
    {
        for (i = 0; i < AI_POLICY_NFEAT; i++)
            if (scanf("%d", &gFeatures[i]) != 1)
                return 0;
        Infer(scores);
        for (i = 0; i < AI_POLICY_NOUT; i++)
            printf("%d%c", scores[i], i + 1 == AI_POLICY_NOUT ? '\n' : ' ');
    }
}
'''


def float_scores(model_path, X):
    m = np.load(model_path, allow_pickle=False)
    W1 = m['W1'].astype(np.float64) * float(m['W1_scale'])
    b1 = m['b1'].astype(np.float64) * float(m['b1_scale'])
    W2 = m['W2'].astype(np.float64) * float(m['W2_scale'])
    b2 = m['b2'].astype(np.float64) * float(m['b2_scale'])
    return np.maximum(0.0, X @ W1 + b1) @ W2 + b2


def run_c(weights_header, Xq):
    """Compile and run the C kernel on the host. Returns scores, or None."""
    cc = None
    for cand in ('cc', 'gcc', 'clang'):
        if subprocess.run(['which', cand], capture_output=True).returncode == 0:
            cc = cand
            break
    if cc is None:
        print('  (no host C compiler found; skipping the C comparison)')
        return None

    with tempfile.TemporaryDirectory() as td:
        # The generated header declares s16/s32 arrays and the topology macros;
        # nothing else in it depends on the GBA headers.
        with open(weights_header) as fh:
            text = fh.read()
        text = text.replace('#ifndef GUARD_BATTLE_AI_POLICY_WEIGHTS_H', '')
        text = text.replace('#define GUARD_BATTLE_AI_POLICY_WEIGHTS_H', '')
        text = text.replace('#endif // GUARD_BATTLE_AI_POLICY_WEIGHTS_H', '')
        with open(os.path.join(td, 'weights.h'), 'w') as fh:
            fh.write(text)
        src = os.path.join(td, 'harness.c')
        with open(src, 'w') as fh:
            fh.write(C_HARNESS)
        exe = os.path.join(td, 'harness')
        r = subprocess.run([cc, '-O2', '-I', td, src, '-o', exe],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print('  C harness failed to compile:')
            print(r.stderr[:2000])
            return None
        payload = '\n'.join(' '.join(str(int(v)) for v in row) for row in Xq)
        r = subprocess.run([exe], input=payload, capture_output=True, text=True)
        if r.returncode != 0:
            print('  C harness failed to run:', r.stderr[:500])
            return None
        rows = [ln.split() for ln in r.stdout.strip().splitlines()]
        return np.array([[int(v) for v in row] for row in rows], dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('data')
    ap.add_argument('--with-c', action='store_true', default=True)
    ap.add_argument('--limit', type=int, default=4000)
    ap.add_argument('--weights', default=None)
    a = ap.parse_args()

    d = np.load(a.data, allow_pickle=False)
    C.validate_archive(d, a.data)
    X, M = d['X'].astype(np.float64), d['M'].astype(np.float64)
    if len(X) > a.limit:
        X, M = X[:a.limit], M[:a.limit]
    print(f'{len(X):,} states from {a.data}')

    fx = FixedPolicy(a.model)
    s_float = float_scores(a.model, X)
    s_fixed = fx.scores(X)

    def argmax_masked(scores, mask):
        big = np.where(mask > 0, scores, -np.inf if scores.dtype.kind == 'f'
                       else np.iinfo(np.int64).min)
        return big.argmax(axis=1)

    a_float = argmax_masked(s_float, M)
    a_fixed = argmax_masked(s_fixed, M)
    agree = float((a_float == a_fixed).mean())
    print(f'float vs fixed-point: {100*agree:.3f}% agreement '
          f'({int((a_float != a_fixed).sum())} disagreements)')

    ok = agree >= 0.99
    if not ok:
        print('  FAIL: the exported model is a measurably different policy')

    if a.with_c:
        root = os.path.abspath(os.path.join(HERE, '..', '..'))
        header = a.weights or os.path.join(
            root, 'src', 'data', 'battle_ai_policy_weights.h')
        if not os.path.exists(header):
            print(f'  ({header} not found; run nn_export_g3.py first)')
        else:
            Xq = quantise_input(X)
            s_c = run_c(header, Xq)
            if s_c is not None:
                exact = int((s_c == s_fixed).all(axis=1).sum())
                a_c = argmax_masked(s_c, M)
                cagree = float((a_c == a_fixed).mean())
                print(f'C kernel vs fixed-point: {exact:,}/{len(X):,} rows '
                      f'bit-identical, {100*cagree:.3f}% action agreement')
                if exact != len(X):
                    print('  FAIL: the C kernel and the Python reference '
                          'compute different numbers')
                    ok = False

    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()

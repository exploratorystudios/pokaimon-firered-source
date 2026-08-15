"""The single integration contract for the Emerald trainer policy.

Every generator, trainer, benchmark and exporter imports this module. Changing
these values is a ROM format change and requires matching work in
`src/battle_ai_policy.c`; scripts fail loudly rather than producing a model that
merely looks compatible and plays differently.

Why the shape differs from the Gen 1 policy
-------------------------------------------
The Gen 1 policy was 60 -> 40 -> 6 in int8 with Q6 inputs, because it had to run
as hand-written LR35902 assembly inside a 8-bit CPU's budget. Emerald is C on an
ARM7TDMI: there is a 32-bit multiplier, and the inference is a compiled loop.
That removes the reason for the tightest constraints, so this policy is wider,
sees more, and can name every switch target:

    * **9 outputs**, not 6 - four moves plus five switch slots, so a full 6v6
      team is expressible. The Gen 1 head had two switch slots and literally
      could not refer to the third benched Pokemon.
    * **116 inputs**, not 60 - the extra columns are Gen 3 mechanics that did
      not exist to encode before: abilities, held items, weather, screens,
      hazards, and the seventh and eighth stat stages.
    * **int16 weights with a 32-bit accumulator**, not int8. Still fixed point,
      still no floating point in the ROM, but with enough headroom that
      quantisation is not a measurable loss.

Weights are ~26 KB, which is a rounding error against FireRed's 16 MB cart.
"""
import numpy as np

FORMAT_VERSION = 1

# Feature/action semantics tag. The vector length does not change across every
# revision, so a stale artifact could load and merely play differently - this
# string is the thing that fails loudly.
#
#   g3_v1  first release: 116 features, 9 outputs, int16 weights.
#
# The game name is part of the tag deliberately. The Emerald and FireRed
# policies share a feature layout and a topology, so an Emerald model loads
# into this exporter without complaint and produces a ROM that plays a policy
# fit on Hoenn parties and a Hoenn level curve. Nothing downstream would
# notice; this string is what makes it fail instead.
SCHEMA = 'firered116_v1'

# Which pool the data was drawn from. Not a format change, so it does not gate
# loading - but a dataset only means something relative to its pool and scores
# are not comparable across pool versions. Recorded and reported.
POOL_VERSION = 1

NFEAT = 116
NHIDDEN = 96
NOUT = 9
NMOVES = 4
MAX_SWITCH = 5
PER_MOVE = 16

# Fixed-point format used by the ROM.
INPUT_Q = 8          # 1.0 == 256
IN_CLAMP = 384       # inputs clamp at 1.5
WEIGHT_Q = 12        # weights are int16 at 2^-12

MODEL_KEYS = ('W1', 'W1_scale', 'b1', 'b1_scale',
              'W2', 'W2_scale', 'b2', 'b2_scale')

assert NFEAT == NMOVES * PER_MOVE + 52, 'NFEAT must match the layout in nn_features_g3'
assert NOUT == NMOVES + MAX_SWITCH


def validate_dataset(X, Y, M=None, where='dataset'):
    if X.ndim != 2 or X.shape[1] != NFEAT:
        raise ValueError(f'{where}: expected X[:, {NFEAT}], got {X.shape}')
    if Y.ndim != 2 or Y.shape != (len(X), NOUT):
        raise ValueError(f'{where}: expected Y shape {(len(X), NOUT)}, got {Y.shape}')
    if M is not None and M.shape != Y.shape:
        raise ValueError(f'{where}: expected M shape {Y.shape}, got {M.shape}')
    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError(f'{where}: non-finite values')
    return True


def validate_archive(archive, where='dataset', stage=None):
    schema = str(archive['feature_schema']) if 'feature_schema' in archive else ''
    if schema != SCHEMA:
        raise ValueError(f'{where}: expected feature_schema {SCHEMA}, '
                         f'got {schema or "missing"}')
    if stage is not None:
        got = str(archive['pipeline_stage']) if 'pipeline_stage' in archive else ''
        if got != stage:
            raise ValueError(f'{where}: expected pipeline_stage {stage}, '
                             f'got {got or "missing"}')
    return True


def validate_model(model, where='model'):
    missing = [k for k in MODEL_KEYS if k not in model]
    if missing:
        raise ValueError(f'{where}: missing keys {missing}')
    shapes = {'W1': (NFEAT, NHIDDEN), 'b1': (NHIDDEN,),
              'W2': (NHIDDEN, NOUT), 'b2': (NOUT,)}
    for key, shape in shapes.items():
        if model[key].shape != shape:
            raise ValueError(f'{where}: {key} expected {shape}, got {model[key].shape}')
        if model[key].dtype != np.int16:
            raise ValueError(f'{where}: {key} must be int16, got {model[key].dtype}')
    for key in ('W1_scale', 'b1_scale', 'W2_scale', 'b2_scale'):
        if float(model[key]) <= 0:
            raise ValueError(f'{where}: {key} must be positive')
    for key, expected in (('nfeat', NFEAT), ('hidden', NHIDDEN), ('nout', NOUT)):
        if key in model and int(model[key]) != expected:
            raise ValueError(f'{where}: {key} expected {expected}, got {int(model[key])}')
    return True


def check_pool_version(archive, where='dataset'):
    """Warn loudly when data predates the current pool. Never silently compare."""
    got = int(archive['pool_version']) if 'pool_version' in archive else 1
    if got != POOL_VERSION:
        print(f'WARNING: {where} was drawn from POOL v{got}, current is '
              f'v{POOL_VERSION}. Win rates are not comparable across pools.')
    return got


def metadata():
    return dict(format_version=np.int64(FORMAT_VERSION), nfeat=np.int64(NFEAT),
                hidden=np.int64(NHIDDEN), nout=np.int64(NOUT),
                input_q=np.int64(INPUT_Q), input_clamp=np.int64(IN_CLAMP),
                weight_q=np.int64(WEIGHT_Q))

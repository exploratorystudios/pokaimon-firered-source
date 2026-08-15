"""Package a trained model so someone else can reproduce its benchmark.

A win rate is only meaningful next to the thing it was measured against, and
"the thing" here is a pool of trainer parties, a fixed opponent, and a set of
seeds. All three are derived from the sources, so the bundle carries the
sources rather than a frozen copy of the pool - which means a reviewer gets the
same numbers *and* can see where they came from.

    python build_benchmark_bundle_g3.py out/nn_model.npz

The bundle deliberately includes the dataset the model was trained on. Without
it, `nn_policy_difftest_g3.py` cannot be re-run, and the claim that the ROM runs
the benchmarked policy is unverifiable.
"""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
import nn_contract_g3 as C

TOOLS = ['gen3_data.py', 'gen3_stats.py', 'gen3_damage.py', 'gen3_status.py',
         'gen3_abilities.py', 'gen3_items.py', 'gen3_effects.py',
         'gen3_battle.py', 'gen3_mcts.py', 'gen3_smoke.py',
         'nn_contract_g3.py', 'nn_features_g3.py', 'nn_brains_g3.py',
         'nn_fixed_sim_g3.py', 'nn_policy_difftest_g3.py',
         'nn_benchmark_g3.py', 'nn_annotate_g3.py', 'nn_train_g3.py',
         'nn_export_g3.py', 'rom_parties_g3.py', 'rom_progression_g3.py',
         'rom_player_g3.py', 'nn_playthrough_g3.py', 'run_all_g3.py']

README = """# FireRed trainer policy — benchmark bundle

Reproduce the reported numbers:

    cd tools/ai
    python gen3_smoke.py                                   # the sim is sane
    python nn_policy_difftest_g3.py ../../nn_model.npz ../../nn_dataset.npz \\
        --weights ../../battle_ai_policy_weights.h
    python nn_benchmark_g3.py ../../nn_model.npz --battles 400 --float-too

What each step establishes:

- **smoke** — the simulator runs real trainer parties without failing, a greedy
  policy beats a random one, and the Gen 3 mechanics that a Gen 1 policy has no
  concept of (Intimidate, Wonder Guard, Drought, Leftovers, Steel/poison and
  Fire/burn immunities) actually fire.
- **difftest** — the float model, the Python replica of the ROM's integer
  arithmetic, and the C inference loop from `src/battle_ai_policy.c` compiled on
  the host all pick the same actions. Rows 2 and 3 must be bit-identical. If
  they are not, the benchmark below describes a policy the cartridge does not
  run.
- **benchmark** — win rate against a fixed opponent on fixed seeds, using real
  parties from `trainer_parties.h`. The policy under test is the fixed-point
  one, because that is what ships.

Read the mean turn count and the usage histogram alongside the win rate. A
policy that wins by stalling shows up there before it shows up anywhere else.

Contents are listed in `manifest.json`, with a sha256 for every file.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--dataset', default=None)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M')
    out = a.out or os.path.join(ROOT, f'emerald_ai_benchmark-{stamp}.tar.gz')
    header = os.path.join(ROOT, 'src', 'data', 'battle_ai_policy_weights.h')
    dataset = a.dataset or os.path.join(ROOT, 'out', 'nn_dataset.npz')

    members = []          # (source path, arcname)
    for name in TOOLS:
        p = os.path.join(HERE, name)
        if os.path.exists(p):
            members.append((p, f'tools/ai/{name}'))
    for p, arc in ((a.model, 'nn_model.npz'),
                   (dataset, 'nn_dataset.npz'),
                   (header, 'battle_ai_policy_weights.h'),
                   (os.path.join(ROOT, 'src', 'battle_ai_policy.c'),
                    'battle_ai_policy.c'),
                   (os.path.join(ROOT, 'out', 'benchmark.json'),
                    'benchmark.json')):
        if os.path.exists(p):
            members.append((p, arc))

    # The sources every table is parsed from travel too, or none of the tools
    # can even import.
    import build_training_bundle_g3 as BTB
    for rel in BTB.DATA_FILES + BTB.map_script_files():
        p = os.path.join(ROOT, rel)
        if os.path.exists(p):
            members.append((p, rel))

    manifest = dict(created=stamp, schema=C.SCHEMA,
                    pool_version=C.POOL_VERSION,
                    topology=[C.NFEAT, C.NHIDDEN, C.NOUT], files={})
    for src, arc in members:
        with open(src, 'rb') as fh:
            manifest['files'][arc] = hashlib.sha256(fh.read()).hexdigest()[:16]

    tmp_manifest = os.path.join(ROOT, 'out', '_manifest.json')
    os.makedirs(os.path.dirname(tmp_manifest), exist_ok=True)
    with open(tmp_manifest, 'w') as fh:
        json.dump(manifest, fh, indent=2)
    tmp_readme = os.path.join(ROOT, 'out', '_README.md')
    with open(tmp_readme, 'w') as fh:
        fh.write(README)

    with tarfile.open(out, 'w:gz') as tf:
        for src, arc in members:
            tf.add(src, arcname=arc)
        tf.add(tmp_manifest, arcname='manifest.json')
        tf.add(tmp_readme, arcname='README.md')
    os.remove(tmp_manifest)
    os.remove(tmp_readme)

    with open(out, 'rb') as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    print(f'wrote {out}')
    print(f'  {len(members) + 2} files, {os.path.getsize(out)/1e6:.1f} MB')
    print(f'  sha256 {digest}')


if __name__ == '__main__':
    main()

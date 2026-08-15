"""Package the pipeline for a remote machine.

The training notebook expects one tarball containing the tools, the pokefirered
sources the tables are parsed from, and nothing else. Generation is CPU-bound
and embarrassingly parallel across playthroughs, so the usual workflow is to
upload this to a many-core box, run the notebook, and bring back the model.

    python build_training_bundle_g3.py [--out pokefirered_ai_remote.tar.gz]

Deliberately *not* included: build artifacts, graphics, audio, maps beyond the
script and object-event files the trainer order is read from. The bundle is a few megabytes rather
than fifty, which matters when the notebook has to upload it.
"""
import argparse
import hashlib
import os
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))

# Everything gen3_data.py parses, plus the map scripts rom_progression_g3.py
# reads the trainer order from.
DATA_FILES = [
    'include/constants/moves.h',
    'include/constants/species.h',
    'include/constants/items.h',
    'include/constants/abilities.h',
    'include/constants/hold_effects.h',
    'include/constants/battle_move_effects.h',
    'include/constants/pokemon.h',
    'include/constants/battle.h',
    'include/constants/battle_ai.h',
    'include/constants/trainers.h',
    'include/constants/opponents.h',
    'include/battle_main.h',
    'include/item.h',
    'src/data/battle_moves.h',
    'src/data/pokemon/species_info.h',
    'src/data/pokemon/level_up_learnsets.h',
    'src/data/pokemon/level_up_learnset_pointers.h',
    'src/data/pokemon/evolution.h',
    'src/data/pokemon/experience_tables.h',
    'src/data/items.json',
    'src/data/trainers.h',
    'src/data/trainer_parties.h',
    'src/data/wild_encounters.json',
    'src/battle_main.c',
    'src/pokemon.c',
]

TOOL_GLOB = ('gen3_', 'nn_', 'rom_', 'run_all_g3', 'build_')

# Every script the notebook invokes by name. The prefix glob above should pick
# these up anyway, but a bundle that is missing one fails on a remote machine at
# the cell that calls it - after the upload, after the unpack, with no clue that
# the cause is a stale tarball. Checking here turns that into a build-time
# error. This list was added after a bundle shipped without gen3_damage_test.py
# and nn_teacher_gate_g3.py and failed exactly that way.
REQUIRED = [
    'gen3_data.py', 'gen3_damage_test.py', 'gen3_smoke.py',
    'rom_progression_g3.py', 'nn_teacher_gate_g3.py',
    'nn_playthrough_g3.py', 'nn_annotate_g3.py', 'nn_train_g3.py',
    'nn_export_g3.py', 'nn_policy_difftest_g3.py', 'nn_benchmark_g3.py',
    'run_all_g3.py',
]


def tool_files():
    out = []
    for name in sorted(os.listdir(HERE)):
        if not name.endswith('.py'):
            continue
        if name.startswith(TOOL_GLOB):
            out.append(os.path.join('tools', 'ai', name))
    return out


def map_script_files():
    """Everything rom_progression_g3.py reads to place trainers on maps.

    Three sources, not one. FireRed keeps most battle scripts in the shared
    `data/scripts/*.inc` rather than per map, and it is each map's `map.json`
    that names which NPC runs which script - so a bundle carrying only
    `data/maps/*/scripts.inc` produces a progression with 36 battles in it
    instead of 468, silently.
    """
    out = []
    maps = os.path.join(ROOT, 'data', 'maps')
    if os.path.isdir(maps):
        for name in sorted(os.listdir(maps)):
            for leaf in ('scripts.inc', 'map.json'):
                path = os.path.join('data', 'maps', name, leaf)
                if os.path.exists(os.path.join(ROOT, path)):
                    out.append(path)
    scripts = os.path.join(ROOT, 'data', 'scripts')
    if os.path.isdir(scripts):
        for name in sorted(os.listdir(scripts)):
            if name.endswith('.inc'):
                out.append(os.path.join('data', 'scripts', name))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'pokefirered_ai_remote.tar.gz'))
    a = ap.parse_args()

    members = tool_files() + DATA_FILES + map_script_files()

    # Fail here rather than on the remote machine.
    packaged = {os.path.basename(m) for m in members}
    absent = [r for r in REQUIRED if r not in packaged]
    if absent:
        raise SystemExit(f'bundle would be missing scripts the notebook calls: '
                         f'{absent}\nfix tool_files()/REQUIRED before shipping')
    missing = [m for m in members if not os.path.exists(os.path.join(ROOT, m))]
    if missing:
        print(f'WARNING: {len(missing)} listed files are missing, e.g. {missing[:3]}')
        members = [m for m in members if m not in missing]

    with tarfile.open(a.out, 'w:gz') as tf:
        for rel in members:
            tf.add(os.path.join(ROOT, rel), arcname=os.path.join('pokefirered', rel))
        # A notebook copy travels with the bundle so the remote box needs
        # nothing else.
        nb = os.path.join(ROOT, 'notebooks', 'pokefirered_ai_training.ipynb')
        if os.path.exists(nb):
            tf.add(nb, arcname='pokefirered/notebooks/pokefirered_ai_training.ipynb')

    size = os.path.getsize(a.out)
    with open(a.out, 'rb') as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    print(f'wrote {a.out}')
    print(f'  {len(members)} files, {size/1e6:.1f} MB')
    print(f'  sha256 {digest}')


if __name__ == '__main__':
    main()

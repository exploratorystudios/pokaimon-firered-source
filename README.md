# PokAImon Fire Red


[Click here to download the ips patch!](https://www.romhacking.net/hacks/9894/)

Pokémon FireRed with a learned neural-network policy for enemy trainer battles. The policy was distilled from a search-based heuristic teacher over simulated playthroughs and is compiled directly into the Game Boy Advance ROM.

The original Kanto adventure, maps, encounters, Pokémon data, and general game balance are preserved. Trainers that normally opt into FireRed's stronger `AI_SCRIPT_CHECK_VIABILITY` logic instead use the learned policy in single battles for both move choice and switching. Wild battles and double-battle AI retain their original behavior.

## What the AI considers

- damage, accuracy, priority, speed, and possible knockouts
- status, healing, setup moves, and stat stages
- current HP and the remaining members of both teams
- legal switches and the value of switching
- abilities, held items, weather, screens, Safeguard, and Spikes
- disabled, exhausted, trapped, fainted, or otherwise unavailable actions

The deployed network is **116 -> 96 -> 9** with a ReLU hidden layer. Its nine outputs represent four move slots and five possible switch targets. Inference uses deterministic integer arithmetic suitable for the ARM7TDMI.

## Repository contents

- `src/battle_ai_policy.c` - ROM-side feature extraction and inference
- `include/battle_ai_policy.h` - policy integration interface
- `src/data/battle_ai_policy_weights.h` - generated deployed weights compiled by the ROM
- `models/firered116_v1.npz` - matching pretrained model archive
- `tools/ai/` - simulator, data generation, training, export, differential tests, and benchmarks
- `notebooks/pokefirered_ai_training.ipynb` - remote training notebook

The model archive and generated C weight header are both included, so cloning this repository is enough to build the deployed policy or inspect and re-export it. Generated datasets are intentionally omitted because they are large and can be reproduced by the included pipeline.

## Building

Follow [INSTALL.md](INSTALL.md) to install the pokefirered build dependencies, then run:

```sh
make
```

This produces `pokefirered.gba` with the neural trainer AI already integrated. The clean English base ROM expected by upstream pokefirered has SHA-1:

```text
41cb23d8dccc8ebd7c649cd8fbb58eeace6e2fdc
```

No commercial ROM is included in this repository.

## Using the pretrained model

The checked-in weight header already matches the pretrained archive. To validate the model contract and regenerate the header:

```sh
python3 -m pip install -r requirements.txt
python3 tools/ai/nn_export_g3.py models/firered116_v1.npz
make
```

The exporter rejects a model with the wrong topology or feature schema rather than silently producing an incompatible ROM.

## Training

Create an environment and install the Python dependency:

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Run the complete generation, annotation, training, export, differential-test, and benchmark pipeline with:

```sh
python3 tools/ai/run_all_g3.py --out out
```

Dataset generation is CPU-intensive. See [REMOTE_TRAINING.md](REMOTE_TRAINING.md) and the detailed [AI documentation](tools/ai/README.md) before starting a large run.

## Verification

Fast mechanics and integration checks:

```sh
python3 tools/ai/gen3_smoke.py
python3 tools/ai/gen3_damage_test.py
```

Given a generated annotated dataset, verify that the floating-point model, Python fixed-point implementation, and actual C inference kernel select the same actions:

```sh
python3 tools/ai/nn_policy_difftest_g3.py \
  models/firered116_v1.npz out/nn_dataset.npz \
  --weights src/data/battle_ai_policy_weights.h
```

Benchmark the deployed fixed-point policy on deterministic battles:

```sh
python3 tools/ai/nn_benchmark_g3.py models/firered116_v1.npz \
  --battles 400 --float-too
```

The deployed model was selected against a fixed 400-battle pool in which a strong scripted player defeats the AI most of the time; the reported figures are the AI's win rate as the trainer side. On that pool it reaches 0.095 overall and 0.220 against boss teams, compared with 0.077 and 0.163 for FireRed's original battle scripts.

## Creating a patch

Build an unmodified pokefirered ROM and this modified ROM from compatible source trees, then run:

```sh
python3 tools/ai/make_ips_g3.py clean.gba pokefirered.gba PokAImon_Fire_Red.ips
```

The patch tool applies its output back to the clean ROM and verifies byte-for-byte equality. ROM images and generated patches are ignored by Git.

## Credits and legal

PokAImon Fire Red is based on the [pret pokefirered decompilation](https://github.com/pret/pokefirered). The original project overview is preserved in [UPSTREAM_README.md](UPSTREAM_README.md).

Pokémon and all associated names and assets are trademarks and copyrights of their respective owners. This is a noncommercial fan project. No commercial ROM is included.

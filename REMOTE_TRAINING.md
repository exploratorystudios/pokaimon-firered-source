# Remote training

The full playthrough generator is CPU-bound. A single playthrough is sequential because the player's party and progression carry forward; parallelism comes from running several complete playthroughs.

## Create a training bundle

From the repository root:

```sh
python3 tools/ai/build_training_bundle_g3.py \
  --out pokefirered_ai_remote.tar.gz
```

The bundle contains the training code, notebook, and source tables parsed by the simulator. It excludes ROMs, build products, graphics, audio, and prior results.

## Train

On the remote machine:

```sh
tar -xzf pokefirered_ai_remote.tar.gz
cd pokefirered
python3 -m pip install numpy
python3 tools/ai/run_all_g3.py --out out --runs 40 --iters 800
```

Use `python3 tools/ai/gen3_cpu.py` to see the usable CPU count. For efficient generation, choose a `--runs` value that is a whole multiple of that count.

Before a large job, trace one run and inspect the level curve:

```sh
python3 tools/ai/nn_playthrough_g3.py --runs 1 --iters 40 --trace \
  --out out/trace_raw.npz
```

## Bring artifacts back

At minimum, retain:

- `out/nn_model.npz`
- `out/nn_dataset.npz`
- `out/benchmark.json`
- `out/benchmark_bosses.json`
- `out/results.json`

Back in a complete ROM repository, export and verify the model before shipping:

```sh
python3 tools/ai/nn_export_g3.py out/nn_model.npz
python3 tools/ai/nn_policy_difftest_g3.py \
  out/nn_model.npz out/nn_dataset.npz \
  --weights src/data/battle_ai_policy_weights.h
make
```

See `tools/ai/README.md` for the simulator contract, feature schema, benchmark interpretation, and known modeling limits.

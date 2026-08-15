# Pretrained model

`firered116_v1.npz` is the pretrained model deployed by this repository.

- schema: `firered116_v1`
- topology: 116 -> 96 -> 9, ReLU hidden layer
- input representation: Q8, clamped to 384
- weights: signed int16
- outputs: four move slots plus five switch slots
- teacher agreement on held-out states: 99.0%
- SHA-256: `f254bce33f0fcbde9153f018a3ab8a9ebbacbeaddf868fb3c2a1651d450deb24`

The ROM does not load the NPZ file at runtime. It compiles the generated values in `src/data/battle_ai_policy_weights.h`. Regenerate that header with:

```sh
python3 tools/ai/nn_export_g3.py models/firered116_v1.npz
```

The generated header in this repository has SHA-256 `74136a406f6d6e77f5555e3065581eba34a530b393d06f9cc6b7ff4e2aab89c3`.

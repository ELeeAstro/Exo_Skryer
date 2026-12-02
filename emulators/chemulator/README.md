# Chemulator (vendored)

Inference part of [Chemulator](https://gitlab.com/enasedkin/chemulator), a neural-network
emulator of FastChem 4.0.4 equilibrium chemistry with local condensation, used by
`physics.vert_chem: chemulator`. It is bundled so that the scheme works on every machine and
backend with no extra installation.

- Upstream: version 1.0.1, commit `153a4a0` (2026-11-20)
- Authors: Sam de Regt, Neale Gibson, Viktoria Kecskeméthy, Evert Nasedkin, Tomasz Różański, Yinan Zhao
- Licence: MIT (`LICENSE`, kept with the code as the licence requires)
- Cite: doi:10.5281/zenodo.24343471

## Files

| File | Upstream | Changes |
|---|---|---|
| `model.py` | `src/chemulator/model.py` | layer padding (below); `init_weights` and `save_model` removed (training only) |
| `emulator.py` | `src/chemulator/emulator.py` | default model looked up in this package; cache keyed on the padding |
| `models/default.npz` | `src/chemulator/models/default.npz` | none (md5 `1b38675c2b1335e0cfb2d17f2de70f9e`) |

Training, dataset generation and the command-line tool (`training.py`, `soap.py`, `dataset.py`,
`cli.py`, which need optax and pyfastchem) are not included; use the upstream package for those.

## Layer padding

On AMD MI300A GPUs (ROCm), XLA's GPU compiler hangs or segfaults while compiling float32 matrix
products of awkward sizes. Chemulator's first layer takes 11 inputs and its last gives 41 outputs,
so a retrieval never got past compilation. When a model loads, the first layer's inputs are
zero-padded to 16 and the last layer's outputs to 48. The extra inputs are always zero and the
extra outputs are dropped, so the results are unchanged on every backend. Set `model.PAD_MULTIPLE = 0` before loading a model to
turn the padding off.

## Updating from upstream

`python emulators/sync_chemulator.py /path/to/chemulator/checkout` compares a checkout with this
copy and lists what changed. Apply the changes by hand, keep the padding, update the commit and
md5 above and in `__init__.py`, and rerun the tests.

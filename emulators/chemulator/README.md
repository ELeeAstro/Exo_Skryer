# Chemulator

A copy of [Chemulator](https://gitlab.com/enasedkin/chemulator), a neural network emulator of FastChem 4.0.4 equilibrium chemistry with local condensation. It is used by `physics.vert_chem: chemulator`. Only the parts to run the emulator are included, use the original to train a model.

- Version 1.0.1, commit `153a4a0`
- Authors: Sam de Regt, Neale Gibson, Viktoria Kecskeméthy, Evert Nasedkin, Tomasz Różański, Yinan Zhao
- Licence: MIT, see [LICENSE](LICENSE)
- Cite: [doi:10.5281/zenodo.24343471](https://doi.org/10.5281/zenodo.24343471)

## Files

| File | Original | Changes |
|---|---|---|
| `model.py` | `src/chemulator/model.py` | padding of the layers, see below. Without the training functions |
| `emulator.py` | `src/chemulator/emulator.py` | finds the model in this package, the cache depends on the padding |
| `models/default.npz` | `src/chemulator/models/default.npz` | none, md5 `1b38675c2b1335e0cfb2d17f2de70f9e` |
| `chem_chemulator.py` | | the chemistry function for Exo Skryer |

## Padding

The compiler for AMD MI300A GPUs hangs or crashes for float32 matrix products of some sizes. The 11 inputs are padded with zeros to 16, and the 41 outputs to 48. The extra outputs are not used, so the results are the same. Set `model.PAD_MULTIPLE = 0` before loading a model to turn it off.

## Update

```
python emulators/sync_chemulator.py /path/to/chemulator
```

lists the differences to a copy of the original. Make the changes by hand, keep the padding, and update the commit and md5 here and in `__init__.py`.

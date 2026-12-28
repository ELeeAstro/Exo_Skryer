# Exo Skryer

Exo Skryer is a JAX accelerated retrieval code for exoplanet and brown dwarf atmospheres. It fits transmission and emission spectra with opacity sampling or correlated-k opacities, on CPUs and on NVIDIA and AMD GPUs.

The code is under active development, expect frequent bug fixes, improvements and updates.

- [Documentation](https://exo-skryer.readthedocs.io/en/latest/), with installation, a first model and all configuration options
- [Opacity data](https://drive.google.com/drive/folders/1qmTAwizPOZATYvrOeXSDHTKKhxpi-LKA?usp=drive_link): correlated-k, opacity sampling, CIA and chemical equilibrium tables
- [Configuration web app](https://exoskryer.streamlit.app/), makes a first YAML file

[AGENTS.md](AGENTS.md) is a guide for LLM coding agents, with the units, theory, numerics, coding style and known problems in one place.

## Schemes

Everything is chosen in one YAML file per retrieval.

| Part | YAML option | Schemes |
|---|---|---|
| Geometry | `physics.rt_scheme` | `transit_1d`, `transit_1_5d` (evening and morning limbs), `transit_1_5d_map`, `transit_2d`, `transit_3d`, `emission_1d`, `emission_1_5d` (two columns) |
| T-p profile | `physics.vert_Tp` | `isothermal`, `barstow`, `strat_rcb`, `milne`, `modified_milne`, `guillot`, `modified_guillot`, `line`, `picket_fence`, `mands`, `file` |
| Chemistry | `physics.vert_chem` | `constant_vmr`, `constant_vmr_clr`, `fastchem_grid_jax`, `chemulator`, `rate_ce`, `easychem_jax`, `atmodeller`, `quench_approx`, `file` |
| Cloud profile | `physics.vert_cloud` | `none`, `constant`, `slab`, `f_sed`, `f_sed_beta`, `file` |
| Cloud opacity | `physics.opac_cloud` | grey, deck and haze, `f18`, `f18_skew`, `direct_nk`, `nk_f18_blend`, `madt_rayleigh`, `lxmie`, `optics_grid`, `file` |
| Line opacity | `physics.opac_line` | `os` (opacity sampling), `ck` (correlated-k, mixed with `RORR`, `PRAS` or `TRANS`) |
| Emission solver | `physics.em_scheme` | `eaa`, `toon89`, `dda`, `sh4`, `adding_doubling` |
| Sampler | `sampling.engine` | `dynesty`, `nautilus`, `pymultinest`, `ultranest`, `jaxns`, `blackjax_ns`, `nessai`, `blackjax_smc`, `pocomc`, `nuts` |

Choosing a scheme:

- first retrieval: `transit_1d` or `emission_1d` with correlated-k tables and `nautilus` or `dynesty`
- separate evening and morning limb spectra: `transit_1_5d`
- emission: `dda`, with `adding_doubling` as a check for scattering clouds. `eaa` only for weak or no scattering
- chemical equilibrium: `fastchem_grid_jax` with a grid, or `chemulator`, which needs no other files

Recommended settings, to set in the YAML file as they are not all the default of the code:

| Option | Transmission | Emission |
|---|---|---|
| `physics.rt_precision` | `float64` | `float64` |
| `physics.em_scheme` | - | `dda` |
| `opac.ck_mix`, for correlated-k | `TRANS` | `RORR` or `PRAS`, as `TRANS` is only for transmission |

## Requirements

- Python 3.14
- Linux or macOS. GPUs need Linux with an NVIDIA driver (CUDA 13) or ROCm 10.2
- opacity tables, which are not in the repository (link above)

## Installation

With [pixi](https://pixi.sh):

```
git clone https://github.com/ELeeAstro/Exo_Skryer.git
cd Exo_Skryer
pixi install
```

Add `-e cuda` or `-e rocm` for a GPU. Conda, pip and more on GPUs are in the [installation guide](docs/exo_skryer/install.rst).

## Running

Put the opacity tables in `opac_data/`, check the paths in the YAML file, then

```
pixi run retrieval experiments/HD209_Barstow_2020_trans_setup/retrieval_config.yaml
```

- Paths in the YAML file are relative to the file.
- `retrieval_config.yaml` writes its output next to the file, `retrieval_<name>.yaml` writes to the folder `<name>/`.
- The posterior is saved as `posterior.nc` (ArviZ) and the evidence as `evidence.json`.
- The scripts in each `experiments/` folder plot the posterior, the best fit spectrum and the T-p profile.
- For one spectrum without a retrieval see `experiments/forward_model_trans` and `experiments/forward_model_em`.

## Directories

| Directory | Content |
|---|---|
| `exo_skryer/` | the code |
| `emulators/` | Chemulator, an emulator of FastChem |
| `experiments/` | example setups |
| `obs_data/`, `telescope_data/` | observed spectra and filter curves |
| `opac_data/` | opacity tables, and the tools to make them |
| `nk_data/`, `NASA9/`, `FastChem/` | refractive indices, thermochemical data, tool for the FastChem grids |
| `web_interface/` | the configuration web app |
| `docs/` | the documentation |

## Caveats

- Reflected light (`albedo_1d`) and refraction are not available yet.
- The chemistry options are gas phase only, apart from Chemulator and FastChem grids made with condensation.
- [M/H] and C/O have two conventions, see `physics.co_convention` in the documentation before comparing with other codes.
- The other known limits are listed in [AGENTS.md](AGENTS.md).

Contact Elspeth if something is broken, or if you need a feature.

## Licence

AGPL-3.0, see [LICENSE](LICENSE). Chemulator in `emulators/chemulator` has an MIT licence.

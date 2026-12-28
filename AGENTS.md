# AGENTS.md: guide to Exo Skryer for LLMs

Read this before running or changing the code. [README.md](README.md) covers the schemes, installation and running, and [docs/exo_skryer](docs/exo_skryer) every YAML option and parameter. Where a document and the source disagree, the source is right: say so and fix the document.

## 1. What the code does

Exo Skryer retrieves atmospheric properties of exoplanets and brown dwarfs from transmission and emission spectra. A YAML file sets the data, the physics, the priors and the sampler. The forward model is one JAX function of the parameters, compiled once, and used by all samplers.

| File in `exo_skryer/` | Content |
|---|---|
| `run_retrieval.py` | entry point: reads the YAML and data, loads the opacities, builds the forward model, runs the sampler, saves the output |
| `read_yaml.py`, `read_obs.py`, `read_stellar.py`, `profile_io.py` | input files |
| `kernel_registry.py` | names of all schemes, and the function, opacity tables and setup each one needs |
| `build_common.py` | reads the scheme options, checks parameters, makes the atmosphere and opacity functions |
| `build_model.py`, `build_model_trans.py`, `build_model_em.py` | forward models. `build_model_alb.py` is a stub |
| `build_opacities.py`, `registry_*.py` | wavelength grid, opacity tables, bandpasses |
| `build_chem.py`, `chem_*.py` | setup of the chemistry and the equilibrium solvers |
| `vert_Tp.py`, `vert_alt.py`, `vert_chem.py`, `vert_mu.py`, `vert_cloud.py` | vertical structure |
| `opacity_*.py`, `ck_mix_*.py`, `mie_schemes.py`, `lxmie_mod.py` | opacities, correlated-k mixing, Mie theory |
| `RT_trans_geometry.py`, `RT_trans_core_*.py` | transmission: ray paths and transit depth |
| `trans_scheme_limb.py`, `trans_scheme_field.py`, `trans_schemes.py`, `shallow_water.py` | columns of the 1D to 3D transmission geometries, temperature fields |
| `RT_em_core_*.py`, `RT_em_solvers.py` | emission: optical depths and the five solvers |
| `instru_convolve.py` | model spectrum to the data bins |
| `likelihood.py`, `likelihood_marginalise.py`, `retrieval_target.py`, `evidence_post.py` | likelihood, integrated-out noise and offsets, output after sampling |
| `sampler_*.py` | one driver for each sampler |

Outside the package: `emulators/chemulator` is a copy of Chemulator, see its README before changing it. `web_interface/app.py` writes YAML files. The setups in `experiments/` each have their own copies of the plotting scripts.

## 2. Run

From the repository root:

```
pixi run retrieval experiments/<setup>/retrieval_config.yaml
pixi run python -m pytest
pixi run -e docs docs
cd experiments/forward_model_em && pixi run python run_forward_model.py --config forward_config.yaml
```

- Add `-e cuda` or `-e rocm` for a GPU. `pixi run devices` shows what JAX sees.
- The opacity tables are not in the repository. Check that the paths in the YAML exist before a run.
- Paths are relative to the YAML file. `retrieval_<name>.yaml` writes to `<name>/`, `retrieval_config.yaml` next to itself.
- **A run with `resume: true` continues from the checkpoint in the output folder**, also if the YAML has changed. Use a new name for a new setup. Do not delete checkpoints without asking.
- `jax_enable_x64` must be set before any array is made. `run_retrieval.py` does this, your own scripts must do it themselves.
- Retrievals can take hours to days. Do not start one without asking.

## 3. Variables and units

cgs inside the code. Layer arrays go from the bottom (index 0) to the top. Opacity arrays are (nlay, nwl), or (nlay, nwl, ng) for correlated-k.

| Name | Meaning |
|---|---|
| `p_lev`, `p_lay` | pressure at levels and layers [dyne cm-2] |
| `T_lev`, `T_lay` | temperature [K] |
| `z_lev`, `z_lay`, `dz` | altitude above `R0` and layer thickness [cm] |
| `mu_lay`, `rho_lay`, `nd_lay` | mean molecular weight [g mol-1], density [g cm-3], number density [cm-3] |
| `vmr_lay` | dictionary of volume mixing ratios |
| `q_c_lay` | condensate mass mixing ratio [g g-1] |
| `cloud_cover_lay` | fraction of each layer with cloud |
| `wl` | wavelength [um] |
| line and Rayleigh tables | cross section [cm2 molecule-1] |
| CIA tables | cross section [cm5 molecule-2] |
| `k_ext`, `kappa` | opacity [cm2 g-1 of atmosphere] |
| `ssa`, `g` | single scattering albedo, asymmetry parameter |
| `R0`, `R_s` | planet reference radius and stellar radius [cm] |

The YAML parameters have other units:

| Parameter | Unit |
|---|---|
| `p_bot`, `p_top` | bar |
| `log_10_p_*`, `log_10_dp_slab` | log10 bar |
| `R_p`, `M_p` | R_jup, M_jup |
| `R_s`, `D` | R_sun, pc |
| `log_10_g`, `log_10_k_ir`, `log_10_Kzz` | log10 of cgs |
| `log_10_cld_r`, `log_10_cld_r_eff` | log10 um |
| `cld_rho` | g cm-3 |
| `offset_<group>` | ppm |
| `c` | log10 of the added error, in the units of the data |

- `dwl` in the data files is the **half** width of the bin.
- `transit_1_5d` limb spectra are half-annulus depths, 0.5 (R_limb/R_s)^2.
- Models with several columns use tagged names: `_joint` for all columns, `_east` and `_west` (evening and morning), `_day` and `_night`, or `_c1` and `_c2`. `delta_<name>_<tag>` is an offset from the other column.

## 4. Theory

**Hydrostatic equilibrium**, with constant T and mu in each layer and gravity falling as r^-2:

```
1/r_(i+1) = 1/r_i - kb T_i / (mu_i amu g_ref R_ref^2) ln(p_i/p_(i+1))
```

`R_p` and `log_10_g` are at the bottom of the grid (`hypsometric`, `variable_g`) or at `log_10_p_ref` (`p_ref`).

**Transmission**: rays at the layer midpoints, with path length P of ray i in layer l divided by the layer thickness:

```
tau_i = sum_l P_il dtau_l
depth = [ R_bot^2 + sum_i 2 b_i db_i (1 - exp(-tau_i)) ] / R_s^2
```

- The atmosphere below the grid is opaque.
- With several columns, each ray crosses the columns along its path (TRIDENT geometry, MacDonald & Lewis 2022). The columns share a radius at `p_ref`.

**Emission**: thermal emission with scattering, for plane-parallel columns.

| Solver | Method |
|---|---|
| `eaa` | extended absorption approximation |
| `toon89` | two-stream with source function (Toon et al. 1989) |
| `dda` | four-stream discrete ordinates, adding |
| `sh4` | four-stream spherical harmonics (Rooney et al. 2024) |
| `adding_doubling` | adding-doubling, 8 streams |

- The lower boundary reflects and emits the internal flux, so the net flux there is pi B(`T_int`). It only matters where the column is not opaque at `p_bot`.
- `emission_mode: planet` gives F_p/F_s (R_p/R_s)^2, `brown_dwarf` gives F (R_p/D)^2.

**Chemistry**: `M_to_H` is [M/H] in dex, relative to Amarsi & Grevesse (2026). `physics.co_convention` sets the meaning of C/O:

| Convention | O | C | Used by |
|---|---|---|---|
| `o_fixed` (default) | O_sun 10^[M/H] | C/O times O | FastChem `MH_CO` grids, `rate_ce`, `easychem_jax`, `atmodeller` |
| `co_total` | (C + O)/(1 + C/O) | the rest of C + O | Chemulator, FastChem `MH_COtot` grids |

**Clouds**: `vert_cloud` gives q_c, `opac_cloud` turns it into opacity. The grey, deck and haze schemes do not need particle properties. Slab and base edges fill part of a layer, so that the spectrum changes smoothly with the cloud pressure.

**Likelihood**: Gaussian. `c` and the offsets can be sampled, or integrated out with `marginalise: true` and drawn again after sampling. Both give the same evidence.

## 5. Numerics

| Item | Setting |
|---|---|
| Layers | 99, uniform in log p |
| Opacity interpolation | PCHIP in log T (`opac.T_interp`), linear in log p |
| Correlated-k mixing | `RORR` (Amundsen et al. 2017), `PRAS`, or `TRANS` for transmission only |
| Precision, transmission | float32 for opacities and optical depths, `physics.rt_precision` |
| Precision, emission | float64, float32 is optional for `eaa`, `dda` and `sh4` |
| Always float64 | hydrostatics, ray geometry, chemistry, `RORR` and `PRAS` mixing, area sums, likelihood |
| Largest `ssa` in emission | 0.99 |

Rules:

1. **Pure functions only in the forward model.** Kernels take arrays and dictionaries and return arrays. No Python `if` on a traced value.
2. **Tables go in through `opac`**, not as constants in a function. Constants are copied into the compiled program.
3. **Keep the model smooth.** Cloud edges, table interpolation and T-p joins must be continuous in the parameters. Steps stall the nested samplers and break the gradients.
4. **Protect divisions and square roots for the gradient too.** `jnp.where` after a bad division still gives NaN gradients. Use the safe value inside.
5. **Watch the float32 range.** CIA cross sections (about 1e-46) underflow and R^2 in cgs is close to the overflow. Multiply the factors in float64 first.
6. **Avoid differences of large optical depths in float32.** Use `expm1` and scaled forms.
7. **Fixed iteration counts, or `lax` loops with a maximum.** A layer without a solution returns NaN, and the likelihood rejects the point.
8. **Do not change the vmap batch sizes to get other results.** `batch_size` only sets the memory and speed.
9. Changing a scheme name, `nlay` or a table compiles again. Changing a parameter value must not.

## 6. Coding style

Follow the code that is already there.

- Short comments that label the next step, with units and the reference where useful:

```python
# Particles per gram of atmosphere
n_per_gram = (3.0 * q_c) / (4.0 * jnp.pi * rho_d * r_cm**3)

R_sun = 6.957e10  # [cm]
```

- One line docstring for a module or function, with a numpydoc `Parameters` list where the inputs need units. The API pages are made from them.
- No banners (`# ====`, `# ----`).
- Do not put explanations, derivations, test results, timings, dates or the history of a change in the source, configs or docs.
- Leave the author's own notes as they are. Keep commented-out options in the YAML files.
- Lines up to 120 characters. British spelling.
- No one-off helper routines or extra layers of abstraction.
- Use the parameter names that exist. Compare with the neighbouring scheme before adding one.
- Every physical constant and fit needs a source. Do not add values from memory: ask, or give the reference.

## 7. How to change the code

1. Say what you plan to change and why, with the equation. **Physics changes need approval from the user first.**
2. Save spectra from the old code for a 1D transmission, a 1D emission and any other geometry it touches.
3. Make the change and compare. Report what changed in numbers [ppm or relative], including what got worse.
4. Check the gradient against central differences if the change is in the forward model.
5. Update the docs, the web app and this file if an option, parameter or limit changed.
6. Commit only when asked. Do not push unless asked.

To add a scheme:

1. Write the function with the signature of its kind, listed at the top of `kernel_registry.py`.
2. Register it there with `register(kind, name, fn, cache=..., setup=..., aliases=...)`. The opacity tables it reads go in `cache`, the setup functions in `setup`.
3. Add its required parameters to `validate_model` in `build_common.py`.
4. Add it to `docs/exo_skryer`, and to `web_interface/app.py`.

For a test, `physics.vert_Tp: mypackage.module:function` works without registering. This is the same for every kind.

To add an emission solver, add it to `RT_em_solvers.py` and `get_emission_solver`. To add a sampler, copy the closest `sampler_*.py` and add it to `run_retrieval.py`.

### Tests

There are no unit tests. `pytest` only collects the docstrings and docs.

| Check | Expect |
|---|---|
| Change meant to have no effect | identical spectra |
| float32 against float64 spectra | far below the errors of the data |
| `transit_1_5d` with equal limbs | sum of the limbs equal to `transit_1d` |
| `emission_1_5d` with equal columns | equal to `emission_1d` |
| No scattering | all emission solvers agree |
| Scattering cloud | `dda` and `sh4` close to `adding_doubling`, `eaa` less accurate |
| `jax.grad` or `jax.jvp` against central differences | agree, no NaN |
| Offset or `c` integrated out against sampled | same evidence within its error |

## 8. Known limits and open problems

Tell the user if their question depends on one of these.

| Where | Problem |
|---|---|
| Emission with `f_cloud` in float32 | the clear column is found by subtracting the cloud from the total opacity. The flux is wrong by up to 16% in a test with a thick cloud. float64 is correct |
| `mands` | slopes are per dex, so `a1` and `a2` are those of Madhusudhan & Seager (2009) divided by ln 10 |
| `delta` parameters without `init` | the NUTS drivers stop with an error, also if `value` is given |
| Priors | `log_uniform` is not available for `dynesty`, `pymultinest`, `ultranest`, `jaxns` and `blackjax_ns`. `beta` and `gamma` only for `blackjax_ns` |
| `opac.ray: none`, `opac.cia: none` | lower case `none` stops with an error, use `null` or `None` |
| `quench_approx` | the metallicity factor of the CO/CH4 and HCN timescales is fixed at 3, not `M_to_H`. Species without a timescale are not quenched, with no warning |
| `easychem_jax` | `relax_limit` and `prefer_chord` are read but not used |
| FastChem grids | `.npz` grids have no record of their C/O convention and are taken as `o_fixed` |
| CIA and H- | zero below the lowest temperature of the table, held at the edge above the highest |
| H- bound-free | no stimulated emission |
| Correlated-k with a Gaussian response | the tables are cut at the bin edges, so the wings of the response are lost at the ends and at gaps |
| Gaussian and filter responses | normalised with Simpson's rule but summed with the trapezium rule. 3% for 6 model points in the window, negligible for 20 |
| Rayleigh scattering | no H2O |
| `direct_nk` | single particle size only |
| `eaa` | gradients are not finite for `ssa` = 1, hence the limit of 0.99 |
| `dynesty` with `dynamic: true` | `maxiter` and `maxcall` are not used |
| `blackjax_ns` | the default `dlogz_stop` of 0 runs far too long, set it |
| `adding_doubling` | uses a deprecated JAX function (`jax.experimental.shard_map`) |
| Refraction, reflected light | not connected to the forward model |
| Emission in float32 | not tested on a GPU or in a retrieval |
| Chemistry caches | FastChem and easychem setup is repeated when a model is built again, as the cache key is overwritten. Speed only |
| Web app | no 2D, 3D or `emission_1_5d`, no `file` or `optics_grid` schemes, no emission precision |

None of these are decided: do not fix them as part of another change.

## 9. Working with the user

- The user is the scientist and makes the physics decisions. Give a recommendation with the reason and the size of the effect.
- Separate what was measured in a run, what was derived, and what is a guess.
- Do not invent references, constants or test results. If a run failed or was not done, say so.
- Do not read the plots to check them. Use numbers, the user judges the figures.
- Keep answers short and in plain language, with units.

# Mie optics grids

Makes the cloud optics tables for `physics.opac_cloud: optics_grid`, with LX-MIE (Kitzmann & Heng 2018) and the refractive indices in `nk_data/`. The optical properties are averaged over a log-normal size distribution.

| Script | Use |
|---|---|
| `make_grids.sh` | makes all grids in `grids.txt`, and writes them to `opac_data/cld/` |
| `gen_lxmie_optics_grid.py` | makes one grid |
| `check_grids.py` | checks the shapes and values of the grids |

## Running

The scripts need the Python version of [LX-MIE](https://github.com/NewStrangeWorlds/LX-MIE). It must use the same OpenMP library as numpy, otherwise Python stops with `OMP: Error #15`. With the pixi environment on macOS:

```
git clone https://github.com/NewStrangeWorlds/LX-MIE.git ~/LX-MIE && cd ~/LX-MIE
P=<Exo_Skryer>/.pixi/envs/default
$P/bin/python -m venv --system-site-packages .venv
CMAKE_ARGS="-DOpenMP_CXX_FLAGS=-Xpreprocessor;-fopenmp;-I$P/include -DOpenMP_CXX_LIB_NAMES=omp -DOpenMP_omp_LIBRARY=$P/lib/libomp.dylib" \
  .venv/bin/pip install .
```

On Linux with GCC, `.venv/bin/pip install .` is enough. Then

```
cd opac_data/Mie_grid
PYTHON=~/LX-MIE/.venv/bin/python bash make_grids.sh               # all grids, skips those that exist
PYTHON=~/LX-MIE/.venv/bin/python bash make_grids.sh KCl --force   # make one again
~/LX-MIE/.venv/bin/python gen_lxmie_optics_grid.py --nk KCl --check   # compare with finer settings
```

## Grid

| Axis | Range | Points |
|---|---|---|
| median radius r_g | 0.001 to 100 um, uniform in log | 76 |
| width sigma_g | 1 (single size) to 3.0 | 36 |
| wavelength | 0.2 to 100 um, uniform in log | 500 |

| Dataset | Unit | Shape |
|---|---|---|
| `c_ext_cm2`, `c_sca_cm2`, `c_abs_cm2` | cm2 per particle | (r_g, sigma_g, wavelength) |
| `single_scattering_albedo`, `asymmetry_parameter` | | (r_g, sigma_g, wavelength) |
| `mean_particle_volume_cm3`, `mean_geometric_cross_section_cm2`, `r_eff_micron`, `computed` | cm3, cm2, um | (r_g, sigma_g) |
| `n_real`, `n_imag` | | (wavelength) |

The cross sections are divided by the mean particle volume in the retrieval, so the bulk density `cld_rho` is a parameter.

## Method

- Size distribution: n(r) ~ 1/r exp(-ln^2(r/r_g) / (2 ln^2 sigma_g)), integrated with the trapezium rule in ln r. The upper limit includes the r^6 (Rayleigh scattering) part of broad distributions.
- n and k are interpolated in log-log. Below the range of the data they are constant. Above it, n is constant and k falls as 1 / wavelength, or follows a power law for conducting species (flag in the first line of the `nk_data` file).
- `--reachable-only` only computes cells with an effective radius up to 100 um and scales the others with their area, `computed` marks them.

# Mie optics grids

`gen_lxmie_optics_grid.py` makes the size-distribution-averaged cloud optics grids read by
`physics.opac_cloud: optics_grid` (`exo_skryer.registry_cloud.read_cloud_optics_grid`), from the
n,k tables in the repository's `nk_data/` and the LX-MIE Mie code (Kitzmann & Heng 2018).
`make_grids.sh` remakes every grid listed in `grids.txt` into `opac_data/cld/`.

## Grid

| axis | range | points |
|---|---|---|
| median radius r_g | 0.001 - 100 um, log-spaced (15 per decade) | 76 |
| log-normal width sigma_g | 1 (single size), 1.001, ..., 2.0 (as before), 2.1 - 2.5 | 31 |
| wavelength | 0.2 - 100 um, log-spaced | 500 |

Datasets: `c_ext_cm2`, `c_sca_cm2`, `c_abs_cm2`, `single_scattering_albedo`, `asymmetry_parameter`
(nr, ns, nwl); `mean_particle_volume_cm3`, `mean_geometric_cross_section_cm2`, `r_eff_micron`, `computed`
(nr, ns); `n_real`, `n_imag` (nwl); the axes. Cross sections are per particle, averaged over
n(r) ~ 1/r exp(-ln^2(r/r_g) / (2 ln^2 sigma_g)); the retrieval divides by the mean particle volume, so the
bulk density `cld_rho` stays a parameter. Every cell is computed (`--reachable-only` computes only the cells
reachable with r_eff <= 100 um and fills the rest by geometric-limit scaling, flagged in `computed`).

## Method

- **n, k** are interpolated and extrapolated to the grid wavelengths as gCMCRT does
  (`cloud_tables_interp.f90`): log-log inside the data; below it the first values; above it, n held and
  k * wl_max / wl for non-conducting species, ln-ln extrapolation from 0.7 wl_max for conducting ones (flag on
  the first line of each `nk_data` file). Repeated wavelengths (KCl at 0.108-0.116 um) are averaged.
- **Size integration** is the trapezium rule on a uniform ln r grid with the log-normal (Gaussian) weight,
  the rule of gCMCRT and LX-MIE. With u = ln(r/r_g)/ln(sigma_g), u runs from -5 to
  min(6 s + 5, max(2 s + 5, u(x = 100))), s = ln sigma_g: 5 widths past the r^2 (geometric) peak, and past the
  r^6 (Rayleigh scattering) peak only while the particles are smaller than x = 100. gCMCRT's fixed |z| <= 5
  misses half of the r^6 tail at sigma_g = 3; LX-MIE's default limit reaches metre-sized particles there.
- Broad distributions share one ln r grid (spacing 0.005) of single-particle Mie efficiencies; narrow ones
  (sigma_g up to ~1.2) use their own radii (spacing 0.001 in ln r) so that resonances are resolved.
- `--check` compares the defaults with wider limits and half the spacing on a few cells: changes are
  1e-4 - 1e-3 (Mie-ripple sampling noise, as LX-MIE's own size averages).

## Running

LX-MIE (https://github.com/NewStrangeWorlds/LX-MIE) Python bindings, built with OpenMP against the **same**
OpenMP runtime as numpy (two runtimes in one process abort with "OMP: Error #15"). With the pixi env:

```bash
git clone https://github.com/NewStrangeWorlds/LX-MIE.git ~/LX-MIE && cd ~/LX-MIE
P=<Exo_Skryer>/.pixi/envs/default          # provides python 3.14, numpy, zarr, omp.h, libomp
$P/bin/python -m venv --system-site-packages .venv
CMAKE_ARGS="-DOpenMP_CXX_FLAGS=-Xpreprocessor;-fopenmp;-I$P/include -DOpenMP_CXX_LIB_NAMES=omp -DOpenMP_omp_LIBRARY=$P/lib/libomp.dylib" \
  .venv/bin/pip install .
```

(macOS shown; on Linux with GCC a plain `.venv/bin/pip install .` uses libgomp.) Then

```bash
cd opac_data/Mie_grid
PYTHON=~/LX-MIE/.venv/bin/python bash make_grids.sh          # all grids in grids.txt (skips existing)
PYTHON=~/LX-MIE/.venv/bin/python bash make_grids.sh KCl --force
~/LX-MIE/.venv/bin/python gen_lxmie_optics_grid.py --nk KCl --check
```

About 10 minutes per grid on 12 cores (Apple M4), ~45 MB each.

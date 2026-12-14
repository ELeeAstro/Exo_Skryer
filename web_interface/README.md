# Exo_Skryer Web Interface

A Streamlit-based web interface for generating retrieval configuration YAML files.

## Installation

```bash
cd web_interface
pip install -r requirements.txt
```

## Running the Interface

```bash
streamlit run app.py
```

This will open a browser window at `http://localhost:8501`.

## Features

- **Data Configuration**: Set paths to observation files (whole terminator or east/west limbs, with an optional limb covariance `obs_cov`), stellar spectra, and thermodynamic databases
- **Physics Configuration**: Configure radiative transfer scheme (emission: eaa, toon89, dda, sh4, adding-doubling), T-P profiles (with the parameters each needs), opacity sources, and cloud models
- **Chemistry Backend**: Settings for FastChem grids, Chemulator (bundled emulator), easyCHEM, quench chemistry and atmodeller
- **Opacity Configuration**: Add line species, Rayleigh scatterers, CIA pairs with custom paths
- **Parameters**: Add retrieval parameters with priors (uniform/delta), transforms, and bounds; helpers for chemistry, cloud schemes, and the jitter `c` and instrument offsets, either sampled or integrated out (`marginalise`)
- **Sampling**: Configure sampling engines (JAXNS, Dynesty, BlackJAX NS, BlackJAX SMC, NUTS, UltraNest, Nautilus, PyMultiNest, nessai, pocoMC)
- **Runtime**: Set compute platform (`cpu` default, `cuda`, `rocm`), threads and GPU memory (`preallocate`, `mem_fraction`)
- **Export**: Preview and download the generated YAML configuration file

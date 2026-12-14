import os as _os

# No GPU preallocation by default; set on import, before any module initialises the JAX backend
# Precedence: user-exported XLA_PYTHON_CLIENT_PREALLOCATE > runtime.preallocate > false
PREALLOCATE_ENV_FROM_USER = "XLA_PYTHON_CLIENT_PREALLOCATE" in _os.environ
_os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

try:
    from .version import version as __version__
except ImportError:
    __version__ = ''

# Imports are commented out to prevent eager JAX initialization.
# This allows run_retrieval.py to select CUDA/ROCm devices before JAX loads.
# Modules are imported on-demand within functions that use them.
#
# For direct module usage, import explicitly:
#   from exo_skryer import aux_functions
#
# from . import aux_functions
# from . import build_chem
# from . import build_model
# from . import build_opacities
# from . import ck_mix_PRAS
# from . import ck_mix_RORR
# from . import help_io
# from . import help_print
# from . import help_runtime
# from . import instru_convolve
# from . import opacity_cia
# from . import opacity_ck
# from . import opacity_cloud
# from . import opacity_line
# from . import opacity_ray
# from . import opacity_special
# from . import chem_rate_jax
# from . import read_obs
# from . import read_stellar
# from . import read_yaml
# from . import registry_bandpass
# from . import registry_cia
# from . import registry_ck
# from . import registry_cloud
# from . import registry_line
# from . import registry_ray
# from . import RT_em_1D
# from . import RT_trans_1D
# from . import run_retrieval
# from . import sampler_blackjax_MCMC
# from . import sampler_blackjax_NS
# from . import sampler_jaxns_NS
# from . import sampler_numpyro_MCMC
# from . import vert_alt
# from . import vert_chem
# from . import vert_mu
# from . import vert_Tp

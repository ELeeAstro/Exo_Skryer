"""Chemulator, a neural network emulator of FastChem equilibrium chemistry.

Copied from Chemulator 1.0.1 (https://gitlab.com/enasedkin/chemulator, commit 153a4a0), MIT licence. Authors: Sam de
Regt, Neale Gibson, Viktoria Kecskeméthy, Evert Nasedkin, Tomasz Różański and Yinan Zhao. Please cite
doi:10.5281/zenodo.24343471 if you use it. README.md lists the changes.
"""
from .emulator import calculate_equilibrium_abundances, default_model_path, get_model, training_domain
from .model import PAD_MULTIPLE, Model, load_model

__all__ = ["calculate_equilibrium_abundances", "default_model_path", "get_model", "training_domain",
           "Model", "load_model", "PAD_MULTIPLE"]
__version__ = "1.0.1"
UPSTREAM_COMMIT = "153a4a0"

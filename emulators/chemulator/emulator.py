"""Equilibrium abundances from a trained Chemulator model.

Vendored from Chemulator 1.0.1 (https://gitlab.com/enasedkin/chemulator, commit 153a4a0, MIT
licence, see LICENSE in this directory). Changes from upstream: the default model is looked up
in this package, and the model cache is keyed on the padding (see ``model.PAD_MULTIPLE``).
"""
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import jax.numpy as jnp

from . import model as _model
from .model import Model, input_features, load_model, predict_log10

DEFAULT_MODEL = "default.npz"   # in emulators/chemulator/models/


@lru_cache(maxsize=8)
def _load_cached(path, pad_multiple):
    return load_model(path, pad_multiple)


def default_model_path():
    """Path of the model shipped with Exo Skryer."""
    return files(__package__) / "models" / DEFAULT_MODEL


def get_model(model=None):
    """Return a ``Model``: the packaged default, a file path, or an already loaded model."""
    if isinstance(model, Model):
        return model
    if model is None:
        path = default_model_path()
        if not path.is_file():
            raise FileNotFoundError(f"The bundled Chemulator model is missing ({path}); "
                                    "pass model=<path to a .npz model file>")
        model = path
    return _load_cached(str(Path(model).resolve()), int(_model.PAD_MULTIPLE))


def calculate_equilibrium_abundances(temperature, pressure, metallicity, c_to_o, s_to_o, n_to_o, model=None,
                                     clamp=True):
    """Equilibrium volume mixing ratios and mean molecular weight.

    All inputs may be scalars or arrays of any broadcastable shape, for example a
    temperature-pressure profile with one composition.

    Parameters
    ----------
    temperature : float or array
        Temperature in K.
    pressure : float or array
        Pressure in bar.
    metallicity : float or array
        [M/H] in dex (0 is solar).
    c_to_o, s_to_o, n_to_o : float or array
        Absolute number ratios C/O, S/O and N/O (solar values are about 0.55,
        0.027 and 0.14 for Asplund et al. 2009).
    model : str, Path or Model, optional
        Model file or loaded model. Defaults to the model bundled with Exo Skryer.
    clamp : bool, default True
        Replace inputs outside the valid ranges (``training_domain(model)``) by the
        nearest valid value, so the result is that of the edge of the range. Beyond
        a limit the result then no longer changes with that input (its derivative is
        zero). With ``clamp=False`` the network extrapolates, which can give
        unphysical results.

    Returns
    -------
    dict
        Volume mixing ratio of each species (keys as in ``model.info["species"]``,
        e.g. "H2O", "CO", "e-") and "MMW", the mean molecular weight in atomic mass
        units. Mixing ratios are limited to the range [floor, 1], where the floor
        (1e-30) is the smallest value the model was trained on.

    The function uses JAX and can be used inside ``jax.jit`` and differentiated.
    """
    model = get_model(model)
    features = input_features(temperature, pressure, metallicity, c_to_o, s_to_o, n_to_o)
    if clamp:
        bounds = jnp.asarray(model.info["bounds"], dtype=features.dtype)
        features = jnp.clip(features, bounds[:, 0], bounds[:, 1])
    log10 = predict_log10(model, features)
    vmr = 10.0 ** jnp.clip(log10[..., :-1], jnp.log10(model.info["vmr_floor"]), 0.0)
    result = {name: vmr[..., i] for i, name in enumerate(model.info["species"])}
    result["MMW"] = 10.0 ** log10[..., -1]
    return result


def training_domain(model=None):
    """Input ranges covered by the training data, as physical quantities.

    Returns a dict with (minimum, maximum) for temperature [K], pressure [bar],
    metallicity [dex] and the C/O, S/O and N/O ratios.
    """
    bounds = get_model(model).info["bounds"]
    names = ("temperature", "pressure", "metallicity", "c_to_o", "s_to_o", "n_to_o")
    return {name: tuple(lo_hi) if name == "metallicity" else tuple(10.0 ** v for v in lo_hi)
            for name, lo_hi in zip(names, bounds)}

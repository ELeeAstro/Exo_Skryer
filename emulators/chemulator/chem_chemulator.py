"""Equilibrium chemistry from Chemulator, a neural network emulator of FastChem 4 (doi:10.5281/zenodo.24343471).

Elements heavier than He are scaled by 10^[M/H]. C, N, O and S are then changed to the given C/O, S/O and N/O ratios,
with their total number per H atom constant (Asplund et al. 2009 solar values).

Parameters: ``M_to_H`` [dex] and ``C_to_O``, optional ``S_to_O`` and ``N_to_O`` (default from the ``chemulator`` config
block, or solar, AG26).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import jax.numpy as jnp

from exo_skryer.data_constants import bar
from exo_skryer.vert_chem import solar_N, solar_O, solar_S

__all__ = [
    "load_chemulator_cache",
    "is_chemulator_cache_loaded",
    "get_chemulator_cache_info",
    "CE_chemulator",
]

SOLAR_S_TO_O = solar_S / solar_O  # 10^(7.06 - 8.70)
SOLAR_N_TO_O = solar_N / solar_O  # 10^(7.84 - 8.70)


@dataclass(frozen=True)
class _ChemulatorCache:
    model: object
    species_out: tuple[str, ...]
    unmapped: tuple[str, ...]
    s_to_o: float
    n_to_o: float
    clamp: bool
    domain: dict
    model_path: str | None
    source: str
    backend: object  # bundled or installed chemulator


_CACHE: _ChemulatorCache | None = None


def load_chemulator_cache(
    species_out: list[str] | tuple[str, ...],
    model_path: str | None = None,
    s_to_o: float = SOLAR_S_TO_O,
    n_to_o: float = SOLAR_N_TO_O,
    clamp: bool = True,
    source: str = "bundled",
) -> None:
    """Load the model and set the output species.

    source is ``bundled`` (emulators.chemulator) or ``installed`` (chemulator package).
    """
    global _CACHE
    source = str(source).lower()
    if source == "bundled":
        import emulators.chemulator as chemulator
    elif source == "installed":
        try:
            import chemulator
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError(
                "chemulator.source is 'installed' but no 'chemulator' package is installed; "
                "use source: bundled (the default)."
            ) from exc
    else:
        raise ValueError(f"chemulator.source must be 'bundled' or 'installed', not {source!r}")
    # Load the network, and the species it has
    model = chemulator.get_model(model_path)
    available = set(model.info["species"])
    species = tuple(s for s in species_out if s in available)
    unmapped = tuple(s for s in species_out if s not in available)
    # Keep for the forward model
    _CACHE = _ChemulatorCache(
        model=model,
        species_out=species,
        unmapped=unmapped,
        s_to_o=float(s_to_o),
        n_to_o=float(n_to_o),
        clamp=bool(clamp),
        domain=chemulator.training_domain(model),
        model_path=model_path,
        source=source,
        backend=chemulator,
    )


def is_chemulator_cache_loaded() -> bool:
    return _CACHE is not None


def get_chemulator_cache_info() -> dict:
    """Settings and species of the loaded network."""
    if _CACHE is None:
        return {}
    return {
        "species_out": _CACHE.species_out,
        "unmapped_species": _CACHE.unmapped,
        "s_to_o": _CACHE.s_to_o,
        "n_to_o": _CACHE.n_to_o,
        "clamp": _CACHE.clamp,
        "domain": _CACHE.domain,
        "model_path": _CACHE.model_path or "packaged default",
        "source": _CACHE.source,
        "version": getattr(_CACHE.backend, "__version__", "?"),
        "pad_multiple": _CACHE.model.info.get("pad_multiple", 0),
    }


def CE_chemulator(
    p_lay: jnp.ndarray,
    T_lay: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
    nlay: int,
) -> Dict[str, jnp.ndarray]:
    """Equilibrium VMRs, p_lay [dyne cm-2], T_lay [K]. Also returns the mean molecular weight, ``__mu_lay__``."""
    del nlay
    if _CACHE is None:
        raise RuntimeError("Chemulator cache not loaded. Call load_chemulator_cache() first.")
    # Element ratios, from the parameters or the config
    calculate_equilibrium_abundances = _CACHE.backend.calculate_equilibrium_abundances

    s_to_o = params["S_to_O"] if "S_to_O" in params else _CACHE.s_to_o
    n_to_o = params["N_to_O"] if "N_to_O" in params else _CACHE.n_to_o
    # Run the network
    out = calculate_equilibrium_abundances(
        T_lay, p_lay / bar, params["M_to_H"], params["C_to_O"], s_to_o, n_to_o,
        model=_CACHE.model, clamp=_CACHE.clamp,
    )
    # VMRs and mean molecular weight
    dtype = T_lay.dtype
    vmr = {sp: jnp.asarray(out[sp], dtype=dtype) for sp in _CACHE.species_out}
    vmr["__mu_lay__"] = jnp.asarray(out["MMW"], dtype=dtype)
    return vmr

"""
vert_chem.py
============
"""

from __future__ import annotations

from dataclasses import replace
from operator import itemgetter
from typing import Any, Dict

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp
import equinox as eqx

from .data_constants import amu, kb, bar, R
from .chem_rate_jax import RateJAX, get_nasa9_cache
from .chem_easychem_short_jax import (
    EasyChemShortModel,
    solve_profile_scan,
    solve_profile_vmap,
)
from .chem_fastchem_grid_jax import (
    FastChemGridModel,
    load_fastchem_grid_species,
    interpolate_profile_scan as interpolate_fc_profile_scan,
    interpolate_profile_vmap as interpolate_fc_profile_vmap,
    comp_values_from_params as fc_comp_values_from_params,
)
from .vert_mu import _SPECIES_MASS, build_compute_mu


# Solar reference abundances - Amarsi & Grevesse (2026, arXiv:2608.23155), recommended present-day values,
# exactly as FastChem/element_abundances/amarsi_grevesse_2026_full.dat (and so the FastChem grids).
# log10 eps_X = log10(N_X / N_H) + 12, for every element in the table.
SOLAR_LOG_EPS_AG26: dict[str, float] = {
    "Al": 6.430, "Ar": 6.380, "C": 8.470, "Ca": 6.300, "Cl": 5.310, "Co": 4.940, "Cr": 5.650, "Cu": 4.180,
    "F": 4.400, "Fe": 7.460, "Ge": 3.620, "H": 12.000, "He": 10.934, "K": 5.070, "Mg": 7.560, "Mn": 5.470,
    "N": 7.840, "Na": 6.220, "Ne": 8.070, "Ni": 6.200, "O": 8.700, "P": 5.350, "S": 7.060, "Si": 7.550,
    "Ti": 4.970, "V": 3.900, "Zn": 4.560, "Li": 0.960, "Be": 1.210, "B": 2.700, "Sc": 3.130, "Ga": 3.020,
    "As": 2.290, "Se": 3.320, "Br": 2.550, "Kr": 3.190, "Rb": 2.340, "Sr": 2.840, "Y": 2.290, "Zr": 2.590,
    "Nb": 1.470, "Mo": 1.880, "Ru": 1.750, "Rh": 1.060, "Pd": 1.570, "Ag": 1.150, "Cd": 1.660, "In": 0.800,
    "Sn": 2.020, "Sb": 1.010, "Te": 2.140, "Xe": 2.260, "Cs": 1.030, "Ba": 2.270, "La": 1.120, "Ce": 1.580,
    "Pr": 0.750, "Nd": 1.420, "Sm": 0.950, "Eu": 0.490, "Gd": 1.080, "Tb": 0.310, "Dy": 1.100, "Ho": 0.480,
    "Er": 0.930, "Tm": 0.110, "Yb": 0.850, "Lu": 0.100, "Hf": 0.860, "Ta": -0.140, "W": 0.790, "Re": 0.290,
    "Os": 1.310, "Ir": 1.320, "Pt": 1.600, "Au": 0.910, "Hg": 1.040, "Tl": 0.920, "Pb": 1.950, "Bi": 0.610,
    "Th": 0.030, "U": -0.520,
}
# Number per H atom, by element.
SOLAR_AG26: dict[str, float] = {e: 10.0 ** (v - 12.0) for e, v in SOLAR_LOG_EPS_AG26.items()}

solar_H = SOLAR_AG26["H"]
solar_He = SOLAR_AG26["He"]
solar_N = SOLAR_AG26["N"]
solar_C = SOLAR_AG26["C"]
solar_O = SOLAR_AG26["O"]
solar_Na = SOLAR_AG26["Na"]
solar_Si = SOLAR_AG26["Si"]
solar_S = SOLAR_AG26["S"]
solar_Cl = SOLAR_AG26["Cl"]
solar_K = SOLAR_AG26["K"]
solar_Fe = SOLAR_AG26["Fe"]

# H atoms per molecule of the RATE (CE_rate_jax) species.
_RATE_H_ATOMS: dict[str, int] = {"H2O": 2, "CH4": 4, "CO": 0, "CO2": 0, "NH3": 3, "C2H2": 2, "C2H4": 4,
                                 "HCN": 1, "N2": 0, "H2": 2, "H": 1, "He": 0}

solar_H2 = solar_H/2.0
solar_He_H2 = solar_He/solar_H2 

# C/O convention (physics.co_convention) for the [M/H] + C/O backends (FastChem grids checked in build_chem)
#   o_fixed  (default, FastChem/VULCAN): O = O_sun 10^[M/H], C = r O; C + O grows with C/O
#   co_total (chemulator): (C+O) = (C+O)_sun 10^[M/H], C = (C+O) r/(1+r), O = (C+O)/(1+r)
CO_CONVENTIONS = ("o_fixed", "co_total")
_CO_CONVENTION = "o_fixed"


def set_co_convention(name: str | None) -> str:
    """Set the C/O convention of the analytic [M/H] + C/O backends (None -> o_fixed); returns it."""
    global _CO_CONVENTION
    name = "o_fixed" if name is None else str(name).strip().lower()
    if name not in CO_CONVENTIONS:
        raise ValueError(f"physics.co_convention must be one of {CO_CONVENTIONS}, got {name!r}.")
    _CO_CONVENTION = name
    return name


def get_co_convention() -> str:
    return _CO_CONVENTION


def c_o_abundances(zscale, co_ratio, sol_C: float = None, sol_O: float = None):
    """(C, O) per H for metallicity scale 10^[M/H] and C/O ratio, in the configured convention."""
    sol_C = solar_C if sol_C is None else sol_C
    sol_O = solar_O if sol_O is None else sol_O
    if _CO_CONVENTION == "o_fixed":
        O = sol_O * zscale
        return co_ratio * O, O
    O = (sol_C + sol_O) * zscale / (1.0 + co_ratio)
    return co_ratio * O, O

__all__ = [
    "constant_vmr",
    "constant_vmr_clr",
    "build_constant_vmr_kernel",
    "CE_fastchem_jax",
    "CE_fastchem_grid_jax",
    "CE_rate_jax",
    "CE_easychem_jax",
    "quench_approx",
    "CE_atmodeller",
    "load_element_potentials_cache",
    "is_element_potentials_cache_loaded",
    "load_atmodeller_cache",
    "is_atmodeller_cache_loaded",
    "load_fastchem_grid_cache",
    "is_fastchem_grid_cache_loaded",
    "get_fastchem_grid_cache_info",
    "load_quench_approx_cache",
    "is_quench_approx_cache_loaded",
]

# ---------------------------------------------------------------------------
# Global atmodeller cache (mirrors _NASA9_CACHE pattern in chem_rate_jax.py)
# ---------------------------------------------------------------------------
_ATMODELLER_MODEL = None          # atmodeller EquilibriumModel (compiled solver + RNG key)
_ATMODELLER_PARAMS = None         # atmodeller Parameters, batched over nlay layers
_ATMODELLER_SPECIES: tuple = ()   # VMR dict keys: YAML names without '_g', e.g. ('H2O', 'NH3', ...)
_ATMODELLER_N_SPECIES: int = 0    # number of species in the model (solution is 2 * this wide)
_ATMODELLER_ELEMENTS: tuple = ()  # elements of the network, e.g. ('C', 'H', 'He', 'N', 'O')
_ATMODELLER_GUESS = None          # (nlay, 2 * n_species) NaN: atmodeller's own cold initial guess

# ---------------------------------------------------------------------------
# Global element-potentials cache
# ---------------------------------------------------------------------------
_EP_MODEL: EasyChemShortModel | None = None
_EP_SPECIES: tuple[str, ...] = ()
_EP_ELEMENTS: tuple[str, ...] = ()
_EP_SOLVER_CFG: dict[str, Any] = {}

# ---------------------------------------------------------------------------
# Global FastChem-grid cache
# ---------------------------------------------------------------------------
_FC_GRID_MODEL: FastChemGridModel | None = None
_FC_GRID_SPECIES_OUT: tuple[str, ...] = ()
_FC_GRID_SPECIES_IDX: jnp.ndarray | None = None
_FC_GRID_SOLVER_MODE: str = "vmap"
_FC_GRID_UNMAPPED: tuple[str, ...] = ()
_FC_QUENCH_SPECIES: tuple[str, ...] = ()


def load_fastchem_grid_cache(
    grid_path: str,
    species_out: list[str] | tuple[str, ...],
    solver_cfg: dict | None,
    species_map_override: dict[str, str] | None = None,
) -> None:
    """Load and cache a FastChem 5D interpolation grid."""
    global _FC_GRID_MODEL, _FC_GRID_SPECIES_OUT, _FC_GRID_SPECIES_IDX, _FC_GRID_SOLVER_MODE, _FC_GRID_UNMAPPED

    # Only the species in use are read (all of them from a .npz, just theirs from a .zarr.zip).
    interp = str((solver_cfg or {}).get("interp", "pchip")).lower()
    model, resolved, missing = load_fastchem_grid_species(grid_path, species_out,
                                                          species_map_override=species_map_override,
                                                          interp=interp)
    if not resolved:
        raise ValueError(
            "No requested opacity species could be mapped to FastChem grid species. "
            f"Requested={list(species_out)}"
        )

    mode = str((solver_cfg or {}).get("mode", "vmap")).lower()
    if mode not in ("scan", "vmap"):
        raise ValueError("fastchem_grid_jax.solver.mode must be one of: scan, vmap")

    _FC_GRID_SPECIES_OUT = tuple(resolved.keys())
    _FC_GRID_MODEL = model                       # already holds just these species, in this order
    _FC_GRID_SPECIES_IDX = jnp.arange(len(_FC_GRID_SPECIES_OUT), dtype=jnp.int32)
    _FC_GRID_SOLVER_MODE = mode
    _FC_GRID_UNMAPPED = tuple(missing)


def is_fastchem_grid_cache_loaded() -> bool:
    """Return True if FastChem grid interpolation cache is initialised."""
    return _FC_GRID_MODEL is not None


def get_fastchem_grid_cache_info() -> dict[str, Any]:
    """Return lightweight diagnostics for the cached FastChem grid backend."""
    if _FC_GRID_MODEL is None:
        return {}
    return {
        "species_out": _FC_GRID_SPECIES_OUT,
        "unmapped_species": _FC_GRID_UNMAPPED,
        "solver_mode": _FC_GRID_SOLVER_MODE,
        "interp": _FC_GRID_MODEL.interp,
        "use_log_axes": bool(_FC_GRID_MODEL.use_log_axes),
        "shape": tuple(_FC_GRID_MODEL.mixing_ratios.shape),
        "T_range": (float(_FC_GRID_MODEL.temperature[0]), float(_FC_GRID_MODEL.temperature[-1])),
        "P_range": (float(_FC_GRID_MODEL.pressure[0]), float(_FC_GRID_MODEL.pressure[-1])),
        "MH_range": (float(_FC_GRID_MODEL.M_H[0]), float(_FC_GRID_MODEL.M_H[-1])),
        "CO_range": (None if _FC_GRID_MODEL.C_O is None
                     else (float(_FC_GRID_MODEL.C_O[0]), float(_FC_GRID_MODEL.C_O[-1]))),
        "comp_params": tuple(_FC_GRID_MODEL.comp_params),
        "comp_ranges": {n: (float(ax[0]), float(ax[-1]))
                        for n, ax in zip(_FC_GRID_MODEL.comp_params, _FC_GRID_MODEL.interp_comp)},
    }


def load_quench_approx_cache(
    quench_species: list[str] | tuple[str, ...],
) -> None:
    """Store the list of species to quench for the quench_approx kernel."""
    global _FC_QUENCH_SPECIES
    if not quench_species:
        raise ValueError("quench_approx.quench_species must be a non-empty list.")
    _FC_QUENCH_SPECIES = tuple(quench_species)


def is_quench_approx_cache_loaded() -> bool:
    """Return True if the quench species list has been configured."""
    return bool(_FC_QUENCH_SPECIES)


def load_element_potentials_cache(
    species_list: list[str],
    elements: list[str] | tuple[str, ...] | None,
    nlay: int,
    solver_kwargs: dict | None,
    nasa9_dir: str,
    *,
    p0_bar: float = 1.0,
    e_ref: str = "H",
) -> None:
    """Build and cache the production CE model for retrieval use."""
    del nlay  # Reserved for API symmetry with atmodeller init.
    global _EP_MODEL, _EP_SPECIES, _EP_ELEMENTS, _EP_SOLVER_CFG

    if not species_list:
        raise ValueError("easychem_jax.species must be a non-empty list.")

    element_seq = tuple(elements) if elements else None
    if element_seq is not None and len(element_seq) == 0:
        element_seq = None

    if element_seq is not None:
        unsupported = [e for e in element_seq if e not in {"H", "He", "C", "N", "O", "S", "Na", "K", "Si"}]
        if unsupported:
            raise ValueError(
                "Unsupported elements for easychem_jax budgets: "
                f"{unsupported}. Supported: H, He, C, N, O, S, Na, K, Si."
            )

    if e_ref and element_seq is not None and e_ref not in element_seq:
        raise ValueError(f"easychem_jax.e_ref='{e_ref}' is not in elements list {element_seq}.")

    b_seed = {e: 1.0 for e in (element_seq if element_seq is not None else ("H", "He", "C", "N", "O"))}
    _EP_MODEL = EasyChemShortModel.from_nasa9_dir(
        nasa9_dir,
        species=tuple(species_list),
        elements=element_seq,
        element_budgets=b_seed,
        P0_bar=float(p0_bar),
    )
    _EP_SPECIES = tuple(_EP_MODEL.species)
    _EP_ELEMENTS = tuple(_EP_MODEL.elements)

    solver_defaults = {
        "mode": "scan",
        "max_steps": 64,
        "tol": 1.0e-11,
        "throw": False,
        "relax_limit": 0.75,
    }
    _EP_SOLVER_CFG = {**solver_defaults, **(solver_kwargs or {})}
    _EP_SOLVER_CFG["mode"] = str(_EP_SOLVER_CFG.get("mode", "scan")).lower()
    if _EP_SOLVER_CFG["mode"] not in ("scan", "vmap"):
        raise ValueError("easychem_jax.solver.mode must be one of: scan, vmap")


def is_element_potentials_cache_loaded() -> bool:
    """Return True if the global element-potentials cache is initialised."""
    return _EP_MODEL is not None


def _element_budgets_from_params(params: Dict[str, jnp.ndarray]) -> jnp.ndarray:
    """Build element budget vector matching `_EP_ELEMENTS` from M_to_H and C_to_O."""
    metallicity = params["M_to_H"]
    co_ratio = params["C_to_O"]

    zscale = 10.0 ** metallicity
    C, O = c_o_abundances(zscale, co_ratio)

    vals = []
    for e in _EP_ELEMENTS:
        if e == "H":
            vals.append(jnp.asarray(solar_H, dtype=jnp.float64))
        elif e == "He":
            vals.append(jnp.asarray(solar_He, dtype=jnp.float64))
        elif e == "C":
            vals.append(C)
        elif e == "O":
            vals.append(O)
        elif e == "N":
            vals.append(solar_N * zscale)
        elif e == "S":
            vals.append(solar_S * zscale)
        elif e == "Na":
            vals.append(solar_Na * zscale)
        elif e == "K":
            vals.append(solar_K * zscale)
        elif e == "Si":
            vals.append(solar_Si * zscale)
        else:
            raise ValueError(
                f"Element {e!r} has no budget rule in CE_easychem_jax. "
                "Supported: H, He, C, N, O, S, Na, K, Si."
            )
    return jnp.asarray(vals, dtype=jnp.float64)


# Solar abundances (number relative to H) available to the atmodeller backend: every AG26 element.
_ATMODELLER_SOLAR: dict[str, float] = SOLAR_AG26

# atmodeller solver settings that can be set from the YAML ``atmodeller.solver`` block.
ATMODELLER_SOLVER_KEYS: tuple[str, ...] = ("atol", "rtol", "max_steps", "max_starts", "jac", "best_so_far")


def load_atmodeller_cache(
    species_list: list[str],
    nlay: int,
    solver_kwargs: dict | None = None,
) -> None:
    """Build an atmodeller (2.x) :class:`~atmodeller.EquilibriumModel` and cache it globally.

    Parameters
    ----------
    species_list : list of str
        Gas species in atmodeller notation, e.g. ``['H2O_g', 'CH4_g', 'NH3_g', 'H2_g', 'He_g']``.
        Each is returned as a VMR under its name without ``_g`` (``'NH3'``, not the Hill
        notation ``'H3N'`` atmodeller uses internally).
    nlay : int
        Number of atmospheric layers: the batch size of the cached parameters, so that the
        per-layer temperature and pressure updates in :func:`CE_atmodeller` keep their shape and
        the compiled solver is reused.
    solver_kwargs : dict, optional
        Passed to :class:`atmodeller.SolverParameters`; keys in :data:`ATMODELLER_SOLVER_KEYS`.
        atmodeller's defaults are used for any key not given.
    """
    global _ATMODELLER_MODEL, _ATMODELLER_PARAMS, _ATMODELLER_SPECIES, _ATMODELLER_N_SPECIES
    global _ATMODELLER_ELEMENTS, _ATMODELLER_GUESS
    try:
        from atmodeller import ChemicalSpecies, EquilibriumModel, Parameters, SolverParameters
        from atmodeller import ThermodynamicState
    except ImportError as exc:
        raise ImportError(
            "The 'atmodeller' chemistry backend is optional and is not installed. "
            "Install the optional dependencies for the atmodeller backend (atmodeller>=2.1), then retry."
        ) from exc

    not_gas = [s for s in species_list if not s.endswith("_g")]
    if not_gas:
        raise ValueError(
            f"atmodeller.species_network: only gas species (suffix '_g') are supported, got {not_gas}."
        )
    names = tuple(s.removesuffix("_g") for s in species_list)
    if len(set(names)) != len(names):
        raise ValueError(f"atmodeller.species_network has duplicate species: {list(species_list)}")
    gas = []
    for name in names:
        try:
            gas.append(ChemicalSpecies.create_gas(name))
        except KeyError as exc:
            raise ValueError(f"atmodeller has no thermodynamic data for gas species '{name}_g'.") from exc

    solver_kwargs = dict(solver_kwargs or {})
    unknown = sorted(set(solver_kwargs) - set(ATMODELLER_SOLVER_KEYS))
    if unknown:
        raise ValueError(f"Unknown atmodeller solver setting(s) {unknown}; allowed: {list(ATMODELLER_SOLVER_KEYS)}.")

    state = ThermodynamicState.from_species(gas, temperature=np.full(nlay, 1000.0), pressure=np.ones(nlay))
    elements = state.reaction_system.species.unique_elements
    missing = [e for e in elements if e not in _ATMODELLER_SOLAR]
    if missing:
        raise ValueError(
            f"atmodeller backend has no solar abundance for element(s) {missing}; "
            f"supported: {sorted(_ATMODELLER_SOLAR)}."
        )
    if "C" in elements and "O" not in elements:
        raise ValueError("atmodeller.species_network has carbon but no oxygen species: C_to_O needs both.")

    params = Parameters(
        state,
        mass_constraints={e: np.full(nlay, _ATMODELLER_SOLAR[e]) for e in elements},
        mass_units="moles",
        solver_parameters=SolverParameters(**solver_kwargs),
    )
    # The model's species are the network in the order given (gas only), so names[i] is species i.
    model_names = tuple(s.removesuffix("_g") for s in params.species_names)
    if len(model_names) != len(names):
        raise RuntimeError(f"atmodeller species {params.species_names} do not match the network {species_list}.")

    _ATMODELLER_MODEL = EquilibriumModel(params)
    _ATMODELLER_PARAMS = params
    _ATMODELLER_SPECIES = names
    _ATMODELLER_N_SPECIES = len(names)
    _ATMODELLER_ELEMENTS = tuple(elements)
    # NaN rows are replaced by atmodeller's element-potential cold guess inside the solver.
    _ATMODELLER_GUESS = jnp.full((nlay, 2 * len(names)), jnp.nan, dtype=jnp.float64)


def is_atmodeller_cache_loaded() -> bool:
    """Return True if the global atmodeller cache has been initialised."""
    return _ATMODELLER_MODEL is not None


def get_atmodeller_cache():
    """Return ``(model, parameters, species_names)``; raises :exc:`RuntimeError` if not loaded."""
    if _ATMODELLER_MODEL is None:
        raise RuntimeError(
            "Atmodeller cache not loaded. Call load_atmodeller_cache() before using CE_atmodeller."
        )
    return _ATMODELLER_MODEL, _ATMODELLER_PARAMS, _ATMODELLER_SPECIES


def constant_vmr(species_order: tuple[str, ...]):
    """Build a JIT-optimized function for constant VMR profiles.

    This function creates a chemistry kernel that generates constant (vertically
    uniform) volume mixing ratio profiles from logarithmic abundance parameters.
    The returned kernel is optimized for JAX JIT compilation by using a fixed
    species list determined at build time.

    Parameters
    ----------
    species_order : tuple of str
        Ordered tuple of trace species names (e.g., ('H2O', 'CH4', 'CO')).
        For each species, the kernel will expect a parameter named 'log_10_f_<species>'
        in the params dictionary.

    Returns
    -------
    callable
        A chemistry kernel function with signature:
        `kernel(p_lay, T_lay, params, nlay) -> Dict[str, jnp.ndarray]`

        The kernel takes:
        - p_lay : Layer pressures (unused but kept for API compatibility)
        - T_lay : Layer temperatures (unused but kept for API compatibility)
        - params : Dictionary containing 'log_10_f_<species>' values
        - nlay : Number of atmospheric layers

        And returns a dictionary mapping species names to their VMR profiles.
    """
    param_keys = tuple(f"log_10_f_{s}" for s in species_order)

    def _constant_vmr_kernel(p_lay, T_lay, params, nlay):
        del p_lay, T_lay

        # Convert log10 abundances to VMR values
        values = [10.0 ** params[k] for k in param_keys]
        trace = jnp.stack(values, axis=0) if values else jnp.zeros((0,), dtype=jnp.float64)
        background = 1.0 - jnp.sum(trace) if values else 1.0
        # No room for the H2/He filler: NaN so the likelihood rejects this point.
        background = jnp.where(background > 0.0, background, jnp.nan)

        # Build VMR dictionary with constant profiles for each species
        vmr = {s: jnp.full((nlay,), trace[i]) for i, s in enumerate(species_order)}
        # Optional atomic-hydrogen split: retrieve log10(H/H2) and solve for
        # H2, He, H such that:
        #   H/H2 = r,  He/H = solar_He (by H nuclei), and H2 + He + H = background
        #
        # This keeps the total hydrogen budget (H nuclei) consistent while moving
        # hydrogen between H2 and H, rather than implicitly changing He/H when H is added.
        if "log_10_H_over_H2" in params:
            r = 10.0 ** params["log_10_H_over_H2"]
        else:
            r = jnp.asarray(0.0, dtype=background.dtype)
        r = jnp.maximum(r, 0.0)

        # Let N_H be the (dimensionless) abundance of hydrogen nuclei in the filler.
        # Then:
        #   H2 = N_H/(2+r),  H = r*H2,  He = solar_He*N_H,
        # and enforce H2+H+He = background to solve for N_H.
        denom = solar_He + (1.0 + r) / (2.0 + r)
        N_H = background / denom
        H2 = N_H / (2.0 + r)
        H = r * H2
        He = solar_He * N_H
        vmr["H2"] = jnp.full((nlay,), H2)
        vmr["He"] = jnp.full((nlay,), He)
        if "log_10_H_over_H2" in params:
            vmr["H"] = jnp.full((nlay,), H)
        return vmr

    return _constant_vmr_kernel


def constant_vmr_clr(species_order: tuple[str, ...], use_log10_vmr: bool = False):
    """Build a JIT-optimized function for constant VMR profiles using
    centered-log-ratio (CLR) parameterization.

    This function creates a chemistry kernel that generates constant (vertically
    uniform) volume mixing ratio profiles from abundance parameters using a
    softmax transform. The filler (H2+He) coordinate is fixed at zero,
    guaranteeing that all VMRs are non-negative and sum to unity.

    The kernel accepts either native CLR parameters (``clr_*``) or traditional
    log10 VMR parameters (``log_10_f_*``). When log10 VMR parameters are used,
    they are converted to CLR coordinates internally before applying softmax,
    which acts as a soft constraint ensuring valid atmospheric composition.

    Parameters
    ----------
    species_order : tuple of str
        Ordered tuple of trace species names (e.g., ('H2O', 'CH4', 'CO')).
    use_log10_vmr : bool, optional
        If True, kernel expects 'log_10_f_<species>' parameters and converts
        them to CLR coordinates internally. If False (default), expects
        'clr_<species>' parameters directly.

    Returns
    -------
    callable
        A chemistry kernel function with signature:
        ``kernel(p_lay, T_lay, params, nlay) -> Dict[str, jnp.ndarray]``

        The kernel takes:
        - p_lay : Layer pressures (unused but kept for API compatibility)
        - T_lay : Layer temperatures (unused but kept for API compatibility)
        - params : Dictionary containing abundance parameters
        - nlay : Number of atmospheric layers

        And returns a dictionary mapping species names to their VMR profiles.
    """
    if use_log10_vmr:
        param_keys = tuple(f"log_10_f_{s}" for s in species_order)
    else:
        param_keys = tuple(f"clr_{s}" for s in species_order)

    n_trace = len(species_order)
    packed_mu_species_no_h = tuple(dict.fromkeys((*species_order, "H2", "He")))
    packed_mu_species_with_h = tuple(dict.fromkeys((*species_order, "H2", "He", "H")))
    compute_mu_fast_no_h = build_compute_mu(packed_mu_species_no_h)
    compute_mu_fast_with_h = build_compute_mu(packed_mu_species_with_h)

    if n_trace == 0:
        param_getter = None
    elif n_trace == 1:
        key0 = param_keys[0]

        def _pack_param_values(params):
            return jnp.asarray([params[key0]])
    else:
        param_getter = itemgetter(*param_keys)

        def _pack_param_values(params):
            return jnp.stack(param_getter(params))

    def _constant_vmr_clr_kernel(p_lay, T_lay, params, nlay):
        del p_lay, T_lay

        if n_trace == 0:
            background = jnp.asarray(1.0)
            vmr = {}
        else:
            if use_log10_vmr:
                # Convert log10(VMR) to CLR coordinates
                log10_vmrs = _pack_param_values(params)
                vmrs = 10.0 ** log10_vmrs

                # Compute filler fraction (clamped to avoid log(0))
                filler = jnp.maximum(1.0 - jnp.sum(vmrs), 1e-10)

                # CLR transform: z_i = log(VMR_i / VMR_filler)
                z_vals = jnp.log(vmrs) - jnp.log(filler)
            else:
                # Direct CLR parameters
                z_vals = _pack_param_values(params)

            # Numerically stable softmax with z_filler = 0:
            # log_denom = log(1 + sum(exp(z_j))) via logaddexp (softplus)
            log_sum_exp_z = jax.scipy.special.logsumexp(z_vals)
            log_denom = jnp.logaddexp(0.0, log_sum_exp_z)

            # VMR for each trace species: x_i = exp(z_i - log_denom)
            trace = jnp.exp(z_vals - log_denom)

            # Filler fraction: x_filler = exp(-log_denom)
            background = jnp.exp(-log_denom)

            # Build VMR dictionary with constant profiles for each species
            vmr = {s: jnp.full((nlay,), trace[i]) for i, s in enumerate(species_order)}

        # Split filler into H2/He, optionally with atomic H using retrieved H/H2 ratio.
        # Enforce He/H = solar_He (by H nuclei) when H is present.
        if "log_10_H_over_H2" in params:
            r = 10.0 ** params["log_10_H_over_H2"]
        else:
            r = jnp.asarray(0.0, dtype=background.dtype)
        r = jnp.maximum(r, 0.0)

        denom = solar_He + (1.0 + r) / (2.0 + r)
        N_H = background / denom
        H2 = N_H / (2.0 + r)
        H = r * H2
        He = solar_He * N_H
        vmr["H2"] = jnp.full((nlay,), H2)
        vmr["He"] = jnp.full((nlay,), He)
        if "log_10_H_over_H2" in params:
            vmr["H"] = jnp.full((nlay,), H)
            vmr["__mu_lay__"] = compute_mu_fast_with_h(vmr)
        else:
            vmr["__mu_lay__"] = compute_mu_fast_no_h(vmr)
        return vmr

    return _constant_vmr_clr_kernel


def build_constant_vmr_kernel(species_order: tuple[str, ...]):
    """Build a constant-VMR chemistry kernel for an explicit species ordering.

    This is a thin wrapper around `constant_vmr` kept for backwards compatibility
    with older documentation and configs.

    Parameters
    ----------
    species_order : tuple[str, ...]
        Ordered tuple of trace species names.

    Returns
    -------
    kernel : callable
        Chemistry kernel function returning VMR profiles.
    """
    return constant_vmr(species_order)


def CE_fastchem_grid_jax(
    p_lay: jnp.ndarray,
    T_lay: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
    nlay: int,
) -> Dict[str, jnp.ndarray]:
    """Interpolate a FastChem grid over (T, P, composition).

    The composition parameters follow the loaded grid: ``M_to_H`` and ``C_to_O`` for the
    (T, P, [M/H], C/O) grid, or ``M_to_H``, ``C_to_H`` and ``O_to_H`` (all dex) for the
    (T, P, [M/H], [C/H], [O/H]) grid.
    """
    del nlay  # Kept for API compatibility.
    if _FC_GRID_MODEL is None or _FC_GRID_SPECIES_IDX is None:
        raise RuntimeError(
            "FastChem-grid cache not loaded. "
            "Call load_fastchem_grid_cache() before using CE_fastchem_grid_jax."
        )

    comp = fc_comp_values_from_params(_FC_GRID_MODEL, params)
    p_lay_bar = p_lay / bar

    if _FC_GRID_SOLVER_MODE == "scan":
        vmr_matrix, mmw_lay = interpolate_fc_profile_scan(
            _FC_GRID_MODEL, T_lay, p_lay_bar, comp, _FC_GRID_SPECIES_IDX
        )
    else:
        vmr_matrix, mmw_lay = interpolate_fc_profile_vmap(
            _FC_GRID_MODEL, T_lay, p_lay_bar, comp, _FC_GRID_SPECIES_IDX
        )

    vmr_matrix = jnp.clip(vmr_matrix, 0.0, jnp.inf)

    out = {sp: vmr_matrix[:, i] for i, sp in enumerate(_FC_GRID_SPECIES_OUT)}
    out["__mu_lay__"] = jnp.clip(mmw_lay, 1e-30, jnp.inf)
    return out


def CE_fastchem_jax(
    p_lay: jnp.ndarray,
    T_lay: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
    nlay: int,
) -> Dict[str, jnp.ndarray]:
    """Compatibility alias for FastChem-grid interpolation backend."""
    return CE_fastchem_grid_jax(p_lay, T_lay, params, nlay)


# Backwards-compat alias (do not export)
chemical_equilibrium = CE_fastchem_grid_jax


def CE_rate_jax(
    p_lay: jnp.ndarray,
    T_lay: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
    nlay: int,
) -> Dict[str, jnp.ndarray]:
    """Compute chemical equilibrium profiles using the `RateJAX` solver.

    Parameters
    ----------
    p_lay : `~jax.numpy.ndarray`, shape (nlay,)
        Layer pressures. In the forward model this is typically in dyne cm⁻² and
        is converted internally to bar for the solver.
    T_lay : `~jax.numpy.ndarray`, shape (nlay,)
        Layer temperatures in Kelvin.
    params : dict[str, `~jax.numpy.ndarray`]
        Chemical abundance parameters containing:

        - `M_to_H` : float
            Metallicity relative to solar in dex.
        - `C_to_O` : float
            Carbon-to-oxygen ratio (dimensionless).
    nlay : int
        Number of atmospheric layers (unused; kept for API compatibility).

    Returns
    -------
    vmr_lay : dict[str, `~jax.numpy.ndarray`]
        Dictionary mapping species names to VMR profiles with shape (nlay,).
    """
    del nlay  # Unused but kept for API compatibility with other vert_chem functions

    # Get cached Gibbs tables (will raise RuntimeError if not loaded)
    thermo = get_nasa9_cache()

    # Extract metallicity and C_to_O ratio from params (keep as JAX arrays for JIT compatibility)
    metallicity = params['M_to_H']  # [dex]
    CO_ratio = params['C_to_O']  # dimensionless

    # Elemental abundances from M_to_H and C_to_O (C, O per physics.co_convention)
    N = solar_N * (10.0 ** metallicity)
    C, O = c_o_abundances(10.0 ** metallicity, CO_ratio)

    # Create RateJAX solver
    rate = RateJAX(thermo=thermo, C=C, N=N, O=O, fHe=solar_He)

    # Solve chemical equilibrium profile
    vmr_lay = rate.solve_profile(T_lay, p_lay / bar)

    # Na and K: solar times 10^M_to_H per H atom, converted to number fractions with the H atoms per molecule
    # of the RATE solution (~1.7 in an H2/He gas), then everything renormalised.
    h_per_molecule = sum(_RATE_H_ATOMS[sp] * v for sp, v in vmr_lay.items())  # (nlay,)
    scale = 10.0 ** metallicity
    vmr_lay['Na'] = solar_Na * scale * h_per_molecule
    vmr_lay['K'] = solar_K * scale * h_per_molecule
    total = jnp.sum(jnp.stack(list(vmr_lay.values())), axis=0)  # (nlay,)
    vmr_lay = {sp: v / total for sp, v in vmr_lay.items()}

    return vmr_lay


def CE_easychem_jax(
    p_lay: jnp.ndarray,
    T_lay: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
    nlay: int,
) -> Dict[str, jnp.ndarray]:
    """Compute equilibrium profiles using the production CE JAX backend.

    Non-converged layers are returned as NaN profiles when ``throw=False`` so
    downstream likelihood code can reject the model.  When ``throw=True``, the
    convergence check is staged with :func:`equinox.error_if`, which remains
    valid when this kernel is called from a JIT-compiled forward model.
    """
    del nlay  # Kept for API compatibility.
    if _EP_MODEL is None:
        raise RuntimeError(
            "EasyChem cache not loaded. "
            "Call load_element_potentials_cache() before using CE_easychem_jax."
        )

    b = _element_budgets_from_params(params)
    inp = replace(_EP_MODEL.inputs, b=b)

    p_bar = p_lay / bar
    mode = str(_EP_SOLVER_CFG.get("mode", "scan")).lower()
    max_steps = int(_EP_SOLVER_CFG.get("max_steps", 64))
    tol = float(_EP_SOLVER_CFG.get("tol", 1.0e-11))
    throw = bool(_EP_SOLVER_CFG.get("throw", False))
    relax_limit = float(_EP_SOLVER_CFG.get("relax_limit", 0.75))

    if mode == "vmap":
        _packed_prof, y_prof, _n_prof, result_prof = solve_profile_vmap(
            T_lay, p_bar, inp, max_steps=max_steps, tol=tol, relax_limit=relax_limit
        )
    else:
        _packed_prof, y_prof, _n_prof, result_prof = solve_profile_scan(
            T_lay, p_bar, inp, state_init=None, max_steps=max_steps, tol=tol, relax_limit=relax_limit
        )

    failed = result_prof != 0
    if throw:
        y_prof = eqx.error_if(
            y_prof,
            jnp.any(failed),
            "EasyChem SHORT CE solve failed to converge in at least one layer. "
            "Increase solver.max_steps, relax solver.tol, or set solver.throw=false "
            "to return NaNs for failed layers.",
        )

    y_prof = jnp.clip(y_prof, 0.0, jnp.inf)
    y_sum = jnp.sum(y_prof, axis=1, keepdims=True)
    vmr_arr = y_prof / jnp.maximum(y_sum, 1e-300)
    vmr_arr = jnp.where(failed[:, None], jnp.nan, vmr_arr)
    return {sp: vmr_arr[:, i] for i, sp in enumerate(_EP_SPECIES)}




def _chemical_timescale(species: str, T_K: jnp.ndarray, p_bar: jnp.ndarray) -> jnp.ndarray:
    """Computes chemical timescale for quenched species.

    Parameters
    ----------
    species : str
        The species name.
    T_K : `~jax.numpy.ndarray`
        Layer temperatures in Kelvin.
    p_bar : `~jax.numpy.ndarray`
        Layer pressures in bars.

    Returns
    -------
    `~jax.numpy.ndarray`
        The chemical timescale in seconds.
    """
    if species == "CO" or species == "CH4":
        # CO and CH4 use same timescale (coupled via CO + 3H2 <-> CH4 + H2O)
        # m = metallicity factor (default 3.0 for ~solar, could be parameterized)
        m = 3.0
        tq1 = 1.5e-6 * (p_bar ** -1.0) * (m ** -0.7) * jnp.exp(42000.0 / T_K)
        tq2 = 40.0 * (p_bar ** -2.0) * jnp.exp(25000.0 / T_K)
        return 1.0 / (1.0 / tq1 + 1.0 / tq2)

    if species == "NH3":
        return 1.0e-7 * (p_bar ** -1.0) * jnp.exp(52000.0 / T_K)

    if species == "HCN":
        m = 3.0
        return 1.5e-4 * (p_bar ** -1.0) * (m ** -0.7) * jnp.exp(36000.0 / T_K)

    if species == "CO2":
        return 1.0e-10 * (p_bar ** -0.5) * jnp.exp(38000.0 / T_K)

    # Non-quenched species: return zeros
    return jnp.zeros_like(T_K)


def _mixing_timescale(
    T_K: jnp.ndarray,
    p_bar: jnp.ndarray,
    Kzz: jnp.ndarray,
    mu_bar: jnp.ndarray,
    g: float,
) -> jnp.ndarray:
    """Computes eddy mixing timescale.

    Parameters
    ----------
    T_K : `~jax.numpy.ndarray`
        Layer temperatures in Kelvin.
    p_bar : `~jax.numpy.ndarray`
        Layer pressures in bars.
    Kzz : `~jax.numpy.ndarray`
        The eddy diffusion coefficient in cm^2/s.
    mu_bar : `~jax.numpy.ndarray`
        The mean molecular weight in g mol⁻¹.
    g : float
        The surface gravity in cm/s^2.

    Returns
    -------
    `~jax.numpy.ndarray`
        The mixing timescale in seconds.
    """
    del p_bar
    H = (kb * T_K) / (mu_bar * amu * g)  # Scale height [cm]
    tau_mix = (H ** 2) / jnp.maximum(Kzz, 1e-30)  # Avoid division by zero [s]

    return tau_mix


def _quench_position(tau_chem: jnp.ndarray, tau_mix: jnp.ndarray):
    """Fractional layer index of the quench point (layer 0 is the bottom).

    Quenching starts at the first layer where chemistry is slower than mixing.
    Instead of snapping to that layer, the crossing of
    d = log(tau_chem) - log(tau_mix) through zero is interpolated linearly in
    layer index between the bracketing layers, so the quench point (and the
    quenched abundances) move continuously with T-p, Kzz, g, ... and have
    finite gradients.

    Returns
    -------
    has_quench : bool array
        Whether any layer is quenched.
    s : float array in [-1, nlay-1]
        Quench position: layers ``j > s`` are quenched. When the first quenched
        layer is ``k``, ``s`` lies in [k-1, k).
    """
    d = jnp.log(jnp.maximum(tau_chem, 1e-300)) - jnp.log(jnp.maximum(tau_mix, 1e-300))
    mask = d > 0.0
    has_quench = jnp.any(mask)
    k = jnp.argmax(mask)
    # Bracketing pair: (k-1, k), or (0, 1) when the bottom layer is already quenched
    # (the crossing is then extrapolated below layer 0, down to s = -1).
    hi = jnp.where(k > 0, k, 1)
    lo = hi - 1
    den = d[hi] - d[lo]
    ok = den > 0.0
    s = lo - d[lo] / jnp.where(ok, den, 1.0)
    s = jnp.where(ok, s, k - 1.0)
    s = jnp.where(k > 0, s, jnp.clip(s, -1.0, 0.0))
    return has_quench, s


def _log_interp_at(v: jnp.ndarray, s: jnp.ndarray) -> jnp.ndarray:
    """Profile ``v`` at fractional layer index ``s`` (log-linear, clamped to the grid)."""
    n = v.shape[0]
    sc = jnp.clip(s, 0.0, n - 1.0)
    i = jnp.clip(jnp.floor(sc).astype(jnp.int32), 0, n - 2)
    f = sc - i
    lv = jnp.log(jnp.maximum(v, 1e-300))
    return jnp.exp((1.0 - f) * lv[i] + f * lv[i + 1])


def _apply_quench_single(
    vmr_eq: jnp.ndarray,
    tau_chem: jnp.ndarray,
    tau_mix: jnp.ndarray,
) -> jnp.ndarray:
    """Applies quenching to a single species profile.

    Layers above the quench point are frozen at the equilibrium VMR
    interpolated to the quench point (see `_quench_position`), which keeps the
    profile continuous as the quench point moves between layers.

    Parameters
    ----------
    vmr_eq : `~jax.numpy.ndarray`
        The equilibrium VMR profile.
    tau_chem : `~jax.numpy.ndarray`
        The chemical timescale in seconds.
    tau_mix : `~jax.numpy.ndarray`
        The mixing timescale in seconds.

    Returns
    -------
    `~jax.numpy.ndarray`
        The quenched VMR profile.
    """
    has_quench, s = _quench_position(tau_chem, tau_mix)
    vmr_q = _log_interp_at(vmr_eq, s)

    layer_indices = jnp.arange(vmr_eq.size)
    vmr_frozen = jnp.where(layer_indices > s, vmr_q, vmr_eq)

    # Return equilibrium if no quenching, otherwise return frozen profile
    return jnp.where(has_quench, vmr_frozen, vmr_eq)


def _co2_quench_special(
    T_lay: jnp.ndarray,
    p_lay_bar: jnp.ndarray,
    vmr: Dict[str, jnp.ndarray],
    tau_mix: jnp.ndarray,
) -> jnp.ndarray:
    """Return a quenched CO2 profile using a three-region scheme.

    Region 1 — below CO quench level (high pressure):
        CE CO2 from the grid.
    Region 2 — between CO and CO2 quench levels:
        K_eq(T) * f_CO(layer) * f_H2O(layer) / f_H2(layer) at each layer,
        using the post-quench CO profile so CO2 tracks the quenched carbon.
    Region 3 — at and above CO2 quench level (low pressure):
        Frozen at the K_eq value evaluated at the CO2 quench level.

    Both quench levels are fractional layer positions (see `_quench_position`):
    the layer straddling the CO quench point blends regions 1 and 2, and the
    region-3 value is interpolated to the CO2 quench point, so the profile moves
    continuously between layers.

    Wogan et al 2025 Res. Notes AAS 9 10

    K_eq(T) = 18.3 * exp(-2376/T - (932/T)^2)

    If no CO2 quench level exists the CE CO2 profile is returned unchanged.
    Requires "CO", "H2O", "H2", "CO2" to all be present in *vmr*.
    """
    K_eq_all = 18.3 * jnp.exp(-2376.0 / T_lay - (932.0 / T_lay) ** 2)
    f_CO2_keq = jnp.clip(
        K_eq_all * ((vmr["CO"] * vmr["H2O"]) / jnp.maximum(vmr["H2"], 1e-30)),
        0.0, 1.0,
    )

    # CO quench position (no CO quench: region 2 starts at the bottom, as before)
    tau_chem_co = _chemical_timescale("CO", T_lay, p_lay_bar)
    has_co_quench, s_co = _quench_position(tau_chem_co, tau_mix)
    s_co = jnp.where(has_co_quench, s_co, -1.0)

    # CO2 quench position
    tau_chem_co2 = _chemical_timescale("CO2", T_lay, p_lay_bar)
    has_co2_quench, s_co2 = _quench_position(tau_chem_co2, tau_mix)

    f_CO2_frozen = _log_interp_at(f_CO2_keq, s_co2)

    layer_indices = jnp.arange(T_lay.shape[0])
    w_keq = jnp.clip(layer_indices - s_co, 0.0, 1.0)  # 0 in region 1, 1 in region 2
    profile = (1.0 - w_keq) * vmr["CO2"] + w_keq * f_CO2_keq
    profile = jnp.where(layer_indices > s_co2, f_CO2_frozen, profile)
    return jnp.where(has_co2_quench, profile, vmr["CO2"])


def quench_approx(
    p_lay: jnp.ndarray,
    T_lay: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
    nlay: int,
) -> Dict[str, jnp.ndarray]:
    """Compute quenched chemical abundance profiles using the FastChem 5D grid.

    Two-step process:

    1. Interpolate the FastChem 5D grid at each layer to obtain chemical
       equilibrium (CE) abundances for all active species.
    2. Apply the quench approximation only to the species listed in
       ``quench_approx.quench_species`` (YAML config).  For each such species,
       the profile is frozen at the quench level where the chemical timescale
       exceeds the eddy-mixing timescale; all other species retain their CE
       values.

    Parameters
    ----------
    p_lay : `~jax.numpy.ndarray`, shape (nlay,)
        Layer pressures in dyne cm⁻² (converted to bar internally).
    T_lay : `~jax.numpy.ndarray`, shape (nlay,)
        Layer temperatures in Kelvin.
    params : dict[str, `~jax.numpy.ndarray`]
        Must contain:

        - ``M_to_H``    : metallicity relative to solar [dex]
        - ``C_to_O``    : carbon-to-oxygen ratio [dimensionless]
        - ``Kzz``       : eddy diffusion coefficient [cm² s⁻¹]
        - ``log_10_g``  : log₁₀ surface gravity [cm s⁻²]
    nlay : int
        Number of atmospheric layers (unused; kept for API compatibility).

    Returns
    -------
    vmr_lay : dict[str, `~jax.numpy.ndarray`]
        Species VMR profiles with shape ``(nlay,)``, plus ``__mu_lay__``
        (mean molecular weight from the FastChem grid).
    """
    del nlay

    if _FC_GRID_MODEL is None or _FC_GRID_SPECIES_IDX is None:
        raise RuntimeError(
            "FastChem-grid cache not loaded. "
            "Call load_fastchem_grid_cache() before using quench_approx."
        )
    if not _FC_QUENCH_SPECIES:
        raise RuntimeError(
            "Quench species not configured. "
            "Call load_quench_approx_cache() before using quench_approx."
        )

    comp = fc_comp_values_from_params(_FC_GRID_MODEL, params)
    # Kzz profile from a user T-p-mu-Kzz file, else the log_10_Kzz parameter
    Kzz = params["Kzz_lay"] if "Kzz_lay" in params else 10.0 ** params["log_10_Kzz"]
    g = 10.0 ** params["log_10_g"]
    p_lay_bar = p_lay / bar

    # Step 1: CE abundances from the FastChem 5D grid
    if _FC_GRID_SOLVER_MODE == "scan":
        vmr_matrix, mmw_lay = interpolate_fc_profile_scan(
            _FC_GRID_MODEL, T_lay, p_lay_bar, comp, _FC_GRID_SPECIES_IDX
        )
    else:
        vmr_matrix, mmw_lay = interpolate_fc_profile_vmap(
            _FC_GRID_MODEL, T_lay, p_lay_bar, comp, _FC_GRID_SPECIES_IDX
        )

    vmr_matrix = jnp.clip(vmr_matrix, 0.0, jnp.inf)
    vmr_eq = {sp: vmr_matrix[:, i] for i, sp in enumerate(_FC_GRID_SPECIES_OUT)}
    mu_bar = jnp.clip(mmw_lay, 1e-30, jnp.inf)

    # Step 2: Apply quench approximation for listed species only
    tau_mix = _mixing_timescale(T_lay, p_lay_bar, Kzz, mu_bar, g)

    vmr_out = {}
    for sp, vmr_prof in vmr_eq.items():
        if sp in _FC_QUENCH_SPECIES:
            tau_chem = _chemical_timescale(sp, T_lay, p_lay_bar)
            vmr_out[sp] = _apply_quench_single(vmr_prof, tau_chem, tau_mix)
        else:
            vmr_out[sp] = vmr_prof

    # CO2 special quench: overrides the standard quench for CO2 when the
    # required species (CO, H2O, H2) are all present in the grid output.
    if "CO2" in _FC_QUENCH_SPECIES and {"CO", "H2O", "H2", "CO2"}.issubset(vmr_out.keys()):
        vmr_out["CO2"] = _co2_quench_special(T_lay, p_lay_bar, vmr_out, tau_mix)

    # The grid mu covers every FastChem species, not only the active opacity
    # species in vmr_out, so start from it and correct for what quenching changed.
    quenched = [sp for sp in _FC_QUENCH_SPECIES if sp in vmr_out]
    d_vmr = sum(vmr_out[sp] - vmr_eq[sp] for sp in quenched)
    d_mu = sum((vmr_out[sp] - vmr_eq[sp]) * _SPECIES_MASS[sp] for sp in quenched)
    vmr_out["__mu_lay__"] = (mu_bar + d_mu) / (1.0 + d_vmr)
    return vmr_out


def CE_atmodeller(
    p_lay: jnp.ndarray,
    T_lay: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
    nlay: int,
) -> Dict[str, jnp.ndarray]:
    """Compute chemical equilibrium profiles using the :mod:`atmodeller` backend.

    Parameters
    ----------
    p_lay : `~jax.numpy.ndarray`, shape (nlay,)
        Layer pressures. In the forward model this is typically in dyne cm⁻² and
        is converted internally to bar for the solver.
    T_lay : `~jax.numpy.ndarray`, shape (nlay,)
        Layer temperatures in Kelvin.
    params : dict[str, `~jax.numpy.ndarray`]
        Chemical abundance parameters containing:

        - ``M_to_H`` : float
            Metallicity relative to solar in dex.
        - ``C_to_O`` : float
            Carbon-to-oxygen ratio (dimensionless).
    nlay : int
        Number of atmospheric layers. Used to broadcast mass constraints and
        initial guess to shape ``(nlay, ...)``.

    Returns
    -------
    vmr_lay : dict[str, `~jax.numpy.ndarray`]
        Dictionary mapping bare species names (e.g. ``'H2O'``, ``'CH4'``) to
        VMR profiles with shape ``(nlay,)``.

    Notes
    -----
    Element budgets (moles relative to H): H and He are **fixed at solar values** and not scaled
    by metallicity; every other element of the network is its solar value times
    ``10 ** M_to_H``; C and O follow ``physics.co_convention`` (``o_fixed``: C = ``C_to_O`` x O;
    ``co_total``: scaled C + O split by ``C_to_O``). Layers that
    atmodeller does not solve are returned as NaN, so the likelihood rejects the point rather
    than using an unconverged composition.
    """
    model, parameters, species_names = get_atmodeller_cache()

    metal = 10.0 ** params["M_to_H"]
    budget = {e: _ATMODELLER_SOLAR[e] * metal for e in _ATMODELLER_ELEMENTS}
    budget["H"] = solar_H
    if "He" in budget:
        budget["He"] = solar_He
    if "C" in budget:
        budget["C"], budget["O"] = c_o_abundances(metal, params["C_to_O"],
                                                  _ATMODELLER_SOLAR["C"], _ATMODELLER_SOLAR["O"])
    budget = {e: jnp.broadcast_to(v, (nlay,)) for e, v in budget.items()}

    layer_params = parameters.update_state(temperature=T_lay, pressure=p_lay / bar)
    layer_params = layer_params.update_constraints(mass_constraints=budget, mass_units="moles")
    out = model.solver(layer_params, model.key, _ATMODELLER_GUESS)

    # Solution columns: log number of moles of each species, then log stabilities.
    log_n = out.solution[:, :_ATMODELLER_N_SPECIES]
    vmrs = jnp.exp(log_n - logsumexp(log_n, axis=-1, keepdims=True))
    vmrs = jnp.where(out.checked_solution.success[:, None], vmrs, jnp.nan)

    return {name: vmrs[:, i] for i, name in enumerate(species_names)}

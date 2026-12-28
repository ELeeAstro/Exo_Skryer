"""Vertical profiles of the gas volume mixing ratios."""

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


# Solar abundances: Amarsi & Grevesse (2026), present day, as in the FastChem grids
# log10 eps_X = log10(N_X / N_H) + 12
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
# Number per H atom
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

# H atoms in each RATE species
_RATE_H_ATOMS: dict[str, int] = {"H2O": 2, "CH4": 4, "CO": 0, "CO2": 0, "NH3": 3, "C2H2": 2, "C2H4": 4,
                                 "HCN": 1, "N2": 0, "H2": 2, "H": 1, "He": 0}

solar_H2 = solar_H/2.0
solar_He_H2 = solar_He/solar_H2

# C/O convention (physics.co_convention) of the [M/H] + C/O schemes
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
    """C and O per H atom for a metallicity 10^[M/H] and C/O ratio."""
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

# atmodeller cache
_ATMODELLER_MODEL = None          # EquilibriumModel
_ATMODELLER_PARAMS = None         # Parameters, one set per layer
_ATMODELLER_SPECIES: tuple = ()   # species names without _g
_ATMODELLER_N_SPECIES: int = 0
_ATMODELLER_ELEMENTS: tuple = ()
_ATMODELLER_GUESS = None          # (nlay, 2 n_species), NaN for the default initial guess

# easychem_jax cache
_EP_MODEL: EasyChemShortModel | None = None
_EP_SPECIES: tuple[str, ...] = ()
_EP_ELEMENTS: tuple[str, ...] = ()
_EP_SOLVER_CFG: dict[str, Any] = {}

# FastChem grid cache
_FC_GRID_MODEL: FastChemGridModel | None = None
_FC_GRID_SPECIES_OUT: tuple[str, ...] = ()
_FC_GRID_SPECIES_IDX: jnp.ndarray | None = None
_FC_GRID_SOLVER_MODE: str = "vmap"
_FC_GRID_UNMAPPED: tuple[str, ...] = ()
_FC_QUENCH_SPECIES: tuple[str, ...] = ()
# Species with a chemical timescale
_QUENCH_TIMESCALE_SPECIES = ("CO", "CH4", "CO2", "NH3", "HCN")


def load_fastchem_grid_cache(
    grid_path: str,
    species_out: list[str] | tuple[str, ...],
    solver_cfg: dict | None,
    species_map_override: dict[str, str] | None = None,
) -> None:
    """Load a FastChem grid for the needed species."""
    global _FC_GRID_MODEL, _FC_GRID_SPECIES_OUT, _FC_GRID_SPECIES_IDX, _FC_GRID_SOLVER_MODE, _FC_GRID_UNMAPPED

    # Read the species from the grid
    interp = str((solver_cfg or {}).get("interp", "pchip")).lower()
    model, resolved, missing = load_fastchem_grid_species(grid_path, species_out,
                                                          species_map_override=species_map_override,
                                                          interp=interp)
    if not resolved:
        raise ValueError(
            "No requested opacity species could be mapped to FastChem grid species. "
            f"Requested={list(species_out)}"
        )

    # Loop over the layers or do them all at once
    mode = str((solver_cfg or {}).get("mode", "vmap")).lower()
    if mode not in ("scan", "vmap"):
        raise ValueError("fastchem_grid_jax.solver.mode must be one of: scan, vmap")

    # Keep for the forward model
    _FC_GRID_SPECIES_OUT = tuple(resolved.keys())
    _FC_GRID_MODEL = model
    _FC_GRID_SPECIES_IDX = jnp.arange(len(_FC_GRID_SPECIES_OUT), dtype=jnp.int32)
    _FC_GRID_SOLVER_MODE = mode
    _FC_GRID_UNMAPPED = tuple(missing)


def is_fastchem_grid_cache_loaded() -> bool:
    """True if the FastChem grid is loaded."""
    return _FC_GRID_MODEL is not None


def get_fastchem_grid_cache_info() -> dict[str, Any]:
    """Species, axes and ranges of the loaded FastChem grid."""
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
    """Store the species to quench."""
    global _FC_QUENCH_SPECIES
    if not quench_species:
        raise ValueError("quench_approx.quench_species must be a non-empty list.")
    unknown = [sp for sp in quench_species if sp not in _QUENCH_TIMESCALE_SPECIES]
    if unknown:
        raise ValueError(
            f"quench_approx has no chemical timescale for {unknown}. "
            f"Available species: {list(_QUENCH_TIMESCALE_SPECIES)}."
        )
    _FC_QUENCH_SPECIES = tuple(quench_species)


def is_quench_approx_cache_loaded() -> bool:
    """True if the quenched species are set."""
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
    """Set up the easychem_jax model."""
    del nlay
    global _EP_MODEL, _EP_SPECIES, _EP_ELEMENTS, _EP_SOLVER_CFG

    # Check the species and elements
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

    # Load the thermochemical data
    b_seed = {e: 1.0 for e in (element_seq if element_seq is not None else ("H", "He", "C", "N", "O"))}
    _EP_MODEL = EasyChemShortModel.from_nasa9_dir(
        nasa9_dir,
        species=tuple(species_list),
        elements=element_seq,
        element_budgets=b_seed,
        P0_bar=float(p0_bar),
    )
    # Keep for the forward model
    _EP_SPECIES = tuple(_EP_MODEL.species)
    _EP_ELEMENTS = tuple(_EP_MODEL.elements)

    # Solver options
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
    """True if the easychem_jax model is loaded."""
    return _EP_MODEL is not None


def _element_budgets_from_params(params: Dict[str, jnp.ndarray]) -> jnp.ndarray:
    """Element abundances from M_to_H and C_to_O, in the order of _EP_ELEMENTS."""
    # Scale the metals, C and O follow the C/O convention
    metallicity = params["M_to_H"]
    co_ratio = params["C_to_O"]

    zscale = 10.0 ** metallicity
    C, O = c_o_abundances(zscale, co_ratio)

    # Abundances in the order of the solver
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


# Solar abundances for atmodeller, number per H atom
_ATMODELLER_SOLAR: dict[str, float] = SOLAR_AG26

# Settings allowed in the atmodeller.solver config block
ATMODELLER_SOLVER_KEYS: tuple[str, ...] = ("atol", "rtol", "max_steps", "max_starts", "jac", "best_so_far")


def load_atmodeller_cache(
    species_list: list[str],
    nlay: int,
    solver_kwargs: dict | None = None,
) -> None:
    """Set up the atmodeller equilibrium model.

    Parameters
    ----------
    species_list : list of str
        Gas species in atmodeller notation, e.g. H2O_g. The VMR names are without _g.
    nlay : int
        Number of layers.
    solver_kwargs : dict, optional
        Solver settings, keys in ATMODELLER_SOLVER_KEYS.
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

    # Only gas species
    not_gas = [s for s in species_list if not s.endswith("_g")]
    if not_gas:
        raise ValueError(
            f"atmodeller.species_network: only gas species (suffix '_g') are supported, got {not_gas}."
        )
    names = tuple(s.removesuffix("_g") for s in species_list)
    if len(set(names)) != len(names):
        raise ValueError(f"atmodeller.species_network has duplicate species: {list(species_list)}")
    # Create the species
    gas = []
    for name in names:
        try:
            gas.append(ChemicalSpecies.create_gas(name))
        except KeyError as exc:
            raise ValueError(f"atmodeller has no thermodynamic data for gas species '{name}_g'.") from exc

    # Check the solver options
    solver_kwargs = dict(solver_kwargs or {})
    unknown = sorted(set(solver_kwargs) - set(ATMODELLER_SOLVER_KEYS))
    if unknown:
        raise ValueError(f"Unknown atmodeller solver setting(s) {unknown}; allowed: {list(ATMODELLER_SOLVER_KEYS)}.")

    # Elements in the species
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

    # Solver for all layers
    params = Parameters(
        state,
        mass_constraints={e: np.full(nlay, _ATMODELLER_SOLAR[e]) for e in elements},
        mass_units="moles",
        solver_parameters=SolverParameters(**solver_kwargs),
    )
    # Same species order as in the config
    model_names = tuple(s.removesuffix("_g") for s in params.species_names)
    if len(model_names) != len(names):
        raise RuntimeError(f"atmodeller species {params.species_names} do not match the network {species_list}.")

    # Keep for the forward model
    _ATMODELLER_MODEL = EquilibriumModel(params)
    _ATMODELLER_PARAMS = params
    _ATMODELLER_SPECIES = names
    _ATMODELLER_N_SPECIES = len(names)
    _ATMODELLER_ELEMENTS = tuple(elements)
    # NaN gives the initial guess of atmodeller
    _ATMODELLER_GUESS = jnp.full((nlay, 2 * len(names)), jnp.nan, dtype=jnp.float64)


def is_atmodeller_cache_loaded() -> bool:
    """True if the atmodeller model is loaded."""
    return _ATMODELLER_MODEL is not None


def get_atmodeller_cache():
    """atmodeller model, parameters and species names."""
    if _ATMODELLER_MODEL is None:
        raise RuntimeError(
            "Atmodeller cache not loaded. Call load_atmodeller_cache() before using CE_atmodeller."
        )
    return _ATMODELLER_MODEL, _ATMODELLER_PARAMS, _ATMODELLER_SPECIES


def constant_vmr(species_order: tuple[str, ...]):
    """Kernel for constant VMR profiles, from log_10_f_<species>.

    The rest of the gas is H2 and He at the solar He/H ratio, and H if log_10_H_over_H2 is given.
    """
    # Names of the parameters
    param_keys = tuple(f"log_10_f_{s}" for s in species_order)

    def _constant_vmr_kernel(p_lay, T_lay, params, nlay):
        """VMRs, the same in every layer."""
        del p_lay, T_lay

        # Trace species, the rest is H2 and He
        values = [10.0 ** params[k] for k in param_keys]
        trace = jnp.stack(values, axis=0) if values else jnp.zeros((0,), dtype=jnp.float64)
        background = 1.0 - jnp.sum(trace) if values else 1.0
    # NaN if there is no room for H2 and He, so that the likelihood rejects the point
        background = jnp.where(background > 0.0, background, jnp.nan)

        vmr = {s: jnp.full((nlay,), trace[i]) for i, s in enumerate(species_order)}
        # Split the filler in H2, He and H, with H/H2 = r and He/H = solar
        if "log_10_H_over_H2" in params:
            r = 10.0 ** params["log_10_H_over_H2"]
        else:
            r = jnp.asarray(0.0, dtype=background.dtype)
        r = jnp.maximum(r, 0.0)

        # H nuclei N_H: H2 = N_H / (2 + r), H = r H2, He = solar_He N_H
        denom = solar_He + (1.0 + r) / (2.0 + r)
        N_H = background / denom
        H2 = N_H / (2.0 + r)
        H = r * H2
        He = solar_He * N_H
        # Same value in every layer
        vmr["H2"] = jnp.full((nlay,), H2)
        vmr["He"] = jnp.full((nlay,), He)
        if "log_10_H_over_H2" in params:
            vmr["H"] = jnp.full((nlay,), H)
        return vmr

    return _constant_vmr_kernel


def constant_vmr_clr(species_order: tuple[str, ...], use_log10_vmr: bool = False):
    """Kernel for constant VMR profiles, from centred log-ratio (CLR) parameters.

    VMR_i = exp(z_i) / (1 + sum_j exp(z_j)), with z = 0 for the H2 + He filler, so the sum is always 1.

    Parameters
    ----------
    species_order : tuple of str
        Trace species.
    use_log10_vmr : bool
        Use log_10_f_<species> parameters, converted to CLR, instead of clr_<species>.
    """
    # Names of the parameters
    if use_log10_vmr:
        param_keys = tuple(f"log_10_f_{s}" for s in species_order)
    else:
        param_keys = tuple(f"clr_{s}" for s in species_order)

    # Mean molecular weight, with and without H
    n_trace = len(species_order)
    packed_mu_species_no_h = tuple(dict.fromkeys((*species_order, "H2", "He")))
    packed_mu_species_with_h = tuple(dict.fromkeys((*species_order, "H2", "He", "H")))
    compute_mu_fast_no_h = build_compute_mu(packed_mu_species_no_h)
    compute_mu_fast_with_h = build_compute_mu(packed_mu_species_with_h)

    # Read the parameters in a fixed order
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
        """VMRs from the centred log-ratios, the same in every layer."""
        del p_lay, T_lay

        # No trace species
        if n_trace == 0:
            background = jnp.asarray(1.0)
            vmr = {}
        else:
            if use_log10_vmr:
                # z_i = log(VMR_i / VMR_filler)
                log10_vmrs = _pack_param_values(params)
                vmrs = 10.0 ** log10_vmrs

                filler = jnp.maximum(1.0 - jnp.sum(vmrs), 1e-10)

                z_vals = jnp.log(vmrs) - jnp.log(filler)
            else:
                z_vals = _pack_param_values(params)

            # log(1 + sum_j exp(z_j))
            log_sum_exp_z = jax.scipy.special.logsumexp(z_vals)
            log_denom = jnp.logaddexp(0.0, log_sum_exp_z)

            trace = jnp.exp(z_vals - log_denom)

            background = jnp.exp(-log_denom)

            vmr = {s: jnp.full((nlay,), trace[i]) for i, s in enumerate(species_order)}

        # Split the filler in H2, He and H, with H/H2 = r and He/H = solar
        if "log_10_H_over_H2" in params:
            r = 10.0 ** params["log_10_H_over_H2"]
        else:
            r = jnp.asarray(0.0, dtype=background.dtype)
        r = jnp.maximum(r, 0.0)

        # Split into H2, H and He
        denom = solar_He + (1.0 + r) / (2.0 + r)
        N_H = background / denom
        H2 = N_H / (2.0 + r)
        H = r * H2
        He = solar_He * N_H
        # Same value in every layer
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
    """Same as constant_vmr."""
    return constant_vmr(species_order)


def CE_fastchem_grid_jax(
    p_lay: jnp.ndarray,
    T_lay: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
    nlay: int,
) -> Dict[str, jnp.ndarray]:
    """FastChem equilibrium abundances, interpolated from a grid.

    Parameters: M_to_H and C_to_O, or M_to_H, C_to_H and O_to_H [dex], depending on the grid.
    """
    del nlay
    if _FC_GRID_MODEL is None or _FC_GRID_SPECIES_IDX is None:
        raise RuntimeError(
            "FastChem-grid cache not loaded. "
            "Call load_fastchem_grid_cache() before using CE_fastchem_grid_jax."
        )

    # Composition parameters
    comp = fc_comp_values_from_params(_FC_GRID_MODEL, params)
    p_lay_bar = p_lay / bar

    # Interpolate the grid
    if _FC_GRID_SOLVER_MODE == "scan":
        vmr_matrix, mmw_lay = interpolate_fc_profile_scan(
            _FC_GRID_MODEL, T_lay, p_lay_bar, comp, _FC_GRID_SPECIES_IDX
        )
    else:
        vmr_matrix, mmw_lay = interpolate_fc_profile_vmap(
            _FC_GRID_MODEL, T_lay, p_lay_bar, comp, _FC_GRID_SPECIES_IDX
        )

    # Dictionary of VMRs, and the mean molecular weight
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
    """Same as CE_fastchem_grid_jax."""
    return CE_fastchem_grid_jax(p_lay, T_lay, params, nlay)


# Old name
chemical_equilibrium = CE_fastchem_grid_jax


def CE_rate_jax(
    p_lay: jnp.ndarray,
    T_lay: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
    nlay: int,
) -> Dict[str, jnp.ndarray]:
    """Chemical equilibrium with the RATE solver.

    Parameters
    ----------
    p_lay : `~jax.numpy.ndarray`, shape (nlay,)
        Layer pressure [dyne cm-2].
    T_lay : `~jax.numpy.ndarray`, shape (nlay,)
        Layer temperature [K].
    params : dict
        M_to_H [dex] and C_to_O.

    Returns
    -------
    dict
        Volume mixing ratio (nlay,) of each species.
    """
    del nlay

    thermo = get_nasa9_cache()

    metallicity = params['M_to_H']
    CO_ratio = params['C_to_O']

    # Elemental abundances per H atom
    N = solar_N * (10.0 ** metallicity)
    C, O = c_o_abundances(10.0 ** metallicity, CO_ratio)

    rate = RateJAX(thermo=thermo, C=C, N=N, O=O, fHe=solar_He)

    vmr_lay = rate.solve_profile(T_lay, p_lay / bar)

    # Add Na and K at their elemental abundance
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
    """Chemical equilibrium with the EasyChem SHORT solver, parameters M_to_H [dex] and C_to_O.

    Layers that do not converge are NaN, or an error with solver.throw.
    """
    del nlay
    if _EP_MODEL is None:
        raise RuntimeError(
            "EasyChem cache not loaded. "
            "Call load_element_potentials_cache() before using CE_easychem_jax."
        )

    # Element abundances
    b = _element_budgets_from_params(params)
    inp = replace(_EP_MODEL.inputs, b=b)

    # Solver options
    p_bar = p_lay / bar
    mode = str(_EP_SOLVER_CFG.get("mode", "scan")).lower()
    max_steps = int(_EP_SOLVER_CFG.get("max_steps", 64))
    tol = float(_EP_SOLVER_CFG.get("tol", 1.0e-11))
    throw = bool(_EP_SOLVER_CFG.get("throw", False))
    relax_limit = float(_EP_SOLVER_CFG.get("relax_limit", 0.75))

    # Solve all layers
    if mode == "vmap":
        _packed_prof, y_prof, _n_prof, result_prof = solve_profile_vmap(
            T_lay, p_bar, inp, max_steps=max_steps, tol=tol, relax_limit=relax_limit
        )
    else:
        _packed_prof, y_prof, _n_prof, result_prof = solve_profile_scan(
            T_lay, p_bar, inp, state_init=None, max_steps=max_steps, tol=tol, relax_limit=relax_limit
        )

    # NaN if a layer did not converge
    failed = result_prof != 0
    if throw:
        y_prof = eqx.error_if(
            y_prof,
            jnp.any(failed),
            "EasyChem SHORT CE solve failed to converge in at least one layer. "
            "Increase solver.max_steps, relax solver.tol, or set solver.throw=false "
            "to return NaNs for failed layers.",
        )

    # Normalise the VMRs
    y_prof = jnp.clip(y_prof, 0.0, jnp.inf)
    y_sum = jnp.sum(y_prof, axis=1, keepdims=True)
    vmr_arr = y_prof / jnp.maximum(y_sum, 1e-300)
    vmr_arr = jnp.where(failed[:, None], jnp.nan, vmr_arr)
    return {sp: vmr_arr[:, i] for i, sp in enumerate(_EP_SPECIES)}


def _chemical_timescale(species: str, T_K: jnp.ndarray, p_bar: jnp.ndarray, m: jnp.ndarray) -> jnp.ndarray:
    """Chemical timescale [s] (Zahnle & Marley 2014), m is the metallicity relative to solar."""
    # CO and CH4
    if species == "CO" or species == "CH4":
        tq1 = 1.5e-6 * (p_bar ** -1.0) * (m ** -0.7) * jnp.exp(42000.0 / T_K)
        tq2 = 40.0 * (p_bar ** -2.0) * jnp.exp(25000.0 / T_K)
        return 1.0 / (1.0 / tq1 + 1.0 / tq2)

    # NH3
    if species == "NH3":
        return 1.0e-7 * (p_bar ** -1.0) * jnp.exp(52000.0 / T_K)

    # HCN
    if species == "HCN":
        return 1.5e-4 * (p_bar ** -1.0) * (m ** -0.7) * jnp.exp(36000.0 / T_K)

    # CO2
    if species == "CO2":
        return 1.0e-10 * (p_bar ** -0.5) * jnp.exp(38000.0 / T_K)

    raise ValueError(f"No chemical timescale for species '{species}'.")


def _mixing_timescale(
    T_K: jnp.ndarray,
    p_bar: jnp.ndarray,
    Kzz: jnp.ndarray,
    mu_bar: jnp.ndarray,
    g: float,
) -> jnp.ndarray:
    """Vertical mixing timescale H^2 / Kzz [s], T [K], Kzz [cm2 s-1], mu [g mol-1], g [cm s-2]."""
    del p_bar
    H = (kb * T_K) / (mu_bar * amu * g)  # [cm]
    tau_mix = (H ** 2) / jnp.maximum(Kzz, 1e-30)  # [s]

    return tau_mix


def _quench_position(tau_chem: jnp.ndarray, tau_mix: jnp.ndarray):
    """Quench point as a fractional layer index s (layer 0 is the bottom), layers above s are quenched.

    s is where tau_chem = tau_mix, linear in log(tau_chem / tau_mix) between the layers, so the
    abundances change smoothly with the parameters.
    """
    d = jnp.log(jnp.maximum(tau_chem, 1e-300)) - jnp.log(jnp.maximum(tau_mix, 1e-300))
    mask = d > 0.0
    has_quench = jnp.any(mask)
    k = jnp.argmax(mask)
    # Layers around the quench point, (0, 1) if the bottom layer is already quenched
    hi = jnp.where(k > 0, k, 1)
    lo = hi - 1
    den = d[hi] - d[lo]
    ok = den > 0.0
    # Position between them, by linear interpolation
    s = lo - d[lo] / jnp.where(ok, den, 1.0)
    s = jnp.where(ok, s, k - 1.0)
    s = jnp.where(k > 0, s, jnp.clip(s, -1.0, 0.0))
    return has_quench, s


def _log_interp_at(v: jnp.ndarray, s: jnp.ndarray) -> jnp.ndarray:
    """Profile at a fractional layer index, log-linear."""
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
    """Equilibrium VMR below the quench point, constant above it."""
    has_quench, s = _quench_position(tau_chem, tau_mix)
    vmr_q = _log_interp_at(vmr_eq, s)

    layer_indices = jnp.arange(vmr_eq.size)
    vmr_frozen = jnp.where(layer_indices > s, vmr_q, vmr_eq)

    return jnp.where(has_quench, vmr_frozen, vmr_eq)


def _co2_quench_special(
    T_lay: jnp.ndarray,
    p_lay_bar: jnp.ndarray,
    vmr: Dict[str, jnp.ndarray],
    tau_mix: jnp.ndarray,
    m: jnp.ndarray,
) -> jnp.ndarray:
    """Quenched CO2 profile (Wogan et al. 2025).

    1. below the CO quench point: chemical equilibrium
    2. between the CO and CO2 quench points: K_eq(T) CO H2O / H2 with the quenched CO,
       K_eq = 18.3 exp(-2376/T - (932/T)^2)
    3. above the CO2 quench point: constant
    """
    # CO2 in equilibrium with CO and H2O
    K_eq_all = 18.3 * jnp.exp(-2376.0 / T_lay - (932.0 / T_lay) ** 2)
    f_CO2_keq = jnp.clip(
        K_eq_all * ((vmr["CO"] * vmr["H2O"]) / jnp.maximum(vmr["H2"], 1e-30)),
        0.0, 1.0,
    )

    # CO quench point
    tau_chem_co = _chemical_timescale("CO", T_lay, p_lay_bar, m)
    has_co_quench, s_co = _quench_position(tau_chem_co, tau_mix)
    s_co = jnp.where(has_co_quench, s_co, -1.0)

    # CO2 quench point
    tau_chem_co2 = _chemical_timescale("CO2", T_lay, p_lay_bar, m)
    has_co2_quench, s_co2 = _quench_position(tau_chem_co2, tau_mix)

    f_CO2_frozen = _log_interp_at(f_CO2_keq, s_co2)

    layer_indices = jnp.arange(T_lay.shape[0])
    w_keq = jnp.clip(layer_indices - s_co, 0.0, 1.0)  # 0 in region 1, 1 in region 2 and 3
    profile = (1.0 - w_keq) * vmr["CO2"] + w_keq * f_CO2_keq
    profile = jnp.where(layer_indices > s_co2, f_CO2_frozen, profile)
    return jnp.where(has_co2_quench, profile, vmr["CO2"])


def quench_approx(
    p_lay: jnp.ndarray,
    T_lay: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
    nlay: int,
) -> Dict[str, jnp.ndarray]:
    """FastChem equilibrium abundances with quenching of the species in quench_approx.quench_species.

    Parameters
    ----------
    p_lay : `~jax.numpy.ndarray`, shape (nlay,)
        Layer pressure [dyne cm-2].
    T_lay : `~jax.numpy.ndarray`, shape (nlay,)
        Layer temperature [K].
    params : dict
        Composition parameters of the grid, log_10_g [cm s-2] and log_10_Kzz [cm2 s-1] (or a Kzz_lay profile).

    Returns
    -------
    dict
        Volume mixing ratio (nlay,) of each species, and the mean molecular weight __mu_lay__.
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

    # Composition parameters
    comp = fc_comp_values_from_params(_FC_GRID_MODEL, params)
    # Kzz from a profile file or the parameter
    Kzz = params["Kzz_lay"] if "Kzz_lay" in params else 10.0 ** params["log_10_Kzz"]
    g = 10.0 ** params["log_10_g"]
    # Metallicity relative to solar
    m = 10.0 ** params["M_to_H"]
    p_lay_bar = p_lay / bar

    # Chemical equilibrium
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

    # Quench the listed species
    tau_mix = _mixing_timescale(T_lay, p_lay_bar, Kzz, mu_bar, g)

    vmr_out = {}
    for sp, vmr_prof in vmr_eq.items():
        if sp in _FC_QUENCH_SPECIES:
            tau_chem = _chemical_timescale(sp, T_lay, p_lay_bar, m)
            vmr_out[sp] = _apply_quench_single(vmr_prof, tau_chem, tau_mix)
        else:
            vmr_out[sp] = vmr_prof

    # CO2 depends on the quenched CO
    if "CO2" in _FC_QUENCH_SPECIES and {"CO", "H2O", "H2", "CO2"}.issubset(vmr_out.keys()):
        vmr_out["CO2"] = _co2_quench_special(T_lay, p_lay_bar, vmr_out, tau_mix, m)

    # Mean molecular weight of the grid, corrected for the quenched species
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
    """Chemical equilibrium with atmodeller.

    H and He are at solar, other elements scale with M_to_H, C and O follow physics.co_convention.
    Layers that do not converge are NaN, so that the likelihood rejects the point.

    Parameters
    ----------
    p_lay : `~jax.numpy.ndarray`, shape (nlay,)
        Layer pressure [dyne cm-2].
    T_lay : `~jax.numpy.ndarray`, shape (nlay,)
        Layer temperature [K].
    params : dict
        M_to_H [dex] and C_to_O.
    nlay : int
        Number of layers.

    Returns
    -------
    dict
        Volume mixing ratio (nlay,) of each species.
    """
    model, parameters, species_names = get_atmodeller_cache()

    # Element abundances
    metal = 10.0 ** params["M_to_H"]
    budget = {e: _ATMODELLER_SOLAR[e] * metal for e in _ATMODELLER_ELEMENTS}
    budget["H"] = solar_H
    if "He" in budget:
        budget["He"] = solar_He
    if "C" in budget:
        budget["C"], budget["O"] = c_o_abundances(metal, params["C_to_O"],
                                                  _ATMODELLER_SOLAR["C"], _ATMODELLER_SOLAR["O"])
    budget = {e: jnp.broadcast_to(v, (nlay,)) for e, v in budget.items()}

    # Solve all layers
    layer_params = parameters.update_state(temperature=T_lay, pressure=p_lay / bar)
    layer_params = layer_params.update_constraints(mass_constraints=budget, mass_units="moles")
    out = model.solver(layer_params, model.key, _ATMODELLER_GUESS)

    # Columns are log number of each species, then the stabilities
    log_n = out.solution[:, :_ATMODELLER_N_SPECIES]
    vmrs = jnp.exp(log_n - logsumexp(log_n, axis=-1, keepdims=True))
    vmrs = jnp.where(out.checked_solution.success[:, None], vmrs, jnp.nan)

    return {name: vmrs[:, i] for i, name in enumerate(species_names)}

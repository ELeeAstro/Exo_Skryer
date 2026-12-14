"""
build_chem.py
=============
"""

from __future__ import annotations

import re

import importlib.util
from pathlib import Path
from typing import Iterable, Any

from .limb_asymmetry import is_internal_parameter_name, split_limb_tag

__all__ = [
    'infer_trace_species',
    'infer_log10_vmr_keys',
    'infer_clr_keys',
    'validate_log10_vmr_params',
    'validate_clr_params',
    'clr_samples_to_vmr',
    'prepare_chemistry_kernel',
    'init_chemistry',
    'load_nasa9',
    'init_fastchem_grid',
    'init_element_potentials',
    'init_atmodeller',
    'init_chemulator',
    'init_quench_approx',
    'load_nasa9_if_needed',
    'init_fastchem_grid_if_needed',
    'init_element_potentials_if_needed',
    'init_atmodeller_if_needed',
    'init_quench_approx_if_needed',
]




# Settings each chemistry cache was built with. A cache is reused only when the new config gives the
# same key; otherwise it is reloaded (building a second model with other species, grids or solver
# settings in the same process used to silently reuse the first model's cache).
_CACHE_KEYS: dict[str, Any] = {}


def _freeze(obj: Any) -> Any:
    """Hashable, comparable form of a config block (namespaces, dicts, lists, scalars)."""
    if isinstance(obj, dict):
        return tuple(sorted((str(k), _freeze(v)) for k, v in obj.items()))
    if hasattr(obj, "__dict__") and not isinstance(obj, type):
        return _freeze(vars(obj))
    if isinstance(obj, (list, tuple)):
        return tuple(_freeze(v) for v in obj)
    return obj


def _reuse_cache(name: str, loaded: bool, key: Any) -> bool:
    """True if cache ``name`` is loaded with the same settings (``key``); reports a reload otherwise."""
    if loaded and _CACHE_KEYS.get(name) == key:
        print(f"[info] {name} cache already loaded (same settings)")
        return True
    if loaded:
        print(f"[info] {name} cache loaded with other settings: reloading")
    return False

def _grid_available(path: Path) -> bool:
    """The grid file exists, or (for a .npz) its .zarr.zip version next to it (which the loader uses)."""
    return path.exists() or (path.suffix == ".npz" and path.with_name(path.name[:-4] + ".zarr.zip").exists())

def _extract_species_list(block) -> list[str]:
    if not block:
        return []
    if isinstance(block, bool):
        return []
    names: list[str] = []
    try:
        iterator = iter(block)
    except TypeError:
        iterator = iter((block,))
    for item in iterator:
        name = getattr(item, "species", item)
        names.append(str(name).strip())
    return names


def _append_unique(seq: list[str], name: str) -> None:
    name = str(name).strip()
    if not name:
        return
    if name not in seq:
        seq.append(name)


def infer_trace_species(
    cfg,
    line_opac_scheme_str: str,
    ray_opac_scheme_str: str,
    cia_opac_scheme_str: str,
    special_opac_scheme_str: str,
) -> tuple[str, ...]:
    required: list[str] = []

    def add_many(names: Iterable[str]) -> None:
        for n in names:
            _append_unique(required, n)

    if line_opac_scheme_str.lower() == "os":
        add_many(_extract_species_list(getattr(cfg.opac, "line", None)))
    elif line_opac_scheme_str.lower() == "ck":
        ck_mode = getattr(cfg.opac, "ck", None)
        if isinstance(ck_mode, bool):
            ck_block = getattr(cfg.opac, "line", None)
        else:
            ck_block = ck_mode
        add_many(_extract_species_list(ck_block))

    if ray_opac_scheme_str.lower() in ("os", "ck"):
        add_many(_extract_species_list(getattr(cfg.opac, "ray", None)))

    if cia_opac_scheme_str.lower() in ("os", "ck"):
        for cia_name in _extract_species_list(getattr(cfg.opac, "cia", None)):
            if cia_name == "H-":
                # H- is treated as special opacity (bound-free/free-free), not a CIA pair.
                continue
            parts = cia_name.split("-")
            if len(parts) == 2:
                # CIA pairs that include atomic hydrogen should not force H to be a
                # retrieved trace VMR; in constant-VMR modes H is derived from the
                # filler via log_10_H_over_H2.
                for p in (parts[0], parts[1]):
                    if p in ("H2", "He", "H"):
                        continue
                    _append_unique(required, p)

    if special_opac_scheme_str.lower() not in ("none", "off", "false", "0"):
        opac_cfg = getattr(cfg, "opac", None)
        special_cfg = getattr(opac_cfg, "special", None) if opac_cfg is not None else None

        hm_enabled = False
        hm_bf = True
        hm_ff = False

        # New config: cfg.opac.special includes species='H-' with optional bf/ff toggles
        if special_cfg not in (None, "None", "none", False):
            hm_enabled = True
            if not isinstance(special_cfg, bool):
                try:
                    iterator = iter(special_cfg)
                except TypeError:
                    iterator = iter((special_cfg,))
                for item in iterator:
                    name = getattr(item, "species", item)
                    if str(name).strip() != "H-":
                        continue
                    hm_bf = bool(getattr(item, "bf", hm_bf))
                    hm_ff = bool(getattr(item, "ff", hm_ff))
                    hm_enabled = True
                    break

        # Back-compat: cfg.opac.cia includes H- (treated as bf only unless ff flag set)
        if not hm_enabled:
            cia_cfg = getattr(opac_cfg, "cia", None) if opac_cfg is not None else None
            if cia_cfg not in (None, "None", "none", False):
                try:
                    iterator = iter(cia_cfg)
                except TypeError:
                    iterator = iter((cia_cfg,))
                for item in iterator:
                    name = getattr(item, "species", item)
                    if str(name).strip() != "H-":
                        continue
                    hm_enabled = True
                    hm_bf = True
                    hm_ff = bool(getattr(item, "ff", hm_ff))
                    break

        if hm_enabled and hm_bf:
            _append_unique(required, "H-")
        # For H- free-free: electrons and atomic-H are handled via separate
        # retrieved proxies (ne/n_tot and H/H2), not via the VMR machinery.

    # H2/He are always filler species, and atomic H is derived from the filler
    # when needed via the dedicated log_10_H_over_H2 parameter.
    trace_species = tuple(s for s in required if s not in ("H2", "He", "H"))
    return trace_species


def infer_active_opacity_species(cfg) -> tuple[str, ...]:
    """Infer active chemistry species directly required by configured opacities."""
    required: list[str] = []

    def add(name: str) -> None:
        _append_unique(required, name)

    def add_many(names: Iterable[str]) -> None:
        for n in names:
            add(n)

    line_mode = str(getattr(getattr(cfg, "physics", None), "opac_line", "none")).lower()
    if line_mode in ("os", "ck"):
        if line_mode == "ck":
            ck_cfg = getattr(getattr(cfg, "opac", None), "ck", None)
            block = getattr(cfg.opac, "line", None) if isinstance(ck_cfg, bool) else ck_cfg
            add_many(_extract_species_list(block))
        else:
            add_many(_extract_species_list(getattr(cfg.opac, "line", None)))

    ray_mode = str(getattr(getattr(cfg, "physics", None), "opac_ray", "none")).lower()
    if ray_mode in ("os", "ck"):
        add_many(_extract_species_list(getattr(cfg.opac, "ray", None)))

    cia_mode = str(getattr(getattr(cfg, "physics", None), "opac_cia", "none")).lower()
    if cia_mode in ("os", "ck"):
        for cia_name in _extract_species_list(getattr(cfg.opac, "cia", None)):
            if cia_name == "H-":
                continue
            parts = cia_name.split("-")
            if len(parts) == 2:
                add(parts[0])
                add(parts[1])

    special_mode = str(getattr(getattr(cfg, "physics", None), "opac_special", "none")).lower()
    if special_mode not in ("none", "off", "false", "0"):
        special_cfg = getattr(getattr(cfg, "opac", None), "special", None)
        hm_enabled = False
        hm_bf = True
        hm_ff = False
        if special_cfg not in (None, "None", "none", False):
            try:
                iterator = iter(special_cfg) if not isinstance(special_cfg, bool) else iter(())
            except TypeError:
                iterator = iter((special_cfg,))
            for item in iterator:
                spec = str(getattr(item, "species", item))
                if spec != "H-":
                    continue
                hm_enabled = True
                hm_bf = bool(getattr(item, "bf", hm_bf))
                hm_ff = bool(getattr(item, "ff", hm_ff))
                break
        if hm_enabled and hm_bf:
            add("H-")
        if hm_enabled and hm_ff:
            add("H")
            add("e-")

    return tuple(required)


def _special_hminus_requirements(cfg) -> tuple[bool, bool]:
    """Return (need_bf, need_ff) from physics/opac special configuration."""
    special_mode = str(getattr(getattr(cfg, "physics", None), "opac_special", "none")).lower()
    if special_mode in ("none", "off", "false", "0"):
        return False, False

    need_bf = False
    need_ff = False
    special_cfg = getattr(getattr(cfg, "opac", None), "special", None)
    if special_cfg not in (None, "None", "none", False):
        try:
            iterator = iter(special_cfg) if not isinstance(special_cfg, bool) else iter(())
        except TypeError:
            iterator = iter((special_cfg,))
        for item in iterator:
            spec = str(getattr(item, "species", item))
            if spec != "H-":
                continue
            need_bf = bool(getattr(item, "bf", True))
            need_ff = bool(getattr(item, "ff", False))
            return need_bf, need_ff

    # Backward-compatible behavior: if special is enabled but no explicit H- row,
    # treat bf as enabled by default.
    return True, False


def infer_log10_vmr_keys(trace_species: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(f"log_10_f_{s}" for s in trace_species)


def infer_clr_keys(trace_species: tuple[str, ...]) -> tuple[str, ...]:
    """Return CLR parameter keys for each trace species.

    Parameters
    ----------
    trace_species : tuple of str
        Ordered tuple of trace species names.

    Returns
    -------
    tuple of str
        Parameter keys with ``clr_`` prefix, e.g. ``('clr_H2O', 'clr_CO')``.
    """
    return tuple(f"clr_{s}" for s in trace_species)


def _cfg_param_base_names(cfg) -> set[str]:
    """Return config parameter names with any transit_1_5d limb tag stripped."""
    base_names: set[str] = set()
    for p in getattr(cfg, "params", []):
        name = str(getattr(p, "name", ""))
        if not name or is_internal_parameter_name(name):
            continue
        base, _tag = split_limb_tag(name)
        base_names.add(base)
    return base_names


def validate_log10_vmr_params(cfg, trace_species: tuple[str, ...]) -> None:
    cfg_param_names = _cfg_param_base_names(cfg)
    missing = [s for s in trace_species if f"log_10_f_{s}" not in cfg_param_names]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(
            f"Missing required VMR parameters for: {joined}. "
            f"Add `log_10_f_<species>` entries to cfg.params."
        )


def validate_clr_params(cfg, trace_species: tuple[str, ...]) -> bool:
    """Validate that abundance parameters are present for CLR mode.

    This function accepts either CLR parameters (``clr_<species>``) or traditional
    log10 VMR parameters (``log_10_f_<species>``). When log10 VMR parameters are
    used, they will be converted to CLR coordinates internally via softmax, which
    acts as a soft constraint ensuring valid atmospheric composition.

    Parameters
    ----------
    cfg : config object
        Configuration object containing params list.
    trace_species : tuple of str
        Ordered tuple of trace species names.

    Returns
    -------
    bool
        True if using log_10_f_* parameters, False if using clr_* parameters.

    Raises
    ------
    ValueError
        If neither parameter style is found, or if mixing both styles.
    """
    cfg_param_names = _cfg_param_base_names(cfg)

    # Check which parameter style is being used
    has_clr = any(f"clr_{s}" in cfg_param_names for s in trace_species)
    has_log10 = any(f"log_10_f_{s}" in cfg_param_names for s in trace_species)

    if has_clr and has_log10:
        raise ValueError(
            "Cannot mix clr_* and log_10_f_* parameters. "
            "Use either CLR parameters (clr_H2O, clr_CO, ...) "
            "or log10 VMR parameters (log_10_f_H2O, log_10_f_CO, ...)"
        )

    if has_clr:
        # Validate all CLR parameters are present
        missing = [s for s in trace_species if f"clr_{s}" not in cfg_param_names]
        if missing:
            joined = ", ".join(missing)
            raise ValueError(
                f"Missing required CLR parameters for: {joined}. "
                f"Add `clr_<species>` entries to cfg.params."
            )
        return False  # Using native CLR parameters

    if has_log10:
        # Validate all log10 VMR parameters are present
        missing = [s for s in trace_species if f"log_10_f_{s}" not in cfg_param_names]
        if missing:
            joined = ", ".join(missing)
            raise ValueError(
                f"Missing required VMR parameters for: {joined}. "
                f"Add `log_10_f_<species>` entries to cfg.params."
            )
        return True  # Using log10 VMR parameters, will convert internally

    # Neither style found
    raise ValueError(
        f"No abundance parameters found for species: {', '.join(trace_species)}. "
        f"Add either `clr_<species>` or `log_10_f_<species>` entries to cfg.params."
    )


def clr_samples_to_vmr(
    samples_dict: dict[str, "np.ndarray"],
    species: tuple[str, ...] | list[str],
) -> dict[str, "np.ndarray"]:
    """Convert CLR posterior samples to physical VMR (and log10 VMR) columns.

    Applies the same softmax inverse as ``constant_vmr_clr`` but operates on
    NumPy arrays of posterior samples rather than JAX scalars.

    Parameters
    ----------
    samples_dict : dict[str, np.ndarray]
        Posterior samples keyed by parameter name.  Must contain
        ``clr_<species>`` for every species in *species*.
    species : tuple or list of str
        Ordered trace species names (e.g. ``('H2O', 'CO', 'CO2')``).

    Returns
    -------
    derived : dict[str, np.ndarray]
        New columns ready to merge into the samples dictionary:

        - ``log_10_f_<species>`` : log10(VMR) for each trace species
        - ``f_<species>``        : linear VMR for each trace species
        - ``f_H2_He``            : combined H2+He filler fraction
    """
    import numpy as np
    from scipy.special import logsumexp as _logsumexp

    species = tuple(species)
    n_samples = len(samples_dict[f"clr_{species[0]}"])

    # (N_samples, N_species) matrix of CLR values
    z = np.column_stack([samples_dict[f"clr_{s}"] for s in species])

    # Prepend z_filler = 0 column → (N_samples, N_species + 1)
    z_all = np.concatenate([np.zeros((n_samples, 1)), z], axis=1)

    # Softmax: VMR_i = exp(z_i) / sum(exp(z_j))
    log_denom = _logsumexp(z_all, axis=1, keepdims=True)
    vmr_all = np.exp(z_all - log_denom)

    # First column is filler, rest are trace species (same order as input)
    derived: dict[str, np.ndarray] = {}
    derived["f_H2_He"] = vmr_all[:, 0]

    for i, s in enumerate(species):
        vmr_i = vmr_all[:, i + 1]
        derived[f"f_{s}"] = vmr_i
        derived[f"log_10_f_{s}"] = np.log10(np.maximum(vmr_i, 1e-300))

    return derived


def prepare_chemistry_kernel(cfg, chemistry_kernel, opacity_schemes: dict):
    """Prepare and validate chemistry kernel with inferred species.

    This function infers the required trace species from the opacity configuration,
    validates that necessary parameters are present, and returns an optimized
    chemistry kernel ready for use in the forward model.

    Parameters
    ----------
    cfg : config object
        Configuration object containing params and opac settings.
    chemistry_kernel : callable
        The base chemistry kernel function from vert_chem (e.g., constant_vmr,
        CE_fastchem_jax, CE_rate_jax).
    opacity_schemes : dict
        Dictionary containing opacity scheme strings with keys:
        'line_opac', 'ray_opac', 'cia_opac', 'special_opac'.

    Returns
    -------
    chemistry_kernel : callable
        The prepared chemistry kernel, potentially optimized for JIT compilation.
    trace_species : tuple of str
        Tuple of trace species names inferred from the opacity configuration.
    """
    from .vert_chem import constant_vmr, constant_vmr_clr

    # Infer required species from opacity configuration
    trace_species = infer_trace_species(
        cfg,
        line_opac_scheme_str=opacity_schemes['line_opac'],
        ray_opac_scheme_str=opacity_schemes['ray_opac'],
        cia_opac_scheme_str=opacity_schemes['cia_opac'],
        special_opac_scheme_str=opacity_schemes['special_opac'],
    )

    # If configured opacities require atomic H (CIA H2-H / He-H pairs, or H- ff),
    # constant-VMR chemistry derives H from the H2+He filler using log_10_H_over_H2.
    need_atomic_h = False
    opac_cfg = getattr(cfg, "opac", None)
    cia_names = _extract_species_list(getattr(opac_cfg, "cia", None) if opac_cfg is not None else None)
    for name in cia_names:
        parts = str(name).strip().split("-")
        if len(parts) == 2 and "H" in parts and "H-" not in parts:
            need_atomic_h = True
            break
    if not need_atomic_h:
        special_cfg = getattr(opac_cfg, "special", None) if opac_cfg is not None else None
        if special_cfg not in (None, "None", "none", False):
            try:
                iterator = iter(special_cfg) if not isinstance(special_cfg, bool) else iter(())
            except TypeError:
                iterator = iter((special_cfg,))
            for item in iterator:
                spec = getattr(item, "species", item)
                if str(spec).strip() != "H-":
                    continue
                if bool(getattr(item, "ff", False)):
                    need_atomic_h = True
                break

    if need_atomic_h:
        if chemistry_kernel in (constant_vmr, constant_vmr_clr):
            cfg_param_names = _cfg_param_base_names(cfg)
            if "log_10_H_over_H2" not in cfg_param_names:
                raise ValueError(
                    "Atomic H is required by the configured CIA/special opacities, but parameter "
                    "'log_10_H_over_H2' is missing. Add it to cfg.params to derive H from the "
                    "H2+He filler (constant_vmr/constant_vmr_clr)."
                )

    # For constant VMR: validate and build optimized kernel
    if chemistry_kernel is constant_vmr:
        validate_log10_vmr_params(cfg, trace_species)
        chemistry_kernel = constant_vmr(trace_species)
    elif chemistry_kernel is constant_vmr_clr:
        use_log10_vmr = validate_clr_params(cfg, trace_species)
        chemistry_kernel = constant_vmr_clr(trace_species, use_log10_vmr=use_log10_vmr)
    else:
        from .profile_io import file_chem_kernel, vmr_species
        if chemistry_kernel is file_chem_kernel:
            have = set(vmr_species())
            missing = [s for s in trace_species if s not in have]
            if need_atomic_h and "H" not in have:
                missing.append("H")
            if missing:
                raise ValueError(
                    f"vert_chem: file: the VMR file has no column for {missing}, which the configured "
                    "opacities need."
                )

    return chemistry_kernel, trace_species


def load_nasa9(cfg: Any, exp_dir: Path) -> None:
    """Load NASA-9 thermo coefficients (RateJAX / easychem backends).

    Relative ``data.nasa9`` paths resolve against ``exp_dir`` (cwd if None).
    """
    from .chem_rate_jax import is_nasa9_cache_loaded, load_nasa9_cache

    data_cfg = getattr(cfg, "data", None)
    key = (str(getattr(data_cfg, "nasa9", None) if data_cfg is not None else None), str(exp_dir))
    if not _reuse_cache("NASA-9", is_nasa9_cache_loaded(), key):
        data_cfg = getattr(cfg, "data", None)
        nasa9_rel_path = getattr(data_cfg, "nasa9", None) if data_cfg is not None else None
        if nasa9_rel_path is None:
            raise ValueError(
                "NASA-9 data path not found in config. Please add 'nasa9: path/to/NASA9' "
                "under 'data:' section in YAML config."
            )

        base_dir = Path.cwd() if exp_dir is None else Path(exp_dir)
        nasa9_path = (
            str(base_dir / nasa9_rel_path)
            if not Path(nasa9_rel_path).is_absolute()
            else nasa9_rel_path
        )

        print(f"[info] Loading NASA-9 thermo tables from {nasa9_path}")
        thermo = load_nasa9_cache(nasa9_path)
        _CACHE_KEYS["NASA-9"] = key
        print(f"[info] NASA-9 cache loaded: {len(thermo.data)} species")


def init_fastchem_grid(cfg: Any, exp_dir: Path) -> None:
    """Initialise and cache the FastChem 5D grid chemistry backend."""
    from .vert_chem import (
        is_fastchem_grid_cache_loaded,
        load_fastchem_grid_cache,
        get_fastchem_grid_cache_info,
    )

    fc_cfg = getattr(cfg, "fastchem_grid_jax", None)
    key = (_freeze(fc_cfg), tuple(infer_active_opacity_species(cfg) or ()), str(exp_dir))
    if _reuse_cache("FastChem-grid", is_fastchem_grid_cache_loaded(), key):
        return

    if fc_cfg is None:
        raise ValueError(
            "fastchem_grid_jax config block is required when physics.vert_chem "
            "uses the FastChem-grid backend."
        )

    grid_path_raw = getattr(fc_cfg, "grid_path", None)
    if not grid_path_raw:
        raise ValueError("fastchem_grid_jax.grid_path is required and must point to a 5D NPZ grid.")

    grid_path_obj = Path(str(grid_path_raw))
    if grid_path_obj.is_absolute():
        grid_path = grid_path_obj
    else:
        base_dir = Path.cwd() if exp_dir is None else Path(exp_dir)
        candidate_exp = (base_dir / grid_path_obj).resolve()
        candidate_repo = (Path.cwd() / grid_path_obj).resolve()
        if _grid_available(candidate_exp):
            grid_path = candidate_exp
        else:
            grid_path = candidate_repo
    if not _grid_available(grid_path):
        raise FileNotFoundError(f"FastChem grid file not found: {grid_path}")

    bounds_cfg = getattr(fc_cfg, "bounds", None)
    bounds_mode = str(getattr(bounds_cfg, "mode", "clip")).lower() if bounds_cfg is not None else "clip"
    if bounds_mode != "clip":
        raise ValueError("fastchem_grid_jax.bounds.mode currently supports only: clip")

    species_out = infer_active_opacity_species(cfg)
    if not species_out:
        raise ValueError(
            "Could not infer any active opacity species for fastchem_grid_jax. "
            "Check opac.line/opac.ray/opac.cia/opac.special configuration."
        )

    solver_cfg = getattr(fc_cfg, "solver", None)
    solver_kwargs: dict[str, Any] = {}
    if solver_cfg is not None:
        mode = getattr(solver_cfg, "mode", None)
        if mode is not None:
            solver_kwargs["mode"] = str(mode)
        interp = getattr(solver_cfg, "interp", None)
        if interp is not None:
            solver_kwargs["interp"] = str(interp).lower()
    if "mode" not in solver_kwargs:
        solver_kwargs["mode"] = "vmap"
    solver_kwargs.setdefault("interp", "pchip")

    species_map_override: dict[str, str] = {}
    map_cfg = getattr(fc_cfg, "species_map", None)
    if map_cfg is not None:
        if isinstance(map_cfg, dict):
            items = map_cfg.items()
        else:
            items = vars(map_cfg).items()
        for key, val in items:
            species_map_override[str(key)] = str(val)

    from .chem_fastchem_grid_jax import grid_co_convention
    grid_conv = grid_co_convention(grid_path)
    cfg_conv = getattr(getattr(cfg, "physics", None), "co_convention", None)
    if grid_conv is not None and cfg_conv is not None and str(cfg_conv).strip().lower() != grid_conv:
        raise ValueError(
            f"physics.co_convention is {cfg_conv!r} but the FastChem grid {Path(grid_path).name} was built with "
            f"{grid_conv!r}. Use a grid of that convention (MH_COtot = co_total, MH_CO = o_fixed) or change the key.")
    if grid_conv == "co_total" and cfg_conv is None:
        print("[warn]   FastChem grid uses the co_total C/O convention (scaled C + O split by C/O); the default is "
              "o_fixed (C = C/O x O_sun 10^[M/H], as FastChem and VULCAN; MH_CO grids). "
              "Set physics.co_convention: co_total to silence this.")

    print("[info] Initializing CE scheme: fastchem_grid_jax")
    print(f"[info]   Grid path: {grid_path}")
    if grid_conv is not None:
        print(f"[info]   C/O convention (from the grid): {grid_conv}")
    print(f"[info]   Output species source: active opacity species ({len(species_out)})")
    print(f"[info]   Solver: mode={solver_kwargs['mode']}, interp={solver_kwargs['interp']}")
    print(f"[info]   Bounds: mode=clip")

    load_fastchem_grid_cache(
        grid_path=str(grid_path),
        species_out=list(species_out),
        solver_cfg=solver_kwargs,
        species_map_override=species_map_override if species_map_override else None,
    )
    info = get_fastchem_grid_cache_info()
    if info:
        comp_params = tuple(info.get("comp_params", ("M_to_H", "C_to_O")))
        # The grid layout fixes which composition parameters the retrieval must provide.
        param_names = _cfg_param_base_names(cfg)
        for required in comp_params:
            if required not in param_names:
                raise ValueError(
                    f"fastchem_grid_jax grid {Path(grid_path).name} needs parameters {list(comp_params)}; "
                    f"'{required}' is missing from cfg.params (a _joint, _east or _west variant also counts)."
                )
        shape = info.get("shape", ())
        print(
            "[info]   Grid axes: "
            f"T={shape[0]}, P={shape[1]}, "
            + ", ".join(f"{n}={k}" for n, k in zip(comp_params, shape[2:-1]))
            + f", species={shape[-1]}"
        )
        comp_txt = ", ".join(
            f"{n}=[{lo:.3f}, {hi:.3f}]{' log10' if n == 'C_to_O' else ' dex'}"
            for n, (lo, hi) in info.get("comp_ranges", {}).items()
        )
        print(
            "[info]   Ranges: "
            f"T=[{info['T_range'][0]:.1f}, {info['T_range'][1]:.1f}] K, "
            f"P=[{info['P_range'][0]:.3e}, {info['P_range'][1]:.3e}] bar, {comp_txt}"
        )
        if "C_to_O" in comp_params:
            print("[info]   Interp axes: log10(T, P, C/O), dex([M/H])")
        else:
            print("[info]   Interp axes: log10(T, P), dex([M/H], [C/H], [O/H])")
        mapped_species = tuple(info.get("species_out", ()))
        print(f"[info]   Mapped species: {len(mapped_species)}")
        if mapped_species:
            print(f"[info]   Species list: {list(mapped_species)}")
        if info.get("unmapped_species"):
            print(f"[warn]   Unmapped species skipped: {list(info['unmapped_species'])}")

        need_bf, need_ff = _special_hminus_requirements(cfg)
        required_special: list[str] = []
        if need_bf:
            required_special.append("H-")
        if need_ff:
            required_special.extend(("H", "e-"))
        if required_special:
            missing_special = [sp for sp in required_special if sp not in mapped_species]
            if missing_special:
                raise ValueError(
                    "H- special opacity is enabled, but required species are not mapped "
                    "from the FastChem CE grid. "
                    f"Missing={missing_special}, mapped={list(mapped_species)}. "
                    "Fix via fastchem_grid_jax.species_map and/or grid contents."
                )
    _CACHE_KEYS["FastChem-grid"] = key
    print("[info] FastChem-grid cache loaded")


def init_element_potentials(cfg: Any, exp_dir: Path) -> None:
    """Initialise and cache the element-potentials (easychem_jax) backend."""
    from .vert_chem import is_element_potentials_cache_loaded, load_element_potentials_cache

    ep_cfg = getattr(cfg, "easychem_jax", None)
    data_cfg = getattr(cfg, "data", None)
    key = (_freeze(ep_cfg), str(getattr(data_cfg, "nasa9", None) if data_cfg is not None else None),
           str(exp_dir), int(getattr(cfg.physics, "nlay", 99)))
    if _reuse_cache("Element-potentials", is_element_potentials_cache_loaded(), key):
        return

    if ep_cfg is None:
        raise ValueError(
            "easychem_jax config block is required when physics.vert_chem is "
            "'easychem_jax'."
        )

    raw_species = list(getattr(ep_cfg, "species", None) or [])
    species_list = []
    for sp in raw_species:
        if isinstance(sp, bool):
            # YAML 1.1 parses unquoted `NO`/`Yes` as booleans; recover the common NO case.
            species_list.append("NO" if sp is False else "YES")
        else:
            species_list.append(str(sp))
    if not species_list:
        raise ValueError(
            "easychem_jax.species must be a non-empty list in the YAML config."
        )

    elements_val = getattr(ep_cfg, "elements", None)
    elements = list(elements_val) if elements_val else None

    solver_cfg = getattr(ep_cfg, "solver", None)
    solver_kwargs = {}
    if solver_cfg is not None:
        for key in ("mode", "max_steps", "tol", "throw", "relax_limit", "prefer_chord"):
            val = getattr(solver_cfg, key, None)
            if val is not None:
                solver_kwargs[key] = val

    data_cfg = getattr(cfg, "data", None)
    nasa9_rel_path = getattr(data_cfg, "nasa9", None) if data_cfg is not None else None
    if nasa9_rel_path is None:
        raise ValueError(
            "NASA-9 data path not found in config. Please add 'nasa9: path/to/NASA9' "
            "under 'data:' section in YAML config."
        )
    base_dir = Path.cwd() if exp_dir is None else Path(exp_dir)
    nasa9_path = (
        str(base_dir / nasa9_rel_path)
        if not Path(nasa9_rel_path).is_absolute()
        else nasa9_rel_path
    )

    p0_bar = float(getattr(ep_cfg, "p0_bar", 1.0))
    e_ref = str(getattr(ep_cfg, "e_ref", "H"))
    nlay = int(getattr(cfg.physics, "nlay", 99))

    print("[info] Initializing CE scheme: easychem_jax")
    print(f"[info]   NASA9 path: {nasa9_path}")
    print(f"[info]   Species count: {len(species_list)}")
    print(f"[info]   Elements: {elements if elements is not None else 'auto (inferred)'}")
    print(f"[info]   e_ref: {e_ref}, P0_bar: {p0_bar}")
    print(
        "[info]   Solver: "
        f"mode={solver_kwargs.get('mode', 'scan')}, "
        f"max_steps={solver_kwargs.get('max_steps', 64)}, "
        f"tol={solver_kwargs.get('tol', 1.0e-11)}, "
        f"throw={solver_kwargs.get('throw', False)}, "
        f"relax_limit={solver_kwargs.get('relax_limit', 0.75)}"
    )
    load_element_potentials_cache(
        species_list=species_list,
        elements=elements,
        nlay=nlay,
        solver_kwargs=solver_kwargs,
        nasa9_dir=nasa9_path,
        p0_bar=p0_bar,
        e_ref=e_ref,
    )
    _CACHE_KEYS["Element-potentials"] = key
    print("[info] Element-potentials cache loaded")


def init_atmodeller(cfg: Any, exp_dir: Path) -> None:
    """Initialise the global atmodeller :class:`EquilibriumModel` from ``atmodeller.species_network``."""
    if importlib.util.find_spec("atmodeller") is None:
        raise ImportError(
            "physics.vert_chem is set to 'atmodeller', but the optional 'atmodeller' "
            "package is not installed."
        )

    atm_cfg = getattr(cfg, "atmodeller", None)
    if atm_cfg in (False, "False", "false", "off", "none", "None"):
        print("[info] Atmodeller explicitly disabled in YAML; skipping atmodeller initialization.")
        return

    from .vert_chem import is_atmodeller_cache_loaded, load_atmodeller_cache

    key = (_freeze(atm_cfg), int(cfg.physics.nlay))
    if _reuse_cache("Atmodeller", is_atmodeller_cache_loaded(), key):
        return

    species_list = list(getattr(atm_cfg, "species_network", None) or [])
    if not species_list:
        raise ValueError(
            "atmodeller.species_network must be a non-empty list in the YAML config. "
            "Example:\n  atmodeller:\n    species_network:\n      - H2O_g\n      - CO_g"
        )

    # Parse optional solver tuning from atmodeller.solver (all fields optional)
    from .vert_chem import ATMODELLER_SOLVER_KEYS

    solver_cfg = getattr(atm_cfg, "solver", None)
    solver_kwargs = {}
    if solver_cfg is not None:
        solver_items = dict(vars(solver_cfg)) if hasattr(solver_cfg, "__dict__") else dict(solver_cfg)
        # atmodeller 1.x names: multistart is now max_starts; multistart_perturbation was removed
        if "multistart" in solver_items:
            if "max_starts" in solver_items:
                raise ValueError("atmodeller.solver: give max_starts or its old name multistart, not both.")
            solver_items["max_starts"] = solver_items.pop("multistart")
        if solver_items.pop("multistart_perturbation", None) is not None:
            print("[warn] atmodeller.solver.multistart_perturbation is not used by atmodeller 2; ignored.")
        unknown = sorted(set(solver_items) - set(ATMODELLER_SOLVER_KEYS))
        if unknown:
            raise ValueError(
                f"Unknown atmodeller.solver setting(s) {unknown}; allowed: {list(ATMODELLER_SOLVER_KEYS)}."
            )
        solver_kwargs = {k: v for k, v in solver_items.items() if v is not None}

    nlay = int(cfg.physics.nlay)
    print(f"[info] Building atmodeller EquilibriumModel with {len(species_list)} species, nlay={nlay}")
    if solver_kwargs:
        print(f"[info] Atmodeller solver settings: {solver_kwargs}")
    load_atmodeller_cache(species_list, nlay, solver_kwargs=solver_kwargs)
    _CACHE_KEYS["Atmodeller"] = key
    print("[info] Atmodeller cache loaded")


def init_quench_approx(cfg: Any, exp_dir: Path) -> None:
    """Initialise the FastChem 5D grid and the quench species list for quench_approx."""
    init_fastchem_grid(cfg, exp_dir)

    from .vert_chem import is_quench_approx_cache_loaded, load_quench_approx_cache

    qa_cfg = getattr(cfg, "quench_approx", None)
    key = _freeze(qa_cfg)
    if _reuse_cache("Quench-species", is_quench_approx_cache_loaded(), key):
        return

    if qa_cfg is None:
        raise ValueError(
            "quench_approx config block is required when physics.vert_chem is "
            "'quench_approx'. Add a 'quench_approx:' section with 'quench_species:' list."
        )

    quench_species = list(getattr(qa_cfg, "quench_species", None) or [])
    if not quench_species:
        raise ValueError(
            "quench_approx.quench_species must be a non-empty list in the YAML config. "
            "Example:\n  quench_approx:\n    quench_species:\n      - CO\n      - CH4"
        )

    param_names = _cfg_param_base_names(cfg)
    from .profile_io import has_kzz_profile
    if "log_10_Kzz" not in param_names and not has_kzz_profile():
        raise ValueError(
            "quench_approx requires parameter 'log_10_Kzz' in cfg.params "
            "(or an explicit transit_1_5d variant with _joint, _east, or _west suffix), "
            "or a Kzz_cm2s column in the profile.tp_file with vert_Tp: file."
        )
    if "log_10_g" not in param_names and "M_p" not in param_names:
        raise ValueError(
            "quench_approx requires either 'log_10_g' or 'M_p' (+ 'R_p') in cfg.params "
            "so that surface gravity is available for the mixing timescale. For transit_1_5d, "
            "use explicit _joint, _east, or _west variants."
        )

    load_quench_approx_cache(quench_species)
    _CACHE_KEYS["Quench-species"] = key
    print(f"[info] Quench species loaded: {list(quench_species)}")


def init_chemulator(cfg: Any, exp_dir: Path) -> None:
    """Initialise the Chemulator (neural-network FastChem emulator) backend.

    Optional config block::

        chemulator:
          model: path/to/model.npz   # default: the model packaged with chemulator
          s_to_o: 0.02291            # default AG26 10^(7.06-8.70); used when no S_to_O parameter
          n_to_o: 0.13804            # default AG26 10^(7.84-8.70); used when no N_to_O parameter
          clamp: true                # clamp inputs to the training domain
          source: bundled            # bundled (emulators.chemulator) | installed (upstream package)

    Composition parameters are Chemulator's own inputs only: ``M_to_H`` and ``C_to_O`` (required),
    ``S_to_O`` and ``N_to_O`` (optional).
    """
    from emulators.chemulator.chem_chemulator import (
        SOLAR_N_TO_O, SOLAR_S_TO_O, get_chemulator_cache_info, is_chemulator_cache_loaded,
        load_chemulator_cache,
    )

    ch_cfg = getattr(cfg, "chemulator", None)
    key = (_freeze(ch_cfg), tuple(infer_active_opacity_species(cfg) or ()), str(exp_dir))
    if _reuse_cache("Chemulator", is_chemulator_cache_loaded(), key):
        return

    model_path = getattr(ch_cfg, "model", None) if ch_cfg is not None else None
    if model_path not in (None, "None", "none", "default"):
        mp = Path(str(model_path))
        if not mp.is_absolute():
            mp = ((Path(exp_dir) if exp_dir is not None else Path.cwd()) / mp).resolve()
        model_path = str(mp)
    else:
        model_path = None
    s_to_o = float(getattr(ch_cfg, "s_to_o", SOLAR_S_TO_O)) if ch_cfg is not None else SOLAR_S_TO_O
    n_to_o = float(getattr(ch_cfg, "n_to_o", SOLAR_N_TO_O)) if ch_cfg is not None else SOLAR_N_TO_O
    clamp = bool(getattr(ch_cfg, "clamp", True)) if ch_cfg is not None else True
    source = str(getattr(ch_cfg, "source", "bundled")) if ch_cfg is not None else "bundled"

    param_names = _cfg_param_base_names(cfg)
    for required in ("M_to_H", "C_to_O"):
        if required not in param_names:
            raise ValueError(f"vert_chem: chemulator requires parameter '{required}' in cfg.params.")
    other = sorted(n for n in param_names
                   if re.fullmatch(r"[A-Z][a-z]?_to_(H|O)", n) and n not in ("M_to_H", "C_to_O", "S_to_O", "N_to_O"))
    if other:
        raise ValueError(
            f"vert_chem: chemulator takes only its own composition inputs (M_to_H, C_to_O, S_to_O, N_to_O); "
            f"remove {other} from cfg.params.")

    species_out = infer_active_opacity_species(cfg)
    if not species_out:
        raise ValueError("Could not infer any active opacity species for vert_chem: chemulator.")

    load_chemulator_cache(list(species_out), model_path=model_path, s_to_o=s_to_o, n_to_o=n_to_o, clamp=clamp,
                          source=source)
    info = get_chemulator_cache_info()
    print("[info] Initializing CE scheme: chemulator (neural-network FastChem emulator, local condensation)")
    print(f"[info]   Chemulator {info['version']} ({info['source']}), model: {info['model_path']}; "
          f"clamp={info['clamp']}; layer padding to multiples of {info['pad_multiple']}")
    print(f"[info]   S/O: {'S_to_O parameter' if 'S_to_O' in param_names else info['s_to_o']}, "
          f"N/O: {'N_to_O parameter' if 'N_to_O' in param_names else info['n_to_o']}")
    dom = info["domain"]
    print(f"[info]   Domain: T={dom['temperature'][0]:.0f}-{dom['temperature'][1]:.0f} K, "
          f"P={dom['pressure'][0]:.0e}-{dom['pressure'][1]:.0e} bar, [M/H]={dom['metallicity'][0]}-{dom['metallicity'][1]}, "
          f"C/O={dom['c_to_o'][0]:.3f}-{dom['c_to_o'][1]:.2f}")
    print(f"[info]   Species list: {list(info['species_out'])}")
    if info["unmapped_species"]:
        print(f"[warn]   Not in the Chemulator model (skipped): {list(info['unmapped_species'])}")


def init_chemistry(cfg: Any, exp_dir: Path | None = None) -> None:
    """Run the setup loaders the configured vertical and cloud kernels declare.

    Covers ``vert_Tp``, ``vert_mu``, ``vert_chem``, ``vert_cloud`` and
    ``opac_cloud`` (in that order, each loader once). Loaders are idempotent;
    unknown or missing schemes are left to the builder to report.
    """
    from . import kernel_registry as KR

    phys = getattr(cfg, "physics", None)
    from .vert_chem import set_co_convention
    conv_cfg = getattr(phys, "co_convention", None)
    set_co_convention(conv_cfg)
    if conv_cfg is not None and str(conv_cfg).strip().lower() == "o_fixed" and \
            str(getattr(phys, "vert_chem", "")).strip().lower() in ("chemulator", "ce_chemulator"):
        raise ValueError("vert_chem: chemulator always conserves the scaled C + N + O + S total (co_total); "
                         "physics.co_convention: o_fixed is not available for it.")
    done = []
    for kind in ("vert_Tp", "vert_mu", "vert_chem", "vert_cloud", "opac_cloud"):
        name = getattr(phys, kind, None)
        if name is None:
            continue
        try:
            entry = KR.get(kind, name)
        except ValueError:
            continue
        for setup in entry.setup:
            if setup not in done:
                setup(cfg, exp_dir)
                done.append(setup)


init_vertical = init_chemistry


# Pre-registry entry points; each now runs the full chemistry setup.
def load_nasa9_if_needed(cfg: Any, exp_dir: Path) -> None:
    init_chemistry(cfg, exp_dir)


def init_fastchem_grid_if_needed(cfg: Any, exp_dir: Path) -> None:
    init_chemistry(cfg, exp_dir)


def init_element_potentials_if_needed(cfg: Any, exp_dir: Path) -> None:
    init_chemistry(cfg, exp_dir)


def init_atmodeller_if_needed(cfg: Any, exp_dir: Path) -> None:
    init_chemistry(cfg, exp_dir)


def init_quench_approx_if_needed(cfg: Any, exp_dir: Path) -> None:
    init_chemistry(cfg, exp_dir)

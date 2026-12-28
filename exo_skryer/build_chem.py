"""Chemistry setup: species needed by the opacities, parameter checks and chemistry tables."""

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

# Settings used for each chemistry cache, reused only if they are the same
_CACHE_KEYS: dict[str, Any] = {}


def _freeze(obj: Any) -> Any:
    """Hashable form of a config block."""
    if isinstance(obj, dict):
        return tuple(sorted((str(k), _freeze(v)) for k, v in obj.items()))
    if hasattr(obj, "__dict__") and not isinstance(obj, type):
        return _freeze(vars(obj))
    if isinstance(obj, (list, tuple)):
        return tuple(_freeze(v) for v in obj)
    return obj


def _reuse_cache(name: str, loaded: bool, key: Any) -> bool:
    """True if the cache is loaded with the same settings."""
    if loaded and _CACHE_KEYS.get(name) == key:
        print(f"[info] {name} cache already loaded (same settings)")
        return True
    if loaded:
        print(f"[info] {name} cache loaded with other settings: reloading")
    return False

def _grid_available(path: Path) -> bool:
    """True if the grid file, or its .zarr.zip version, exists."""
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
    """Trace species needed by the opacities. H2, He and H come from the filler."""
    required: list[str] = []

    def add_many(names: Iterable[str]) -> None:
        for n in names:
            _append_unique(required, n)

    # Line species
    if line_opac_scheme_str.lower() == "os":
        add_many(_extract_species_list(getattr(cfg.opac, "line", None)))
    elif line_opac_scheme_str.lower() == "ck":
        ck_mode = getattr(cfg.opac, "ck", None)
        if isinstance(ck_mode, bool):
            ck_block = getattr(cfg.opac, "line", None)
        else:
            ck_block = ck_mode
        add_many(_extract_species_list(ck_block))

    # Rayleigh species
    if ray_opac_scheme_str.lower() in ("os", "ck"):
        add_many(_extract_species_list(getattr(cfg.opac, "ray", None)))

    # Species of the CIA pairs, H2, He and H are the background gas
    if cia_opac_scheme_str.lower() in ("os", "ck"):
        for cia_name in _extract_species_list(getattr(cfg.opac, "cia", None)):
            if cia_name == "H-":
                # H- is a special opacity, not a CIA pair
                continue
            parts = cia_name.split("-")
            if len(parts) == 2:
                # H2, He and H are not trace species
                for p in (parts[0], parts[1]):
                    if p in ("H2", "He", "H"):
                        continue
                    _append_unique(required, p)

    # H- opacity
    if special_opac_scheme_str.lower() not in ("none", "off", "false", "0"):
        opac_cfg = getattr(cfg, "opac", None)
        special_cfg = getattr(opac_cfg, "special", None) if opac_cfg is not None else None

        hm_enabled = False
        hm_bf = True
        hm_ff = False

        # H- in opac.special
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

        # H- in opac.cia, bound-free only unless ff is set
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

        # Species for bound-free
        if hm_enabled and hm_bf:
            _append_unique(required, "H-")
        # Electrons and H for free-free have their own parameters

    trace_species = tuple(s for s in required if s not in ("H2", "He", "H"))
    return trace_species


def infer_active_opacity_species(cfg) -> tuple[str, ...]:
    """Species needed by the opacities, including H2, He, H and electrons."""
    required: list[str] = []

    def add(name: str) -> None:
        _append_unique(required, name)

    def add_many(names: Iterable[str]) -> None:
        for n in names:
            add(n)

    # Line species
    line_mode = str(getattr(getattr(cfg, "physics", None), "opac_line", "none")).lower()
    if line_mode in ("os", "ck"):
        if line_mode == "ck":
            ck_cfg = getattr(getattr(cfg, "opac", None), "ck", None)
            block = getattr(cfg.opac, "line", None) if isinstance(ck_cfg, bool) else ck_cfg
            add_many(_extract_species_list(block))
        else:
            add_many(_extract_species_list(getattr(cfg.opac, "line", None)))

    # Rayleigh species
    ray_mode = str(getattr(getattr(cfg, "physics", None), "opac_ray", "none")).lower()
    if ray_mode in ("os", "ck"):
        add_many(_extract_species_list(getattr(cfg.opac, "ray", None)))

    # Species of the CIA pairs
    cia_mode = str(getattr(getattr(cfg, "physics", None), "opac_cia", "none")).lower()
    if cia_mode in ("os", "ck"):
        for cia_name in _extract_species_list(getattr(cfg.opac, "cia", None)):
            if cia_name == "H-":
                continue
            parts = cia_name.split("-")
            if len(parts) == 2:
                add(parts[0])
                add(parts[1])

    # H- opacity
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
        # Species for bound-free and free-free
        if hm_enabled and hm_bf:
            add("H-")
        if hm_enabled and hm_ff:
            add("H")
            add("e-")

    return tuple(required)


def _special_hminus_requirements(cfg) -> tuple[bool, bool]:
    """Flags (bound-free, free-free) of the H- opacity."""
    special_mode = str(getattr(getattr(cfg, "physics", None), "opac_special", "none")).lower()
    if special_mode in ("none", "off", "false", "0"):
        return False, False

    # First H- entry in opac.special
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

    # Bound-free only if no H- entry is given
    return True, False


def infer_log10_vmr_keys(trace_species: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(f"log_10_f_{s}" for s in trace_species)


def infer_clr_keys(trace_species: tuple[str, ...]) -> tuple[str, ...]:
    """CLR parameter names, clr_<species>."""
    return tuple(f"clr_{s}" for s in trace_species)


def _cfg_param_base_names(cfg) -> set[str]:
    """Parameter names in the config, without limb tags."""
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
    """Check the abundance parameters of the CLR chemistry.

    Returns True for log_10_f_<species> parameters, False for clr_<species>. The two cannot be mixed.
    """
    # Which kind of parameter is in the config
    cfg_param_names = _cfg_param_base_names(cfg)

    has_clr = any(f"clr_{s}" in cfg_param_names for s in trace_species)
    has_log10 = any(f"log_10_f_{s}" in cfg_param_names for s in trace_species)

    if has_clr and has_log10:
        raise ValueError(
            "Cannot mix clr_* and log_10_f_* parameters. "
            "Use either CLR parameters (clr_H2O, clr_CO, ...) "
            "or log10 VMR parameters (log_10_f_H2O, log_10_f_CO, ...)"
        )

    # Every species needs its own parameter
    if has_clr:
        missing = [s for s in trace_species if f"clr_{s}" not in cfg_param_names]
        if missing:
            joined = ", ".join(missing)
            raise ValueError(
                f"Missing required CLR parameters for: {joined}. "
                f"Add `clr_<species>` entries to cfg.params."
            )
        return False

    if has_log10:
        missing = [s for s in trace_species if f"log_10_f_{s}" not in cfg_param_names]
        if missing:
            joined = ", ".join(missing)
            raise ValueError(
                f"Missing required VMR parameters for: {joined}. "
                f"Add `log_10_f_<species>` entries to cfg.params."
            )
        return True

    raise ValueError(
        f"No abundance parameters found for species: {', '.join(trace_species)}. "
        f"Add either `clr_<species>` or `log_10_f_<species>` entries to cfg.params."
    )


def clr_samples_to_vmr(
    samples_dict: dict[str, "np.ndarray"],
    species: tuple[str, ...] | list[str],
) -> dict[str, "np.ndarray"]:
    """Convert CLR posterior samples to volume mixing ratios.

    Parameters
    ----------
    samples_dict : dict
        Posterior samples, with clr_<species> for every species.
    species : tuple of str
        Trace species.

    Returns
    -------
    dict
        f_<species>, log_10_f_<species> and f_H2_He (the filler).
    """
    import numpy as np
    from scipy.special import logsumexp as _logsumexp

    # Samples of all species, (n_samples, nspecies)
    species = tuple(species)
    n_samples = len(samples_dict[f"clr_{species[0]}"])

    z = np.column_stack([samples_dict[f"clr_{s}"] for s in species])

    # Add the filler with z = 0
    z_all = np.concatenate([np.zeros((n_samples, 1)), z], axis=1)

    # VMR_i = exp(z_i) / sum_j exp(z_j)
    log_denom = _logsumexp(z_all, axis=1, keepdims=True)
    vmr_all = np.exp(z_all - log_denom)

    # VMRs of the filler and each species
    derived: dict[str, np.ndarray] = {}
    derived["f_H2_He"] = vmr_all[:, 0]

    for i, s in enumerate(species):
        vmr_i = vmr_all[:, i + 1]
        derived[f"f_{s}"] = vmr_i
        derived[f"log_10_f_{s}"] = np.log10(np.maximum(vmr_i, 1e-300))

    return derived


def prepare_chemistry_kernel(cfg, chemistry_kernel, opacity_schemes: dict):
    """Check the species and parameters of the chemistry scheme, and build the constant VMR kernels.

    Parameters
    ----------
    cfg : namespace
        Config with params and opac.
    chemistry_kernel : callable
        Chemistry scheme from vert_chem.
    opacity_schemes : dict
        Names of the opacity schemes: line_opac, ray_opac, cia_opac and special_opac.

    Returns
    -------
    chemistry_kernel : callable
        Chemistry kernel for the forward model.
    trace_species : tuple of str
        Trace species needed by the opacities.
    """
    from .vert_chem import constant_vmr, constant_vmr_clr

    # Species with an opacity
    trace_species = infer_trace_species(
        cfg,
        line_opac_scheme_str=opacity_schemes['line_opac'],
        ray_opac_scheme_str=opacity_schemes['ray_opac'],
        cia_opac_scheme_str=opacity_schemes['cia_opac'],
        special_opac_scheme_str=opacity_schemes['special_opac'],
    )

    # Atomic H is needed for H2-H and He-H CIA and H- free-free
    need_atomic_h = False
    opac_cfg = getattr(cfg, "opac", None)
    cia_names = _extract_species_list(getattr(opac_cfg, "cia", None) if opac_cfg is not None else None)
    for name in cia_names:
        parts = str(name).strip().split("-")
        if len(parts) == 2 and "H" in parts and "H-" not in parts:
            need_atomic_h = True
            break
    # H- free-free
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

    # Constant VMR schemes need the H/H2 parameter
    if need_atomic_h:
        if chemistry_kernel in (constant_vmr, constant_vmr_clr):
            cfg_param_names = _cfg_param_base_names(cfg)
            if "log_10_H_over_H2" not in cfg_param_names:
                raise ValueError(
                    "Atomic H is required by the configured CIA/special opacities, but parameter "
                    "'log_10_H_over_H2' is missing. Add it to cfg.params to derive H from the "
                    "H2+He filler (constant_vmr/constant_vmr_clr)."
                )

    # Constant VMR schemes
    if chemistry_kernel is constant_vmr:
        validate_log10_vmr_params(cfg, trace_species)
        chemistry_kernel = constant_vmr(trace_species)
    elif chemistry_kernel is constant_vmr_clr:
        use_log10_vmr = validate_clr_params(cfg, trace_species)
        chemistry_kernel = constant_vmr_clr(trace_species, use_log10_vmr=use_log10_vmr)
    else:
        # Profile file, check that all species are there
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
    """Load the NASA-9 thermodynamic data (data.nasa9), used by rate_ce and easychem_jax."""
    from .chem_rate_jax import is_nasa9_cache_loaded, load_nasa9_cache

    # Load again only for another folder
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

        # Path relative to the YAML file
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
    """Load the FastChem grid."""
    from .vert_chem import (
        is_fastchem_grid_cache_loaded,
        load_fastchem_grid_cache,
        get_fastchem_grid_cache_info,
    )

    # Load again only if the settings changed
    fc_cfg = getattr(cfg, "fastchem_grid_jax", None)
    key = (_freeze(fc_cfg), tuple(infer_active_opacity_species(cfg) or ()), str(exp_dir))
    if _reuse_cache("FastChem-grid", is_fastchem_grid_cache_loaded(), key):
        return

    if fc_cfg is None:
        raise ValueError(
            "fastchem_grid_jax config block is required when physics.vert_chem "
            "uses the FastChem-grid backend."
        )

    # Find the grid, relative to the YAML file or the working folder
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

    # Points outside the grid are limited to its edge
    bounds_cfg = getattr(fc_cfg, "bounds", None)
    bounds_mode = str(getattr(bounds_cfg, "mode", "clip")).lower() if bounds_cfg is not None else "clip"
    if bounds_mode != "clip":
        raise ValueError("fastchem_grid_jax.bounds.mode currently supports only: clip")

    # Species to read from the grid
    species_out = infer_active_opacity_species(cfg)
    if not species_out:
        raise ValueError(
            "Could not infer any active opacity species for fastchem_grid_jax. "
            "Check opac.line/opac.ray/opac.cia/opac.special configuration."
        )

    # Interpolation options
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

    # Other names of species in the grid
    species_map_override: dict[str, str] = {}
    map_cfg = getattr(fc_cfg, "species_map", None)
    if map_cfg is not None:
        if isinstance(map_cfg, dict):
            items = map_cfg.items()
        else:
            items = vars(map_cfg).items()
        for key, val in items:
            species_map_override[str(key)] = str(val)

    # C/O convention of the grid against the config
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

    # Print the settings
    print("[info] Initializing CE scheme: fastchem_grid_jax")
    print(f"[info]   Grid path: {grid_path}")
    if grid_conv is not None:
        print(f"[info]   C/O convention (from the grid): {grid_conv}")
    print(f"[info]   Output species source: active opacity species ({len(species_out)})")
    print(f"[info]   Solver: mode={solver_kwargs['mode']}, interp={solver_kwargs['interp']}")
    print(f"[info]   Bounds: mode=clip")

    # Load the grid
    load_fastchem_grid_cache(
        grid_path=str(grid_path),
        species_out=list(species_out),
        solver_cfg=solver_kwargs,
        species_map_override=species_map_override if species_map_override else None,
    )
    # Check and print what was loaded
    info = get_fastchem_grid_cache_info()
    if info:
        comp_params = tuple(info.get("comp_params", ("M_to_H", "C_to_O")))
        # Composition parameters needed by the grid
        param_names = _cfg_param_base_names(cfg)
        for required in comp_params:
            if required not in param_names:
                raise ValueError(
                    f"fastchem_grid_jax grid {Path(grid_path).name} needs parameters {list(comp_params)}; "
                    f"'{required}' is missing from cfg.params (a _joint, _east or _west variant also counts)."
                )
        # Print the grid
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
        # Print the species
        mapped_species = tuple(info.get("species_out", ()))
        print(f"[info]   Mapped species: {len(mapped_species)}")
        if mapped_species:
            print(f"[info]   Species list: {list(mapped_species)}")
        if info.get("unmapped_species"):
            print(f"[warn]   Unmapped species skipped: {list(info['unmapped_species'])}")

        # Species needed by the H- opacity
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
    """Set up the easychem_jax solver."""
    from .vert_chem import is_element_potentials_cache_loaded, load_element_potentials_cache

    # Load again only if the settings changed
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

    # Species and elements
    raw_species = list(getattr(ep_cfg, "species", None) or [])
    species_list = []
    for sp in raw_species:
        if isinstance(sp, bool):
            # YAML reads unquoted NO as False
            species_list.append("NO" if sp is False else "YES")
        else:
            species_list.append(str(sp))
    if not species_list:
        raise ValueError(
            "easychem_jax.species must be a non-empty list in the YAML config."
        )

    elements_val = getattr(ep_cfg, "elements", None)
    elements = list(elements_val) if elements_val else None

    # Solver options
    solver_cfg = getattr(ep_cfg, "solver", None)
    solver_kwargs = {}
    if solver_cfg is not None:
        for key in ("mode", "max_steps", "tol", "throw", "relax_limit", "prefer_chord"):
            val = getattr(solver_cfg, key, None)
            if val is not None:
                solver_kwargs[key] = val

    # NASA-9 folder, relative to the YAML file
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

    # Reference pressure, element for charge and number of layers
    p0_bar = float(getattr(ep_cfg, "p0_bar", 1.0))
    e_ref = str(getattr(ep_cfg, "e_ref", "H"))
    nlay = int(getattr(cfg.physics, "nlay", 99))

    # Print the settings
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
    # Load the thermochemical data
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
    """Set up the atmodeller model from atmodeller.species_network."""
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

    # Load again only if the settings changed
    key = (_freeze(atm_cfg), int(cfg.physics.nlay))
    if _reuse_cache("Atmodeller", is_atmodeller_cache_loaded(), key):
        return

    # Gas species
    species_list = list(getattr(atm_cfg, "species_network", None) or [])
    if not species_list:
        raise ValueError(
            "atmodeller.species_network must be a non-empty list in the YAML config. "
            "Example:\n  atmodeller:\n    species_network:\n      - H2O_g\n      - CO_g"
        )

    # Solver settings, all optional
    from .vert_chem import ATMODELLER_SOLVER_KEYS

    solver_cfg = getattr(atm_cfg, "solver", None)
    solver_kwargs = {}
    if solver_cfg is not None:
        solver_items = dict(vars(solver_cfg)) if hasattr(solver_cfg, "__dict__") else dict(solver_cfg)
        # Names of atmodeller 1: multistart is now max_starts, multistart_perturbation was removed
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

    # Build the model for all layers
    nlay = int(cfg.physics.nlay)
    print(f"[info] Building atmodeller EquilibriumModel with {len(species_list)} species, nlay={nlay}")
    if solver_kwargs:
        print(f"[info] Atmodeller solver settings: {solver_kwargs}")
    load_atmodeller_cache(species_list, nlay, solver_kwargs=solver_kwargs)
    _CACHE_KEYS["Atmodeller"] = key
    print("[info] Atmodeller cache loaded")


def init_quench_approx(cfg: Any, exp_dir: Path) -> None:
    """Load the FastChem grid and the list of quenched species."""
    init_fastchem_grid(cfg, exp_dir)

    from .vert_chem import is_quench_approx_cache_loaded, load_quench_approx_cache

    # Load again only if the settings changed
    qa_cfg = getattr(cfg, "quench_approx", None)
    key = _freeze(qa_cfg)
    if _reuse_cache("Quench-species", is_quench_approx_cache_loaded(), key):
        return

    if qa_cfg is None:
        raise ValueError(
            "quench_approx config block is required when physics.vert_chem is "
            "'quench_approx'. Add a 'quench_approx:' section with 'quench_species:' list."
        )

    # Species to quench
    quench_species = list(getattr(qa_cfg, "quench_species", None) or [])
    if not quench_species:
        raise ValueError(
            "quench_approx.quench_species must be a non-empty list in the YAML config. "
            "Example:\n  quench_approx:\n    quench_species:\n      - CO\n      - CH4"
        )

    # Parameters needed for the mixing timescale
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

    # Load the species
    load_quench_approx_cache(quench_species)
    _CACHE_KEYS["Quench-species"] = key
    print(f"[info] Quench species loaded: {list(quench_species)}")


def init_chemulator(cfg: Any, exp_dir: Path) -> None:
    """Set up the Chemulator neural network, a FastChem emulator.

    Optional config block (S/O and N/O are used when there is no S_to_O or N_to_O parameter)::

        chemulator:
          model: path/to/model.npz   # default: the model in emulators/chemulator
          s_to_o: 0.02291            # solar, AG26
          n_to_o: 0.13804            # solar, AG26
          clamp: true                # limit the inputs to the training range
          source: bundled            # bundled | installed

    Parameters: M_to_H and C_to_O, optional S_to_O and N_to_O.
    """
    from emulators.chemulator.chem_chemulator import (
        SOLAR_N_TO_O, SOLAR_S_TO_O, get_chemulator_cache_info, is_chemulator_cache_loaded,
        load_chemulator_cache,
    )

    # Load again only if the settings changed
    ch_cfg = getattr(cfg, "chemulator", None)
    key = (_freeze(ch_cfg), tuple(infer_active_opacity_species(cfg) or ()), str(exp_dir))
    if _reuse_cache("Chemulator", is_chemulator_cache_loaded(), key):
        return

    # Model file, bundled if not given
    model_path = getattr(ch_cfg, "model", None) if ch_cfg is not None else None
    if model_path not in (None, "None", "none", "default"):
        mp = Path(str(model_path))
        if not mp.is_absolute():
            mp = ((Path(exp_dir) if exp_dir is not None else Path.cwd()) / mp).resolve()
        model_path = str(mp)
    else:
        model_path = None
    # Element ratios and limits
    s_to_o = float(getattr(ch_cfg, "s_to_o", SOLAR_S_TO_O)) if ch_cfg is not None else SOLAR_S_TO_O
    n_to_o = float(getattr(ch_cfg, "n_to_o", SOLAR_N_TO_O)) if ch_cfg is not None else SOLAR_N_TO_O
    clamp = bool(getattr(ch_cfg, "clamp", True)) if ch_cfg is not None else True
    source = str(getattr(ch_cfg, "source", "bundled")) if ch_cfg is not None else "bundled"

    # Check the parameters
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

    # Species needed by the opacities
    species_out = infer_active_opacity_species(cfg)
    if not species_out:
        raise ValueError("Could not infer any active opacity species for vert_chem: chemulator.")

    load_chemulator_cache(list(species_out), model_path=model_path, s_to_o=s_to_o, n_to_o=n_to_o, clamp=clamp,
                          source=source)
    # Print the settings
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
    """Load the tables needed by the vert_Tp, vert_mu, vert_chem, vert_cloud and opac_cloud schemes."""
    from . import kernel_registry as KR

    # C/O convention
    phys = getattr(cfg, "physics", None)
    from .vert_chem import set_co_convention
    conv_cfg = getattr(phys, "co_convention", None)
    set_co_convention(conv_cfg)
    if conv_cfg is not None and str(conv_cfg).strip().lower() == "o_fixed" and \
            str(getattr(phys, "vert_chem", "")).strip().lower() in ("chemulator", "ce_chemulator"):
        raise ValueError("vert_chem: chemulator always conserves the scaled C + N + O + S total (co_total); "
                         "physics.co_convention: o_fixed is not available for it.")
    # Run the setup functions of every scheme once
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


# Old names, each runs the full setup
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

"""
build_common.py
===============
Pieces shared by the 1D and 1.5D forward-model builders: scheme selection,
build-time validation, and the atmosphere / opacity steps of the model.
"""

from __future__ import annotations

import inspect
import traceback
from dataclasses import dataclass, field
from enum import IntEnum
from functools import partial
from typing import Callable, Dict, Mapping, Optional, TypedDict

import jax
import jax.numpy as jnp

from .data_constants import kb, amu, R_jup, R_sun, bar, G, M_jup
from .opacity_line import zero_line_opacity
from .opacity_ck import zero_ck_opacity, compute_ck_opacity_perspecies
from .opacity_ray import zero_ray_opacity
from .opacity_cia import zero_cia_opacity
from .opacity_special import zero_special_opacity
from .opacity_cloud import zero_cloud_opacity
from .registry_cloud import CLOUD_OPTICS_CACHE
from .vert_cloud import condensation_fraction
from .aux_functions import T_INTERP_SCHEMES
from .vert_chem import constant_vmr, constant_vmr_clr
from .vert_mu import build_compute_mu, constant_mu
from .RT_em_solvers import get_emission_solver
from .limb_asymmetry import split_limb_tag
from . import kernel_registry as KR

__all__ = [
    "CkMix",
    "Refraction",
    "ModelSpec",
    "ModelState",
    "select_model",
    "validate_model",
    "extract_fixed_params",
    "make_mu_kernel",
    "make_profile_fn",
    "make_column_fn",
    "make_atmosphere_fn",
    "make_opacity_fn",
    "check_model_traces",
    "attach_runtime",
    "runtime_args_of",
    "bind_runtime",
]


class CkMix(IntEnum):
    """Correlated-k mixing scheme (``opac.ck_mix``)."""
    RORR = 1
    PRAS = 2
    TRANS = 3  # per-species tables, mixed inside the RT


class Refraction(IntEnum):
    """Refraction treatment (``physics.refraction``)."""
    OFF = 0
    CUTOFF = 1


_OFF = ("none", "off", "false", "0")
_BROWN_DWARF = ("brown_dwarf", "browndwarf", "bd")


class ModelState(TypedDict, total=False):
    """Per-call atmospheric state passed to opacity and RT kernels (cgs)."""
    nwl: int
    nlay: int
    wl: jnp.ndarray            # (nwl,) micron
    R0: jnp.ndarray            # planet radius at the altitude anchor (p_bot, or p_ref for vert_alt: p_ref)
    R_s: jnp.ndarray           # stellar radius
    p_lev: jnp.ndarray         # (nlev,)
    p_lay: jnp.ndarray         # (nlay,)
    T_lev: jnp.ndarray
    T_lay: jnp.ndarray
    z_lev: jnp.ndarray
    z_lay: jnp.ndarray
    dz: jnp.ndarray
    mu_lay: jnp.ndarray
    rho_lay: jnp.ndarray
    nd_lay: jnp.ndarray
    q_c_lay: jnp.ndarray
    cloud_cover_lay: jnp.ndarray  # (nlay,) fraction of each layer inside the cloud
    vmr_lay: Dict[str, jnp.ndarray]
    contri_func: bool
    refraction_mode: int       # Refraction value
    ck_mix: int                # CkMix value (ck only)
    opac_T_interp: int         # index into T_INTERP_SCHEMES (static)
    opac_cloud_interp: int     # index into T_INTERP_SCHEMES (static), cloud optics grid
    cloud_nk_n: jnp.ndarray    # only with cloud n,k data
    cloud_nk_k: jnp.ndarray
    is_brown_dwarf: bool       # 1D only
    stellar_flux: jnp.ndarray  # 1D only
    has_stellar_flux: jnp.ndarray


@dataclass(frozen=True)
class ModelSpec:
    """Schemes selected from ``cfg.physics`` / ``cfg.opac``."""
    geometry: str                      # "1d" | "1_5d" | "1_5d_map" | "3d" (emission: "1d" | "1_5d"); see TRANSIT_GEOMETRY
    rt_scheme: str
    tp: Callable
    alt: Callable
    chem: Callable                     # raw kernel; see prepare_chemistry_kernel
    mu: Callable
    cloud_profile: Callable
    line: Optional[Callable]
    ray: Optional[Callable]
    cia: Optional[Callable]
    special: Optional[Callable]
    cloud: Optional[Callable]
    rt: Callable
    ck: bool
    ck_mix: Optional[CkMix]
    refraction: Refraction
    t_interp: str
    cloud_interp: str
    contri_func: bool
    is_brown_dwarf: bool
    schemes: Dict[str, str] = field(default_factory=dict)  # kind -> configured name
    cache: Dict[str, tuple] = field(default_factory=dict)  # kind -> required cache keys
    condensate: Optional[str] = None   # physics.cloud_condensate: cloud only where it is stable
    cond_width: float = 20.0           # physics.cond_width [K]: width of the stability transition

    def opacity_schemes(self) -> Dict[str, str]:
        """Scheme strings in the form prepare_chemistry_kernel expects."""
        return {
            "line_opac": self.schemes["opac_line"],
            "ray_opac": self.schemes["opac_ray"],
            "cia_opac": self.schemes["opac_cia"],
            "special_opac": self.schemes["opac_special"],
        }



# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

def _scheme_name(phys, key: str, default=None, required: bool = False) -> str:
    raw = getattr(phys, key, default)
    if raw is None:
        if required:
            raise ValueError(f"physics.{key} must be specified explicitly (use 'None' to disable).")
        raw = "none"
    return str(raw).strip().lower()


_PRECISION_ALIASES = {"f32": "float32", "single": "float32", "32": "float32",
                      "f64": "float64", "double": "float64", "64": "float64"}


def parse_rt_precision(cfg, default: str) -> str:
    """``physics.rt_precision`` as "float32" or "float64"; ``default`` when it is not set."""
    raw = getattr(cfg.physics, "rt_precision", None)
    raw = str(default if raw is None else raw).strip().lower()
    precision = _PRECISION_ALIASES.get(raw, raw)
    if precision not in ("float32", "float64"):
        raise ValueError(f"physics.rt_precision must be float32 or float64 (or f32/f64, single/double, "
                         f"32/64), got {raw!r}.")
    return precision


def _parse_ck_mix(cfg) -> CkMix:
    raw = str(getattr(cfg.opac, "ck_mix", "RORR")).strip().upper()
    try:
        return CkMix[raw]
    except KeyError:
        raise ValueError(f"Unknown opac.ck_mix='{raw}'. Options: RORR | PRAS | TRANS") from None


def _parse_interp(cfg, key: str) -> str:
    """``opac.<key>`` interpolation scheme: "pchip" (default) or "linear"."""
    raw = getattr(getattr(cfg, "opac", None), key, None)
    s = "pchip" if raw is None else str(raw).strip().lower()
    if s not in T_INTERP_SCHEMES:
        raise ValueError(f"Unknown opac.{key}='{raw}'. Options: {' | '.join(T_INTERP_SCHEMES)}")
    return s


def _parse_t_interp(cfg) -> str:
    return _parse_interp(cfg, "T_interp")


def _check_no_cloud_radius(phys) -> None:
    """``physics.cloud_radius`` was removed: the radius always comes from the parameters."""
    if getattr(phys, "cloud_radius", None) not in (None, "param"):
        raise ValueError("physics.cloud_radius was removed: set the particle radius with log_10_cld_r_eff or "
                         "log_10_cld_r (optionally varying with the condensate via cld_r_gamma).")


def _parse_refraction(phys) -> Refraction:
    raw = getattr(phys, "refraction", None)
    s = "none" if raw is None else str(raw).strip().lower()
    if s in _OFF:
        return Refraction.OFF
    if s in ("cutoff", "refractive_cutoff", "refraction_cutoff"):
        return Refraction.CUTOFF
    raise NotImplementedError(f"Unknown physics.refraction='{raw}'. Options: none | cutoff")


# Transmission rt_scheme -> zone-grid geometry. transit_1_5d_map: one full-chord column per limb;
# transit_2d (orange slices): transit_3d grid with one latitude bin per limb (sw_n_phi 2).
TRANSIT_GEOMETRY = {"transit_1d": "1d", "transit_1_5d": "1_5d", "transit_1_5d_map": "1_5d_map",
                    "transit_2d": "3d", "transit_3d": "3d"}


def select_model(cfg, geometry: str = "1d") -> ModelSpec:
    """Select every kernel named in the config from the kernel registry."""
    phys = cfg.physics

    rt_raw = getattr(phys, "rt_scheme", None)
    if rt_raw is None or str(rt_raw).strip().lower() == "none":
        raise ValueError("physics.rt_scheme must be specified explicitly.")
    rt_scheme = str(rt_raw).strip().lower()
    emission_mode = str(getattr(phys, "emission_mode", "planet")).lower().replace(" ", "_")
    if geometry in ("1_5d", "1_5d_map", "3d"):
        if not (TRANSIT_GEOMETRY.get(rt_scheme) == geometry or rt_scheme == f"emission_{geometry}"):
            raise ValueError(f"physics.rt_scheme='{rt_scheme}' does not give the {geometry} geometry "
                             f"(transmission: {TRANSIT_GEOMETRY}).")
        if rt_scheme.startswith("transit") and emission_mode not in ("planet", "none"):
            raise NotImplementedError(f"{rt_scheme} is only implemented for transit radiative transfer.")

    schemes = {
        "vert_Tp": getattr(phys, "vert_Tp", None) or getattr(phys, "vert_struct", None),
        "vert_alt": getattr(phys, "vert_alt", None),
        "vert_chem": getattr(phys, "vert_chem", None),
        "vert_mu": getattr(phys, "vert_mu", None),
        "vert_cloud": getattr(phys, "vert_cloud", "none") or "none",
    }
    kernels = {kind: KR.get(kind, name) for kind, name in schemes.items()}

    for kind in ("opac_line", "opac_ray", "opac_cia", "opac_cloud"):
        schemes[kind] = _scheme_name(phys, kind, required=True)
    schemes["opac_special"] = _scheme_name(phys, "opac_special", default="on")
    for kind in ("opac_line", "opac_ray", "opac_cia", "opac_cloud", "opac_special"):
        kernels[kind] = KR.get(kind, schemes[kind])
        if kernels[kind].fn is None and kind != "opac_special":
            print(f"[info] physics.{kind} is None")

    ck = schemes["opac_line"] == "ck"
    ck_mix = _parse_ck_mix(cfg) if ck else None
    mode = "os" if not ck else ("ck_trans" if ck_mix is CkMix.TRANS else "ck")
    # Transmission builds every geometry from single columns (build_model_trans); spec.rt is
    # the single-column kernel, also usable directly.
    # Likewise emission: emission_1_5d runs the single-column emission kernel per column.
    if rt_scheme.startswith("transit"):
        rt_key = f"transit_1d/{mode}"
    elif rt_scheme.startswith("emission"):
        rt_key = f"emission_1d/{mode}"
    else:
        rt_key = f"{rt_scheme}/{mode}"
    if rt_scheme.startswith("emission") and rt_scheme != f"emission_{geometry}":
        raise ValueError(f"physics.rt_scheme='{rt_scheme}' does not match the {geometry} model builder.")
    rt_entry = KR.get("rt", rt_key, "physics.rt_scheme")
    rt = rt_entry.fn
    if rt_scheme.startswith("emission"):
        rt = partial(rt, emission_solver=get_emission_solver(getattr(phys, "em_scheme", "eaa")))
    _check_no_cloud_radius(phys)

    return ModelSpec(
        geometry=geometry,
        rt_scheme=rt_scheme,
        tp=kernels["vert_Tp"].fn,
        alt=kernels["vert_alt"].fn,
        chem=kernels["vert_chem"].fn,
        mu=kernels["vert_mu"].fn,
        cloud_profile=kernels["vert_cloud"].fn,
        line=kernels["opac_line"].fn,
        ray=kernels["opac_ray"].fn,
        cia=kernels["opac_cia"].fn,
        special=kernels["opac_special"].fn,
        cloud=kernels["opac_cloud"].fn,
        rt=rt,
        ck=ck,
        ck_mix=ck_mix,
        refraction=_parse_refraction(phys),
        t_interp=_parse_t_interp(cfg),
        cloud_interp=_parse_interp(cfg, "cloud_interp"),
        contri_func=bool(getattr(phys, "contri_func", False)),
        is_brown_dwarf=emission_mode in _BROWN_DWARF,
        schemes={k: str(v).strip().lower() for k, v in schemes.items()},
        cache={kind: k.cache for kind, k in kernels.items() if k.cache},
        condensate=_parse_condensate(phys),
        cond_width=float(getattr(phys, "cond_width", None) or 20.0),
    )


def _parse_condensate(phys) -> Optional[str]:
    """``physics.cloud_condensate`` (e.g. Mg2SiO4), or None."""
    raw = getattr(phys, "cloud_condensate", None)
    if raw is None or str(raw).strip().lower() in ("none", "off", "false"):
        return None
    from .vert_cloud import CONDENSATES
    name = {k.lower(): k for k in CONDENSATES}.get(str(raw).strip().lower())
    if name is None:
        raise ValueError(f"physics.cloud_condensate must be one of {sorted(CONDENSATES)} or None, got {raw!r}.")
    return name


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _param_names(cfg) -> set:
    return {str(p.name) for p in getattr(cfg, "params", []) if getattr(p, "name", None) is not None}


def validate_model(cfg, spec: ModelSpec, opac_cache: Mapping[str, jnp.ndarray]) -> None:
    """Raise at build time on any config / kernel / data inconsistency."""
    for kind, keys in spec.cache.items():
        missing = [k for k in keys if k not in opac_cache]
        if missing:
            raise RuntimeError(
                f"physics.{kind}='{spec.schemes[kind]}' needs opacity tables that were not "
                f"loaded: {missing}. Check cfg.opac."
            )

    names = _param_names(cfg)
    transit = spec.rt_scheme.startswith("transit")
    # f_cloud (clear / cloudy area mix) needs one column per sector; transit_2d / 3d vary the cloud by slice
    if transit and spec.geometry not in ("1d", "1_5d", "1_5d_map") and any(split_limb_tag(n)[0] == "f_cloud" for n in names):
        raise ValueError(f"f_cloud (partial cloud cover) needs one column per sector (transit_1d / 1_5d / 1_5d_map), not "
                         f"{spec.rt_scheme}: let the cloud vary through the column parameters (or physics.maps).")
    if spec.schemes.get("vert_Tp") == "strat_rcb":
        from .vert_Tp import STRAT_RCB_PARAMS
        bases = {split_limb_tag(n)[0] for n in names}
        # Isothermal T_field with T_field_target: T_strat sets T_strat per column (rest untagged)
        from .shallow_water import sw_settings as _sws
        _sw = _sws(cfg, spec.geometry) if transit and spec.geometry in ("1_5d_map", "3d") else None
        field_strat = _sw is not None and _sw.mode == "isothermal" and _sw.target == "T_strat"
        if field_strat:
            bases.add("T_strat")
        miss = [b for b in STRAT_RCB_PARAMS if b not in bases]
        if miss:
            raise ValueError(f"vert_Tp: strat_rcb needs {miss}: T_strat [K] above p_strat, T_deep [K] at the "
                             "radiative-convective boundary p_rcb, pressures in log10 bar (e.g. "
                             "{name: log_10_p_strat, dist: delta, value: -1.0}, {name: log_10_p_rcb, dist: delta, "
                             "value: 1.0}).")
        multi = ((transit and spec.geometry != "1d") or spec.rt_scheme == "emission_1_5d") and not field_strat
        unshared = [b for b in STRAT_RCB_PARAMS[1:] + ("kappa_ad",) if b in bases and multi
                    and any(split_limb_tag(n)[0] == b and split_limb_tag(n)[1] != "joint" for n in names)]
        if unshared:
            raise ValueError(f"vert_Tp: strat_rcb in {spec.rt_scheme}: {unshared} describe the shared interior "
                             "below the RCB; give them with _joint (only T_strat varies per column).")
    if spec.refraction is Refraction.CUTOFF:
        # The transit RT is being unified for 1D/1.5D/2D/3D (RT_trans_geometry + RT_trans_core_*);
        # refraction (refraction.py) is not wired into it yet.
        raise NotImplementedError(
            "physics.refraction: cutoff is temporarily unavailable while the transmission RT is "
            "being unified (1D/1.5D/2D/3D). Use physics.refraction: None."
        )

    if spec.ck_mix is CkMix.TRANS:
        if not transit:
            raise NotImplementedError("ck_mix: TRANS is only supported for transit rt_schemes.")
        if spec.contri_func:
            raise ValueError("physics.contri_func=True is not supported with opac.ck_mix=TRANS. "
                             "Use ck_mix=RORR/PRAS or disable contribution functions.")

    if spec.condensate is not None:
        if spec.cloud is None or spec.schemes.get("vert_cloud", "none") == "none":
            raise ValueError("physics.cloud_condensate masks the cloud by its stability: set vert_cloud / opac_cloud.")
        if not any(split_limb_tag(n)[0] == "cond_MH" for n in names):
            raise ValueError(f"physics.cloud_condensate: {spec.condensate} needs cond_MH, the [M/H] (dex) of its "
                             "condensation curve, e.g. {name: cond_MH, dist: delta, value: 0.0} "
                             "(cond_MH_joint in multi-column models).")

    if str(getattr(cfg.physics, "iceberg_cloud", False)).strip().lower() in ("true", "1", "yes", "on"):
        if not transit:
            raise NotImplementedError("physics.iceberg_cloud is for transit rt_schemes.")
        has = lambda base: base in names or f"{base}_joint" in names
        if has("log_10_k_cld"):          # POSEIDON grey deck (benchmarks): kappa [m^-1] below P_cld
            if not has("log_10_p_cld"):
                raise ValueError("physics.iceberg_cloud with log_10_k_cld (grey deck, m^-1) needs log_10_p_cld [bar].")
        elif spec.cloud is None:
            raise ValueError("physics.iceberg_cloud masks the column cloud in angle: set vert_cloud / opac_cloud "
                             "(e.g. slab + grey_profile), or give the POSEIDON deck (log_10_k_cld, log_10_p_cld).")
        if any(split_limb_tag(n)[0] == "f_cloud" for n in names):
            raise ValueError("physics.iceberg_cloud sets the cloud cover with f_cld; remove f_cloud.")
        if spec.contri_func:
            raise NotImplementedError("physics.iceberg_cloud does not support contri_func.")

    from .shallow_water import missing_params, sw_settings
    sw = sw_settings(cfg, spec.geometry) if transit else None
    if sw is not None:
        two = sw.mode == "two_profile"
        if two:
            # Reference atmospheres _day (h = 1) / _night (h = 0); shape parameters _joint
            from .limb_asymmetry import validate_limb_parameter_names
            # Per-limb <name>_east / <name>_west pairs: set per sector, not mixed
            limb = {n for n in names if split_limb_tag(n)[1] in ("east", "west")}
            if limb:
                if spec.geometry not in ("1_5d_map", "3d"):
                    raise ValueError(f"_east / _west parameters {sorted(limb)} need transit_1_5d_map / transit_2d / transit_3d.")
                for b in sorted({split_limb_tag(n)[0] for n in limb}):
                    if not {f"{b}_east", f"{b}_west"} <= set(names):
                        raise ValueError(f"Per-limb parameter {b}: give both {b}_east and {b}_west.")
                    if b.startswith(("delta_", "frac_")):
                        raise ValueError(f"Per-limb parameters are absolute ({b}): give {b.split('_', 1)[1]}_east / _west.")
                    other = [n for n in names if n not in limb and split_limb_tag(n)[0] == b]
                    if other:
                        raise ValueError(f"{b} is given per limb (_east / _west) and also as {other}: use one.")
            names = [n for n in names if n not in limb]
            validate_limb_parameter_names(names, ("day", "night"))
            field_names = {split_limb_tag(n)[0] for n in names if split_limb_tag(n)[1] == "joint"}
            amp = [k for k in ("T_nightside", "dT_eq", "T_term", "dT_DN")
                   if any(split_limb_tag(n)[0] == k for n in names)]
            if amp:
                raise ValueError(f"T_field_mode: two_profile takes the amplitude from the _day / _night "
                                 f"profiles: remove {amp}.")
            if "M_p" in {split_limb_tag(n)[0] for n in names}:
                raise NotImplementedError("T_field_mode: two_profile needs log_10_g, not M_p.")
            if spec.ck_mix is CkMix.PRAS:
                raise NotImplementedError("T_field_mode: two_profile does not support ck_mix: PRAS.")
            from .shallow_water import map_requirements, parse_maps
            maps = parse_maps(cfg.physics)
            for key, m in maps.items():
                thr, fields = map_requirements(m)
                miss = [t for t in thr if t not in field_names]
                if miss:
                    raise ValueError(f"physics.maps.{key}: step threshold parameter(s) {miss} must be "
                                     f"given with _joint (e.g. {miss[0]}_joint).")
                for model, prefix in fields:
                    own = {n[len(prefix):] for n in field_names if prefix and n.startswith(prefix)}
                    miss = missing_params(model, field_names | own, "two_profile")
                    if miss:
                        raise ValueError(f"physics.maps.{key}: field {model!r} needs _joint parameters "
                                         f"{[prefix + k for k in miss]} (or unprefixed).")
            if sw.cloud == "cold":
                if "T_c" not in field_names:
                    raise ValueError("physics.T_field_cloud: cold needs the cold-trap temperature T_c_joint [K].")
                if spec.cloud is None:
                    raise ValueError("physics.T_field_cloud: cold sets the cloud cover: set vert_cloud / opac_cloud.")
                if any(split_limb_tag(n)[0] == "f_cloud" for n in names) or "f_cloud" in maps:
                    raise ValueError("physics.T_field_cloud: cold sets the cloud cover: remove f_cloud.")
                if "cloud" in maps and spec.geometry == "1_5d_map":
                    raise ValueError("physics.T_field_cloud: cold and physics.maps.cloud both set the limb cloud: use one.")
                if str(getattr(cfg.physics, "iceberg_cloud", False)).strip().lower() in ("true", "1", "yes", "on"):
                    raise ValueError("physics.T_field_cloud and physics.iceberg_cloud both place the cloud: use one.")
            elif "T_c" in field_names:
                raise ValueError("T_c is the cold-trap temperature of physics.T_field_cloud: cold; set it or remove T_c.")
            from .shallow_water import sh_field_names
            for tgt, pre in sw.sh_fields:
                if tgt.startswith("log_10_f_") or tgt.startswith("T_") or tgt in ("log_10_p_strat", "log_10_p_rcb", "kappa_ad"):
                    raise ValueError(f"physics.sh_fields.{tgt}: in two_profile mode the T-p and chemistry come from the "
                                     "mixed _day / _night profiles; only column parameters (cloud, f_cloud in transit_1_5d_map) can be "
                                     "SH fields. Use T_field_mode: isothermal for chemistry fields.")
                if tgt == "f_cloud" and spec.geometry != "1_5d_map":
                    raise ValueError("physics.sh_fields.f_cloud needs one column per sector (transit_1_5d_map).")
                given = [n for n in names if split_limb_tag(n)[0] == tgt]
                if given or tgt in maps:
                    raise ValueError(f"physics.sh_fields sets {tgt} per column from its SH field: remove "
                                     f"{given or 'physics.maps.' + tgt}.")
                own = sh_field_names(pre)
                if own[0] not in field_names:
                    raise ValueError(f"physics.sh_fields.{tgt} needs {own[0]}_joint (the terminator mean; "
                                     f"optional {', '.join(o + '_joint' for o in own[1:])}).")
                stray = [n for n in names if n.startswith(pre) and split_limb_tag(n)[0] not in own]
                bad_tag = [n for n in names if n.startswith(pre) and split_limb_tag(n)[1] != "joint"]
                if stray or bad_tag:
                    raise ValueError(f"physics.sh_fields.{tgt}: {stray or bad_tag}; use {[o + '_joint' for o in own]}.")
            if "cloud" in maps:
                if spec.cloud is None:
                    raise ValueError("physics.maps.cloud scales the cloud opacity: set vert_cloud / opac_cloud.")
                if str(getattr(cfg.physics, "iceberg_cloud", False)).strip().lower() in ("true", "1", "yes", "on"):
                    raise ValueError("physics.maps.cloud and physics.iceberg_cloud both place the cloud: use one.")
        else:
            if getattr(cfg.physics, "maps", None) is not None:
                raise ValueError("physics.maps needs physics.T_field_mode: two_profile.")
            field_names = [n for n in names if n != "T_c"]
            vtp = spec.schemes.get("vert_Tp")
            if sw.target == "T_iso" and vtp not in ("isothermal", "constant"):
                raise ValueError("physics.T_field sets each column's T_iso: use vert_Tp: isothermal, "
                                 "physics.T_field_target: T_strat with vert_Tp: strat_rcb, "
                                 "or physics.T_field_mode: two_profile.")
            if sw.target == "T_strat" and vtp != "strat_rcb":
                raise ValueError("physics.T_field_target: T_strat needs vert_Tp: strat_rcb.")
            if sw.target in names:
                raise ValueError(f"physics.T_field sets {sw.target} per column: remove the {sw.target} parameter.")
            if sw.cloud == "cold":
                if "T_c" not in names:
                    raise ValueError("physics.T_field_cloud: cold needs the cold-trap temperature T_c [K].")
                if spec.cloud is None:
                    raise ValueError("physics.T_field_cloud: cold sets the cloud cover: set vert_cloud / opac_cloud.")
                if "f_cloud" in names:
                    raise ValueError("physics.T_field_cloud: cold sets the cloud cover: remove f_cloud.")
                if str(getattr(cfg.physics, "iceberg_cloud", False)).strip().lower() in ("true", "1", "yes", "on"):
                    raise ValueError("physics.T_field_cloud and physics.iceberg_cloud both place the cloud: use one.")
            elif "T_c" in names:
                raise ValueError("T_c is the cold-trap temperature of physics.T_field_cloud: cold; set it or remove T_c.")
            from .shallow_water import sh_field_names
            for tgt, pre in sw.sh_fields:
                if tgt == "f_cloud" and spec.geometry != "1_5d_map":
                    raise ValueError("physics.sh_fields.f_cloud needs one column per sector (transit_1_5d_map).")
                if tgt in names:
                    raise ValueError(f"physics.sh_fields sets {tgt} per column from its SH field: remove the {tgt} parameter.")
                if tgt == sw.target or (tgt == "f_cloud" and sw.cloud == "cold"):
                    raise ValueError(f"physics.sh_fields.{tgt} clashes with the T field / T_field_cloud.")
                own = sh_field_names(pre)
                if own[0] not in names:
                    raise ValueError(f"physics.sh_fields.{tgt} needs {own[0]} (the terminator mean; "
                                     f"optional {', '.join(own[1:])}).")
                stray = [n for n in names if n.startswith(pre) and n not in own]
                if stray:
                    raise ValueError(f"physics.sh_fields.{tgt}: unknown {stray}; use {list(own)}.")
            field_names = [n for n in field_names
                           if not any(n.startswith(pre) for _, pre in sw.sh_fields)]
        missing = missing_params(sw.model, field_names, sw.mode, sw.anchor)
        if sw.anchor != "nightside":
            from .shallow_water import ANCHOR_PARAMS
            clash = [k for k in ANCHOR_PARAMS["nightside"] if k in field_names and k not in ANCHOR_PARAMS[sw.anchor]]
            if clash:
                raise ValueError(f"physics.sw_anchor: {sw.anchor} replaces T_nightside / dT_eq by "
                                 f"{ANCHOR_PARAMS[sw.anchor]}: remove {clash}.")
        if missing:
            hint = (" The wave speed needs c_wave, or the fixed planet values T_eq [K] and mu_wave [g/mol] "
                    "(e.g. {name: T_eq, dist: delta, value: 1450}); P_rot [days] is fixed too."
                    if sw.model == "hp" else "")
            raise ValueError(f"physics.T_field model {sw.model!r} needs parameters {missing} "
                             f"({'with _joint' if two else 'untagged names'}).{hint}")
        # Isothermal mode: physics params untagged; offset_<group>_joint and c_joint keep _joint
        tagged = [n for n in names if split_limb_tag(n)[1] is not None
                  and not (split_limb_tag(n)[1] == "joint" and (n.startswith("offset_") or n == "c_joint"))]
        if tagged and not two:
            raise ValueError("physics.T_field uses untagged (shared) physics parameters "
                             f"(only offset_<group>_joint and c_joint keep _joint); got {tagged}.")
        if spec.contri_func:
            raise NotImplementedError("physics.T_field does not support contri_func.")
        return

    if spec.rt_scheme == "emission_1_5d":
        from .limb_asymmetry import ANCHOR_TAGS, validate_limb_parameter_names
        validate_limb_parameter_names(names, ANCHOR_TAGS["emission_1_5d"])
        if "f_area_joint" not in names:
            raise ValueError("emission_1_5d needs f_area_joint: the area fraction of column c1 "
                             "(column c2 covers 1 - f_area_joint).")
        return

    if transit and spec.geometry == "1_5d":
        from .limb_asymmetry import ANCHOR_TAGS, validate_limb_parameter_names
        scheme = f"transit_{spec.geometry}"
        validate_limb_parameter_names(names, ANCHOR_TAGS[scheme])
        bases = {split_limb_tag(n)[0] for n in names}
        if "M_p" in bases:
            raise NotImplementedError(f"{scheme} does not support M_p-based gravity inference. "
                                      "Provide log_10_g (e.g. log_10_g_joint) instead.")
        if spec.contri_func:
            raise NotImplementedError(f"physics.contri_func=True is not supported for {scheme}.")
        if spec.ck_mix is CkMix.PRAS:
            raise NotImplementedError(f"{scheme} does not support ck_mix: PRAS yet.")
        if spec.ck and str(getattr(cfg.opac, "ck", False)).strip().lower() not in ("true", "1", "yes", "on"):
            raise ValueError(f"{scheme} with physics.opac_line: ck requires opac.ck: True.")


def check_model_traces(cfg, fn: Callable, *args, param_names=None) -> None:
    """Trace ``fn(params, *args)`` once so missing inputs fail at build time.

    Parameters are taken from the free entries of ``cfg.params``; a missing
    key is reported with the kernel that asked for it.
    """
    if param_names is None:
        param_names = [p.name for p in cfg.params if str(getattr(p, "dist", "")).lower() != "delta"]
    dummy = {name: jax.ShapeDtypeStruct((), jnp.float64) for name in param_names}
    try:
        jax.eval_shape(fn, dummy, *args)
    except KeyError as exc:
        frame = traceback.extract_tb(exc.__traceback__)[-1]
        raise ValueError(
            f"Forward model needs {exc} (looked up in {frame.name}, "
            f"{frame.filename.rsplit('/', 1)[-1]}:{frame.lineno}). If this is a parameter, "
            "add it to cfg.params."
        ) from None


# ---------------------------------------------------------------------------
# Runtime arguments
#
# A jitted function bakes any array it captures into the compiled program as a
# constant, so the opacity tables are handed to jit as arguments instead.
# ---------------------------------------------------------------------------

def attach_runtime(forward_model: Callable, impl: Callable, runtime_args: tuple) -> Callable:
    """Record the jitted ``impl(params, *runtime_args)`` behind ``forward_model``."""
    forward_model.impl = impl
    forward_model.runtime_args = runtime_args
    return forward_model


def runtime_args_of(fm: Callable) -> Optional[tuple]:
    """Arrays to pass through jit for ``fm``; None if ``fm`` has none attached."""
    return getattr(fm, "runtime_args", None)


def bind_runtime(fm: Callable, runtime: Optional[tuple]) -> Callable:
    """``fm`` reading its arrays from ``runtime``, usually a jit argument."""
    if runtime is None:
        return fm
    return lambda params: fm.impl(params, *runtime)


# ---------------------------------------------------------------------------
# Model building blocks
# ---------------------------------------------------------------------------

def extract_fixed_params(cfg, geometry: str = "1d") -> Dict[str, jnp.ndarray]:
    """Delta-distribution parameters and physics.cloud_dist as a fixed-params dict."""
    fixed: Dict[str, jnp.ndarray] = {}
    for param in cfg.params:
        if param.dist == "delta":
            raw = getattr(param, "value", None)
            if isinstance(raw, str):
                low = raw.strip().lower()
                raw = (low == "true") if low in ("true", "false") else float(raw)
            fixed[param.name] = jnp.asarray(raw)

    cloud_dist_raw = getattr(cfg.physics, "cloud_dist", None)
    if cloud_dist_raw is not None:
        s = str(cloud_dist_raw).lower().strip()
        if s in ("1", "mono", "monodisperse"):
            code = 1
        elif s in ("2", "log_normal", "lognormal", "log-normal", "ln"):
            code = 2
        else:
            raise ValueError("physics.cloud_dist must be 'mono' or 'log_normal' (or 1/2).")
        # 1.5D shares it across limbs via the _joint tag.
        key = "cloud_dist_joint" if geometry in ("1_5d", "1_5d_map", "3d") else "cloud_dist"
        fixed[key] = jnp.asarray(code, dtype=jnp.int32)
    return fixed


def make_mu_kernel(cfg, spec: ModelSpec, trace_species: tuple) -> Callable:
    """Mean-molecular-weight kernel; constant-VMR chemistry uses a fixed species list."""
    if spec.chem not in (constant_vmr, constant_vmr_clr):
        return spec.mu
    mu_mode = str(getattr(cfg.physics, "vert_mu", "auto")).lower()
    if mu_mode not in ("auto", "dynamic", "variable", "vmr"):
        return spec.mu

    base_names = {split_limb_tag(n)[0] for n in _param_names(cfg)}
    include_h = "log_10_H_over_H2" in base_names
    species = tuple(dict.fromkeys((*trace_species, "H2", "He", *(("H",) if include_h else ()))))
    compute_mu_fast = build_compute_mu(species)
    allow_const = mu_mode == "auto"

    def mu_kernel(params, vmr_lay, nlay):
        if allow_const and "mu" in params:
            return constant_mu(params, nlay)
        if "__mu_lay__" in vmr_lay:
            return vmr_lay["__mu_lay__"]
        return compute_mu_fast(vmr_lay)

    return mu_kernel


def _cloud_profile_caller(fn: Callable) -> Callable:
    """Wrap a vert_cloud kernel as ``(p_lev, p_lay, ...) -> (q_c_lay, cloud_cover_lay)``.

    Kernels that accept ``p_lev`` get the level grid so partial layers can be
    filled fractionally; kernels that accept ``return_cover`` also report the
    fraction of each layer inside the cloud. Other (user) kernels keep the plain
    signature, and their cover is ``q_c_lay > 0``.
    """
    try:
        sig_params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        sig_params = {}
    takes_p_lev = "p_lev" in sig_params
    takes_cover = "return_cover" in sig_params

    def call(p_lev, p_lay, T_lay, mu_lay, rho_lay, nd_lay, params):
        kw = {"p_lev": p_lev} if takes_p_lev else {}
        if takes_cover:
            return fn(p_lay, T_lay, mu_lay, rho_lay, nd_lay, params, return_cover=True, **kw)
        q_c_lay = fn(p_lay, T_lay, mu_lay, rho_lay, nd_lay, params, **kw)
        return q_c_lay, (q_c_lay > 0.0).astype(q_c_lay.dtype)

    return call


def resolve_gravity(params):
    """Fixed-mass gravity: with ``M_p`` [M_jup] and ``R_p`` [R_jup] but no ``log_10_g``, set
    ``log_10_g = log10(G M_p / R_p**2)`` at R_p (the radius at p_ref), as POSEIDON does with a fixed
    planet mass and a free reference radius. Given ``log_10_g`` (with or without ``M_p``), params are
    returned unchanged; with both ``M_p`` and ``log_10_g`` the radius follows from them (``column``).
    """
    if "M_p" in params and "log_10_g" not in params and "R_p" in params:
        g = G * params["M_p"] * M_jup / (params["R_p"] * R_jup) ** 2
        return {**params, "log_10_g": jnp.log10(g)}
    return params


def make_profile_fn(spec: ModelSpec, chem: Callable, nlay: int) -> Callable:
    """Return ``profiles(params) -> prof`` with the pressure grid, T-p and chemistry.

    ``prof`` holds ``p_lev``, ``p_lay``, ``T_lev``, ``T_lay`` and ``vmr_lay``. Multi-column
    transmission computes these for anchor columns and interpolates them for the rest
    before ``make_column_fn``.
    """
    from . import profile_io

    file_grid = spec.schemes.get("vert_Tp") == "file"
    if file_grid:
        p_lev_file, p_lay_file = profile_io.profile_grid()
        nlay = int(p_lay_file.shape[0])
    kzz_file = profile_io.profile_kzz() if file_grid and profile_io.has_kzz_profile() else None
    nlev = nlay + 1

    def profiles(params):
        params = resolve_gravity(params)
        if file_grid:
            # Layers (and derived levels) of the user T-p-mu-Kzz file
            p_lev, p_lay = p_lev_file, p_lay_file
        else:
            p_lev = jnp.logspace(jnp.log10(params["p_bot"] * bar), jnp.log10(params["p_top"] * bar), nlev)
            p_lay = (p_lev[1:] - p_lev[:-1]) / jnp.log(p_lev[1:] / p_lev[:-1])
        T_lev, T_lay = spec.tp(p_lev, params)
        # A Kzz profile from the file reaches chemistry (quench_approx) as params["Kzz_lay"]
        chem_params = params if kzz_file is None else {**params, "Kzz_lay": kzz_file}
        vmr_lay = chem(p_lay, T_lay, chem_params, nlay)
        return {"p_lev": p_lev, "p_lay": p_lay, "T_lev": T_lev, "T_lay": T_lay, "vmr_lay": vmr_lay}

    return profiles


def make_column_fn(spec: ModelSpec, mu: Callable, nlay: int) -> Callable:
    """Return ``column(prof, params, wl, opac) -> (state, params)`` from given profiles.

    Adds the radius, mean molecular weight, hydrostatic altitude, densities and cloud
    profile to the T-p and chemistry in ``prof`` (from ``make_profile_fn``, or
    interpolated between anchor columns). With ``M_p`` and ``log_10_g`` the radius follows from mass
    and gravity and is written back as ``R_p`` so altitude kernels use the same radius as the RT; with
    ``M_p`` and ``R_p`` but no ``log_10_g`` the gravity follows from them (``resolve_gravity``).
    """
    from . import profile_io

    file_grid = spec.schemes.get("vert_Tp") == "file"
    if file_grid:
        nlay = int(profile_io.profile_grid()[1].shape[0])
    kzz_file = profile_io.profile_kzz() if file_grid and profile_io.has_kzz_profile() else None
    cloud_profile = _cloud_profile_caller(spec.cloud_profile)

    def column(prof, params, wl, opac):
        params = resolve_gravity(params)
        if "M_p" in params:
            M_p = params["M_p"] * M_jup
            g = 10.0 ** params["log_10_g"]
            R0 = jnp.sqrt((G * M_p) / g)
            params = {**params, "R_p": R0 / R_jup}
        else:
            R0 = params["R_p"] * R_jup

        p_lev, p_lay, T_lev, T_lay, vmr_lay = (prof[k] for k in ("p_lev", "p_lay", "T_lev", "T_lay", "vmr_lay"))
        mu_lay = mu(params, vmr_lay, nlay)
        z_lev, z_lay, dz = spec.alt(p_lev, T_lay, mu_lay, params)
        rho_lay = (mu_lay * amu * p_lay) / (kb * T_lay)
        nd_lay = p_lay / (kb * T_lay)
        q_c_lay, cloud_cover_lay = cloud_profile(p_lev, p_lay, T_lay, mu_lay, rho_lay, nd_lay, params)
        if spec.condensate is not None:
            # Cloud only where the condensate is stable (T below condensation curve, smooth step)
            s_cond = condensation_fraction(spec.condensate, p_lay, T_lay, params["cond_MH"], spec.cond_width)
            q_c_lay, cloud_cover_lay = q_c_lay * s_cond, cloud_cover_lay * s_cond

        state: ModelState = {
            "nwl": wl.shape[0],
            "nlay": nlay,
            "wl": wl,
            "R0": R0,
            "R_s": params["R_s"] * R_sun,
            "p_lev": p_lev,
            "p_lay": p_lay,
            "T_lev": T_lev,
            "T_lay": T_lay,
            "z_lev": z_lev,
            "z_lay": z_lay,
            "dz": dz,
            "mu_lay": mu_lay,
            "rho_lay": rho_lay,
            "nd_lay": nd_lay,
            "q_c_lay": q_c_lay,
            "cloud_cover_lay": cloud_cover_lay,
            "vmr_lay": vmr_lay,
            "contri_func": spec.contri_func,
            "refraction_mode": int(spec.refraction),
            "opac_T_interp": T_INTERP_SCHEMES.index(spec.t_interp),
            "opac_cloud_interp": T_INTERP_SCHEMES.index(spec.cloud_interp),
        }
        if "cloud_nk_n" in opac:
            state["cloud_nk_n"] = opac["cloud_nk_n"]
            state["cloud_nk_k"] = opac["cloud_nk_k"]
        if kzz_file is not None:
            state["Kzz_lay"] = kzz_file
        for key in profile_io.CLOUD_CACHE_KEYS + CLOUD_OPTICS_CACHE:
            if key in opac:
                state[key] = opac[key]
        if spec.ck_mix is not None:
            state["ck_mix"] = int(spec.ck_mix)
        return state, params

    return column


def make_atmosphere_fn(spec: ModelSpec, chem: Callable, mu: Callable, nlay: int) -> Callable:
    """Return ``atmosphere(params, wl, opac) -> (state, params)``: profiles then the column.

    Builds the pressure grid, T-p, chemistry (``make_profile_fn``) and then mu, altitude,
    densities and cloud profile (``make_column_fn``).
    """
    profiles = make_profile_fn(spec, chem, nlay)
    column = make_column_fn(spec, mu, nlay)

    def atmosphere(params, wl, opac):
        return column(profiles(params), params, wl, opac)

    return atmosphere


def make_opacity_fn(spec: ModelSpec) -> Callable:
    """Return ``opacities(state, params, opac) -> components`` (disabled sources are zero)."""

    def opacities(state, params, opac):
        k_cld, ssa, g = zero_cloud_opacity(state, params)
        comps = {
            "line": zero_ck_opacity(state, opac, params) if spec.ck else zero_line_opacity(state, params),
            "rayleigh": zero_ray_opacity(state, params),
            "cia": zero_cia_opacity(state, params),
            "special": zero_special_opacity(state, params),
            "cloud": k_cld,
            "cloud_ssa": ssa,
            "cloud_g": g,
        }
        if spec.line is not None:
            if spec.ck_mix is CkMix.TRANS:
                # Per-species tables; mixing happens in the RT.
                comps["line_perspecies"], comps["vmr_perspecies"] = compute_ck_opacity_perspecies(
                    state, opac, params)
            else:
                comps["line"] = spec.line(state, opac, params)
        for key, kernel in (("rayleigh", spec.ray), ("cia", spec.cia), ("special", spec.special)):
            if kernel is not None:
                comps[key] = kernel(state, opac, params)
        if spec.cloud is not None:
            comps["cloud"], comps["cloud_ssa"], comps["cloud_g"] = spec.cloud(state, params)
        return comps

    return opacities

"""
chem_fastchem_grid_jax.py
=========================
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import re

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.interpolate import RegularGridInterpolator

from .data_constants import CHEM_SPECIES_DATA

__all__ = [
    "FastChemGridModel",
    "load_fastchem_grid",
    "load_fastchem_grid_species",
    "resolve_grid_path",
    "resolve_species_indices",
    "select_species",
    "interpolate_profile_scan",
    "interpolate_profile_vmap",
    "comp_values_from_params",
    "PchipGridInterpolator",
    "COMP_PARAMS_MH_CO",
    "COMP_PARAMS_MH_CH_OH",
]


_REQUIRED_KEYS_LINEAR = (
    "temperature",
    "pressure",
    "M_H",
    "C_O",
    "mixing_ratios",
    "mean_molecular_weight",
    "species_names",
)

_REQUIRED_KEYS_LOG10 = (
    "log10_temperature",
    "log10_pressure",
    "log10_M_H",
    "log10_C_O",
    "log10_mixing_ratios",
    "log10_mean_molecular_weight",
    "species_names",
)

# 5D grid: (T, p, [M/H], [C/H], [O/H]); metals other than C and O scale with [M/H] (all axes in dex).
_REQUIRED_KEYS_LOG10_CH_OH = (
    "log10_temperature",
    "log10_pressure",
    "log10_M_H",
    "log10_C_H",
    "log10_O_H",
    "log10_mixing_ratios",
    "log10_mean_molecular_weight",
    "species_names",
)

# Retrieval parameter feeding each composition axis, in grid-axis order.
COMP_PARAMS_MH_CO = ("M_to_H", "C_to_O")
COMP_PARAMS_MH_CH_OH = ("M_to_H", "C_to_H", "O_to_H")


def _safe_log10_axis(name: str, arr: np.ndarray) -> np.ndarray:
    """Return log10(arr) for a strictly positive 1D axis."""
    if np.any(arr <= 0.0):
        raise ValueError(
            f"FastChem grid axis '{name}' must be strictly positive for log10 interpolation."
        )
    return np.log10(arr)


def _decode_species_names(values: np.ndarray) -> tuple[str, ...]:
    out: list[str] = []
    for raw in values:
        if isinstance(raw, (bytes, np.bytes_)):
            out.append(raw.decode("utf-8"))
        else:
            out.append(str(raw))
    return tuple(out)


def _assert_strictly_increasing(name: str, arr: np.ndarray) -> None:
    if arr.ndim != 1:
        raise ValueError(f"FastChem grid axis '{name}' must be 1D; got shape {arr.shape}.")
    if np.any(np.diff(arr) <= 0.0):
        raise ValueError(f"FastChem grid axis '{name}' must be strictly increasing.")


def _canonical_formula(name: str) -> str:
    """Convert FastChem-like symbol to compact formula (e.g., C1O1 -> CO)."""
    text = str(name).strip()
    if not text:
        return text
    if text in ("e-", "e+"):
        return text
    # Preserve charged-species symbols exactly (e.g., H1-, V1+, Cr+).
    if "+" in text or "-" in text:
        return text

    text = re.sub(r"_[0-9]+$", "", text)  # Drop isotopologue suffixes like _1.
    tokens = re.findall(r"([A-Z][a-z]?)([0-9]*)", text)
    if not tokens:
        return text

    parts: list[str] = []
    for elem, count_str in tokens:
        count = int(count_str) if count_str else 1
        if count == 1:
            parts.append(elem)
        else:
            parts.append(f"{elem}{count}")
    return "".join(parts)


def _build_symbol_maps() -> tuple[dict[str, str], dict[str, str]]:
    symbol_to_fastchem: dict[str, str] = {}
    fastchem_to_symbol: dict[str, str] = {}
    for row in CHEM_SPECIES_DATA:
        sym = str(row["symbol"])
        fc = str(row["fastchem_symbol"])
        symbol_to_fastchem[sym] = fc
        fastchem_to_symbol.setdefault(fc, sym)
    return symbol_to_fastchem, fastchem_to_symbol


@dataclass(frozen=True)
class FastChemGridModel:
    """A FastChem grid over (T, p, composition axes...).

    ``comp_params`` names the retrieval parameter feeding each composition axis, in axis order:
    ("M_to_H", "C_to_O") for the 4D grid, ("M_to_H", "C_to_H", "O_to_H") for the 5D [C/H], [O/H]
    grid. ``interp_comp`` holds the matching interpolation axes (C/O in log10; [X/H] already dex).
    ``C_O`` / ``interp_C_O`` are None for the 5D grid.
    """
    temperature: jnp.ndarray
    pressure: jnp.ndarray
    M_H: jnp.ndarray
    C_O: jnp.ndarray | None
    interp_temperature: jnp.ndarray
    interp_pressure: jnp.ndarray
    interp_M_H: jnp.ndarray
    interp_C_O: jnp.ndarray | None
    mixing_ratios: jnp.ndarray
    mean_molecular_weight: jnp.ndarray
    use_log_axes: bool
    species_names: tuple[str, ...]
    species_index_raw: dict[str, int]
    species_index_canonical: dict[str, int]
    vmr_interpolator: RegularGridInterpolator | "PchipGridInterpolator"
    mmw_interpolator: RegularGridInterpolator | "PchipGridInterpolator"
    comp_params: tuple[str, ...] = COMP_PARAMS_MH_CO
    interp_comp: tuple[jnp.ndarray, ...] = ()
    interp: str = "pchip"

    @property
    def interp_axes(self) -> tuple[jnp.ndarray, ...]:
        return (self.interp_temperature, self.interp_pressure) + tuple(self.interp_comp)


INTERP_METHODS = ("linear", "pchip")


def _pchip_edge_slope(h0, h1, m0, m1):
    """One-sided three-point end slope, limited as in scipy.interpolate.PchipInterpolator."""
    d = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
    d = jnp.where(jnp.sign(d) != jnp.sign(m0), 0.0, d)
    return jnp.where((jnp.sign(m0) != jnp.sign(m1)) & (jnp.abs(d) > 3.0 * jnp.abs(m0)), 3.0 * m0, d)


def _pchip_interior_slope(h0, h1, m0, m1):
    """Fritsch-Carlson weighted harmonic mean; zero at a local extremum (keeps it monotone)."""
    w1, w2 = 2.0 * h1 + h0, h1 + 2.0 * h0
    ok = m0 * m1 > 0.0
    den = jnp.where(ok, w1 * m1 + w2 * m0, 1.0)
    return jnp.where(ok, (w1 + w2) * m0 * m1 / den, 0.0)


def _pchip_window(xw, yw, k, x):
    """Cubic Hermite in cell k (0..2) of a 4-node window; xw (4,), yw (4, ...) -> (...)."""
    h = jnp.diff(xw)
    hb = h.reshape((3,) + (1,) * (yw.ndim - 1))
    m = jnp.diff(yw, axis=0) / hb
    d = jnp.stack([
        _pchip_edge_slope(hb[0], hb[1], m[0], m[1]),
        _pchip_interior_slope(hb[0], hb[1], m[0], m[1]),
        _pchip_interior_slope(hb[1], hb[2], m[1], m[2]),
        _pchip_edge_slope(hb[2], hb[1], m[2], m[1]),
    ])
    hk = h[k]
    t = (x - xw[k]) / hk
    t2, t3 = t * t, t * t * t
    return ((2 * t3 - 3 * t2 + 1) * yw[k] + (t3 - 2 * t2 + t) * hk * d[k]
            + (-2 * t3 + 3 * t2) * yw[k + 1] + (t3 - t2) * hk * d[k + 1])


class PchipGridInterpolator:
    """Tensor-product PCHIP on a rectilinear grid (JAX, differentiable); a drop-in for the linear
    RegularGridInterpolator used here, called as ``f(points)`` with points (npts, ndim).

    Each axis needs at least 4 nodes. Per axis the query cell is interpolated from a 4-node window
    starting at clip(i - 1, 0, n - 4); the PCHIP slopes on that window equal the global ones at the
    two nodes bounding the cell, so the result matches scipy's
    ``RegularGridInterpolator(method="pchip")`` to rounding when axes are reduced in the same order.
    Here the first axis is reduced first (scipy starts from the last); the difference is a fraction of
    the interpolation error. Points outside the grid are clipped to it.
    """

    def __init__(self, axes, values):
        self.axes = tuple(axes)
        self.values = values
        for ax in self.axes:
            if ax.shape[0] < 4:
                raise ValueError("PCHIP interpolation needs at least 4 nodes on every grid axis.")
        self._lo = jnp.stack([ax[0] for ax in self.axes])
        self._hi = jnp.stack([ax[-1] for ax in self.axes])

    def _point(self, p):
        starts, ks = [], []
        for ax, x in zip(self.axes, p):
            n = ax.shape[0]
            i = jnp.clip(jnp.searchsorted(ax, x, side="right") - 1, 0, n - 2)
            s = jnp.clip(i - 1, 0, n - 4)
            starts.append(s.astype(jnp.int32))
            ks.append((i - s).astype(jnp.int32))
        nd = len(self.axes)
        trail = self.values.shape[nd:]
        block = jax.lax.dynamic_slice(self.values, tuple(starts) + (jnp.int32(0),) * len(trail),
                                      (4,) * nd + trail)
        for d in range(nd):
            xw = jax.lax.dynamic_slice(self.axes[d], (starts[d],), (4,))
            block = _pchip_window(xw, block, ks[d], p[d])
        return block

    def __call__(self, points):
        points = jnp.clip(jnp.asarray(points), self._lo, self._hi)
        return jax.vmap(self._point)(points)


def _make_interpolator(axes, values, interp: str):
    if interp == "linear":
        return RegularGridInterpolator(axes, values, method="linear", bounds_error=False, fill_value=None)
    if interp == "pchip":
        return PchipGridInterpolator(axes, values)
    raise ValueError(f"FastChem grid interpolation must be one of {INTERP_METHODS}, got {interp!r}.")


def resolve_grid_path(grid_path: str | Path) -> Path:
    """Path of a FastChem grid, preferring a .zarr.zip next to a requested .npz.

    The .zarr.zip version (opac_data/DACE_tools/convert_aux_to_zarr.py) holds the same values with one chunk
    per species, so a run reads only its species (~ms instead of ~2 s for the full 5D grid).
    """
    path = Path(grid_path).expanduser().resolve()
    if path.suffix == ".npz":
        zpath = path.with_name(path.name[:-4] + ".zarr.zip")
        if zpath.exists():
            print(f"[FastChem] using {zpath.name} (zarr version of {path.name})")
            return zpath
    if not path.exists():
        raise FileNotFoundError(f"FastChem grid file not found: {path}")
    return path


def _open_grid(path: Path):
    """(array keys, get(key) -> array, get_vmr(key, indices | None) -> array) for .npz or .zarr(.zip)."""
    if path.name.endswith(".zarr.zip") or path.suffix == ".zarr":
        import zarr
        from zarr.storage import ZipStore
        group = zarr.open_group(store=ZipStore(path, mode="r") if path.name.endswith(".zip") else str(path), mode="r")
        keys = set(group.array_keys())

        def get(key):
            return group[key][:]

        def get_vmr(key, indices):
            if indices is None:
                return group[key][:]
            arr = group[key]
            return arr.get_orthogonal_selection((slice(None),) * (arr.ndim - 1) + (list(indices),))
        return keys, get, get_vmr

    data = np.load(path, allow_pickle=False)

    def get_vmr(key, indices):
        arr = data[key]
        return arr if indices is None else arr[..., list(indices)]
    return set(data.files), (lambda key: data[key]), get_vmr


def grid_co_convention(npz_path: "str | Path") -> "str | None":
    """C/O convention of a grid: 'co_total' (kind MH_COtot), 'o_fixed' (MH_CO or no kind), None for [C/H], [O/H]."""
    path = resolve_grid_path(npz_path)
    keys, _, _ = _open_grid(path)
    if all(k in keys for k in _REQUIRED_KEYS_LOG10_CH_OH):
        return None
    kind = None
    if path.name.endswith(".zarr.zip") or path.suffix == ".zarr":
        import zarr
        from zarr.storage import ZipStore
        group = zarr.open_group(store=ZipStore(path, mode="r") if path.name.endswith(".zip") else str(path), mode="r")
        kind = group.attrs.get("kind")
    return "co_total" if kind == "MH_COtot" else "o_fixed"


def _species_index(species_names) -> tuple[dict[str, int], dict[str, int]]:
    raw = {name: i for i, name in enumerate(species_names)}
    canonical: dict[str, int] = {}
    for i, name in enumerate(species_names):
        canonical.setdefault(_canonical_formula(name), i)
    return raw, canonical


def load_fastchem_grid_species(
    grid_path: str | Path,
    species_out: list[str] | tuple[str, ...],
    species_map_override: dict[str, str] | None = None,
    interp: str = "pchip",
) -> tuple[FastChemGridModel, dict[str, int], list[str]]:
    """Load only the grid species needed for ``species_out``.

    Species are resolved from the names alone, then only their mixing ratios are read (from a
    .zarr.zip; a .npz is read whole and sliced). Returns (model holding the resolved species in the
    order of ``species_out``, {species: index in that model}, unmapped species).
    """
    path = resolve_grid_path(grid_path)
    _, get, _ = _open_grid(path)
    raw, canonical = _species_index(_decode_species_names(np.asarray(get("species_names"))))
    from types import SimpleNamespace
    resolved, missing = resolve_species_indices(
        SimpleNamespace(species_index_raw=raw, species_index_canonical=canonical), species_out,
        species_map_override=species_map_override)
    names = tuple(resolved)
    if not names:
        raise ValueError(
            "No requested opacity species could be mapped to FastChem grid species. "
            f"Requested={list(species_out)}"
        )
    model = load_fastchem_grid(path, indices=[resolved[s] for s in names], interp=interp)
    return model, {s: i for i, s in enumerate(names)}, missing


def _fill_failed_points(log10_vmr: np.ndarray, log10_mmw: np.ndarray, name: str) -> None:
    """In place: replace NaN grid points (failed FastChem solves) by their nearest valid point.

    Nearest is measured in grid-index space over all axes, so a failed point on an axis edge takes
    the value of its neighbour one step in. Without this, linear interpolation returns NaN anywhere
    in a cell touching a failed point.
    """
    bad = np.isnan(log10_mmw) | np.isnan(log10_vmr).any(axis=-1)
    n_bad = int(bad.sum())
    if n_bad == 0:
        return
    if n_bad == bad.size:
        raise ValueError(f"FastChem grid {name}: every grid point is NaN.")
    from scipy.ndimage import distance_transform_edt
    nearest = distance_transform_edt(bad, return_distances=False, return_indices=True)
    src = tuple(ix[bad] for ix in nearest)
    log10_mmw[bad] = log10_mmw[src]
    log10_vmr[bad] = log10_vmr[src]
    print(f"[FastChem] {name}: filled {n_bad} failed grid points ({100 * n_bad / bad.size:.2f}%) "
          "from their nearest valid neighbour")


def load_fastchem_grid(npz_path: str | Path, indices: list[int] | None = None,
                       interp: str = "pchip") -> FastChemGridModel:
    """Load and validate a FastChem grid (.npz or .zarr.zip).

    Supported layouts (detected from the keys):
      - (T, p, [M/H], C/O), log10 or linear keys  -> parameters M_to_H, C_to_O
      - (T, p, [M/H], [C/H], [O/H]), log10 keys   -> parameters M_to_H, C_to_H, O_to_H

    With ``indices`` only those species are loaded (in that order); a .zarr.zip then reads only
    their chunks. ``interp`` is "pchip" (default; monotone cubic) or "linear"; see
    `PchipGridInterpolator`. Both work on log10 values over the log10 / dex axes.
    """
    interp = str(interp).lower()
    if interp not in INTERP_METHODS:
        raise ValueError(f"FastChem grid interpolation must be one of {INTERP_METHODS}, got {interp!r}.")
    path = resolve_grid_path(npz_path)
    keys, get, get_vmr = _open_grid(path)

    has_ch_oh = all(k in keys for k in _REQUIRED_KEYS_LOG10_CH_OH)
    has_log10 = all(k in keys for k in _REQUIRED_KEYS_LOG10)
    has_linear = all(k in keys for k in _REQUIRED_KEYS_LINEAR)
    if not (has_ch_oh or has_log10 or has_linear):
        raise ValueError(
            "FastChem grid does not contain a supported key set. "
            f"Missing linear keys: {[k for k in _REQUIRED_KEYS_LINEAR if k not in keys]}; "
            f"missing log10 keys: {[k for k in _REQUIRED_KEYS_LOG10 if k not in keys]}; "
            f"missing [C/H]-[O/H] keys: {[k for k in _REQUIRED_KEYS_LOG10_CH_OH if k not in keys]}"
        )

    def f64(key):
        return np.asarray(get(key), dtype=np.float64)

    CO_np = None
    if has_ch_oh or has_log10:
        interp_T_np = f64("log10_temperature")
        interp_P_np = f64("log10_pressure")
        MH_np = f64("log10_M_H")                       # [M/H] is already dex.
        if has_ch_oh:
            comp_params = COMP_PARAMS_MH_CH_OH
            comp_np = [MH_np, f64("log10_C_H"), f64("log10_O_H")]
            comp_names = ["M_H", "C_H", "O_H"]
        else:
            comp_params = COMP_PARAMS_MH_CO
            log10_CO_np = f64("log10_C_O")
            CO_np = np.power(10.0, log10_CO_np)
            comp_np = [MH_np, log10_CO_np]
            comp_names = ["M_H", "C_O"]
        T_np = np.power(10.0, interp_T_np)
        P_np = np.power(10.0, interp_P_np)
        vmr_np = np.asarray(get_vmr("log10_mixing_ratios", indices), dtype=np.float64)
        mmw_np = f64("log10_mean_molecular_weight")
        _fill_failed_points(vmr_np, mmw_np, path.name)
        log10_vmr = jnp.asarray(vmr_np)
        log10_mmw = jnp.asarray(mmw_np)
    else:
        T_np = f64("temperature")
        P_np = f64("pressure")
        MH_np = f64("M_H")
        CO_np = f64("C_O")
        vmr_np = np.maximum(np.asarray(get_vmr("mixing_ratios", indices), dtype=np.float64), 1e-300)
        mmw_np = np.maximum(f64("mean_molecular_weight"), 1e-300)
        log10_vmr = jnp.log10(jnp.asarray(vmr_np))
        log10_mmw = jnp.log10(jnp.asarray(mmw_np))
        # Always interpolate in log-space: T, P, C/O as log10 axes; M/H is already dex.
        interp_T_np = _safe_log10_axis("temperature", T_np)
        interp_P_np = _safe_log10_axis("pressure", P_np)
        comp_params = COMP_PARAMS_MH_CO
        comp_np = [MH_np, _safe_log10_axis("C_O", CO_np)]
        comp_names = ["M_H", "C_O"]

    species_names = _decode_species_names(np.asarray(get("species_names")))
    if indices is not None:
        species_names = tuple(species_names[i] for i in indices)

    _assert_strictly_increasing("temperature", T_np)
    _assert_strictly_increasing("pressure", P_np)
    for name, ax in zip(comp_names, comp_np):
        _assert_strictly_increasing(name, ax)

    grid_shape = (len(T_np), len(P_np)) + tuple(len(ax) for ax in comp_np)
    if log10_vmr.shape != grid_shape + (len(species_names),):
        raise ValueError(
            "FastChem mixing_ratios shape mismatch: "
            f"expected {grid_shape + (len(species_names),)}, got {log10_vmr.shape}"
        )
    if log10_mmw.shape != grid_shape:
        raise ValueError(
            f"FastChem mean_molecular_weight shape mismatch: expected {grid_shape}, got {log10_mmw.shape}"
        )

    interp_T = jnp.asarray(interp_T_np, dtype=jnp.float64)
    interp_P = jnp.asarray(interp_P_np, dtype=jnp.float64)
    interp_comp = tuple(jnp.asarray(ax, dtype=jnp.float64) for ax in comp_np)
    species_index_raw, species_index_canonical = _species_index(species_names)

    axes = (interp_T, interp_P) + interp_comp
    vmr_interp = _make_interpolator(axes, log10_vmr, interp)
    mmw_interp = _make_interpolator(axes, log10_mmw, interp)

    return FastChemGridModel(
        temperature=jnp.asarray(T_np, dtype=jnp.float64),
        pressure=jnp.asarray(P_np, dtype=jnp.float64),
        M_H=jnp.asarray(MH_np, dtype=jnp.float64),
        C_O=None if CO_np is None else jnp.asarray(CO_np, dtype=jnp.float64),
        interp_temperature=interp_T,
        interp_pressure=interp_P,
        interp_M_H=interp_comp[0],
        interp_C_O=interp_comp[1] if comp_params == COMP_PARAMS_MH_CO else None,
        mixing_ratios=log10_vmr,
        mean_molecular_weight=log10_mmw,
        use_log_axes=True,
        species_names=species_names,
        species_index_raw=species_index_raw,
        species_index_canonical=species_index_canonical,
        vmr_interpolator=vmr_interp,
        mmw_interpolator=mmw_interp,
        comp_params=comp_params,
        interp_comp=interp_comp,
        interp=interp,
    )


def resolve_species_indices(
    model: FastChemGridModel,
    species_out: list[str] | tuple[str, ...],
    species_map_override: dict[str, str] | None = None,
) -> tuple[dict[str, int], list[str]]:
    """Resolve output species names to indices in the FastChem grid."""
    overrides = species_map_override or {}
    sym_to_fc, fc_to_sym = _build_symbol_maps()

    resolved: dict[str, int] = {}
    missing: list[str] = []
    for sp in species_out:
        sp_name = str(sp).strip()
        if not sp_name:
            continue

        candidates: list[str] = []
        ov = overrides.get(sp_name)
        if ov:
            candidates.append(str(ov))
        candidates.append(sp_name)
        if sp_name in sym_to_fc:
            candidates.append(sym_to_fc[sp_name])

        found_idx = None
        for cand in candidates:
            idx = model.species_index_raw.get(cand)
            if idx is None:
                idx = model.species_index_canonical.get(_canonical_formula(cand))
            if idx is None:
                idx = model.species_index_raw.get(fc_to_sym.get(cand, ""))
            if idx is not None:
                found_idx = idx
                break

        if found_idx is None:
            missing.append(sp_name)
        else:
            resolved[sp_name] = int(found_idx)

    return resolved, missing


def select_species(model: FastChemGridModel, indices: list[int]) -> FastChemGridModel:
    """Return a model holding only the species at ``indices``, in that order.

    The grid is embedded as a constant in every jitted likelihood, so keeping only
    the species in use cuts memory and compile time. Interpolation is per species,
    so results are unchanged.
    """
    log10_vmr = model.mixing_ratios[..., jnp.asarray(indices, dtype=jnp.int32)]
    axes = model.interp_axes
    species_names = tuple(model.species_names[i] for i in indices)
    species_index_canonical: dict[str, int] = {}
    for i, name in enumerate(species_names):
        species_index_canonical.setdefault(_canonical_formula(name), i)
    return replace(
        model,
        mixing_ratios=log10_vmr,
        species_names=species_names,
        species_index_raw={name: i for i, name in enumerate(species_names)},
        species_index_canonical=species_index_canonical,
        vmr_interpolator=_make_interpolator(axes, log10_vmr, model.interp),
    )


def comp_values_from_params(model: FastChemGridModel, params) -> tuple[jnp.ndarray, ...]:
    """Composition-axis query values for ``model`` from the parameter dict (in axis order)."""
    missing = [n for n in model.comp_params if n not in params]
    if missing:
        raise KeyError(f"FastChem grid needs parameters {list(model.comp_params)}; missing {missing}.")
    return tuple(params[n] for n in model.comp_params)


def _build_points(
    model: FastChemGridModel,
    T_lay: jnp.ndarray,
    p_lay_bar: jnp.ndarray,
    comp: tuple[jnp.ndarray, ...],
) -> jnp.ndarray:
    """Query points (nlay, 2 + ncomp) in interpolation space, clipped to the grid ("clip" bounds).

    ``comp`` holds the composition values in ``model.comp_params`` order: [M/H], [C/H], [O/H] in dex,
    C/O linear (converted to log10 here).
    """
    if len(comp) != len(model.comp_params):
        raise ValueError(f"Expected {len(model.comp_params)} composition values {model.comp_params}, got {len(comp)}.")
    T_work = jnp.log10(jnp.maximum(T_lay, 1e-300))
    P_work = jnp.log10(jnp.maximum(p_lay_bar, 1e-300))
    cols = [
        jnp.clip(T_work, model.interp_temperature[0], model.interp_temperature[-1]),
        jnp.clip(P_work, model.interp_pressure[0], model.interp_pressure[-1]),
    ]
    for name, value, ax in zip(model.comp_params, comp, model.interp_comp):
        work = jnp.log10(jnp.maximum(value, 1e-300)) if name == "C_to_O" else value
        cols.append(jnp.full_like(cols[0], jnp.clip(work, ax[0], ax[-1])))
    return jnp.stack(cols, axis=-1)


def interpolate_profile_vmap(
    model: FastChemGridModel,
    T_lay: jnp.ndarray,
    p_lay_bar: jnp.ndarray,
    comp: tuple[jnp.ndarray, ...],
    species_idx: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Interpolate a profile using one batched interpolator call.

    ``comp``: composition values in ``model.comp_params`` order (see `comp_values_from_params`).
    """
    points = _build_points(model, T_lay, p_lay_bar, comp)
    log10_vmr_all = model.vmr_interpolator(points)  # (nlay, nspecies)
    log10_mmw = model.mmw_interpolator(points)      # (nlay,)
    log10_vmr = jnp.take(log10_vmr_all, species_idx, axis=-1)
    return jnp.power(10.0, log10_vmr), jnp.power(10.0, log10_mmw)


def interpolate_profile_scan(
    model: FastChemGridModel,
    T_lay: jnp.ndarray,
    p_lay_bar: jnp.ndarray,
    comp: tuple[jnp.ndarray, ...],
    species_idx: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Interpolate a profile layer-by-layer with `lax.scan`."""
    points = _build_points(model, T_lay, p_lay_bar, comp)

    def _step(_, point):
        point_2d = point[None, :]
        log10_vmr_all = model.vmr_interpolator(point_2d)[0]
        log10_mmw = model.mmw_interpolator(point_2d)[0]
        return None, (jnp.take(log10_vmr_all, species_idx, axis=-1), log10_mmw)

    _, (log10_vmr_scan, log10_mmw_scan) = jax.lax.scan(_step, None, points)
    return jnp.power(10.0, log10_vmr_scan), jnp.power(10.0, log10_mmw_scan)

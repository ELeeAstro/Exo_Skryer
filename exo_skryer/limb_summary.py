"""
limb_summary.py
===============

Geometry-independent limb-averaged T, log10 VMR and cloud fraction (1D, 1.5D, 2D, 3D).

Uses the ``limb`` block of each forward-model call (``return_highres=True``; see
``build_model_trans.limb_block``): per-column profiles and column weights in the evening / morning
limb. Weight = sector azimuthal share x overlap of the zenith slice with |theta| <= b / 2,
normalised per limb; b = min(scheme band, ``physics.limb_band_deg``), default 20 deg (narrower than
the 80 deg scheme band, closer to what the spectrum sees). No band: every slice counts.

    Q_L(p) = sum_z w_z,L Q_z(p)          Q_limb(p) = (Q_eve(p) + Q_morn(p)) / 2

Q = T, log10 VMR (averaged in log) and f_cld = slab cover x condensation mask (x maps.cloud,
x f_cloud in 1D). 1D: Q_eve = Q_morn = Q_limb; 1.5D: east / west columns. Two-profile mixing:
T_L = T_night + h_L (T_day - T_night), h_L the band-averaged shape (same in 2D and 3D).

Cloud top: lowest pressure where f_cld >= ``level`` (default 0.5).

Command line (from the repo root)::

    python -m exo_skryer.limb_summary <run> [<run> ...] [--n 500] [--seed 0]

<run> is a config (retrieval_<name>.yaml) or a folder holding retrieval_config.yaml. Writes
``limb_summary.nc`` (dims sample, layer; xarray) to the run's output folder and prints the medians.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import jax
import jax.numpy as jnp
import numpy as np

__all__ = ["limb_profiles", "cloud_top", "summarise", "LIMBS"]

LIMBS = ("eve", "morn", "limb")


def limb_profiles(limb: Dict) -> Dict[str, jnp.ndarray]:
    """Evening / morning / limb-mean profiles (nlay,) from one ``limb`` block."""
    w = limb["weights"]                                   # (ncol, 2)

    def avg(q):                                           # q (ncol, nlay)
        e, m = w[:, 0] @ q, w[:, 1] @ q
        return {"eve": e, "morn": m, "limb": 0.5 * (e + m)}

    out = {"p_lay": limb["p_lay"]}
    for key, q in (("T", limb["T_lay"]), ("f_cld", limb["cloud_cover"])):
        out.update({f"{key}_{k}": v for k, v in avg(q).items()})
    for sp, x in limb["vmr"].items():
        lx = jnp.log10(jnp.maximum(x, 1e-300))
        out.update({f"log10_X_{sp}_{k}": v for k, v in avg(lx).items()})
    return out


def cloud_top(p_lay: np.ndarray, f_cld: np.ndarray, level: float = 0.5) -> np.ndarray:
    """Lowest pressure where f_cld >= level (nan if never), per row of f_cld (..., nlay)."""
    p = np.broadcast_to(p_lay, f_cld.shape)
    m = np.where(f_cld >= level, p, np.inf).min(axis=-1)
    return np.where(np.isfinite(m), m, np.nan)


def _posterior_draws(exp_dir: Path, cfg, n: int, seed: int):
    """n equally weighted posterior draws of the free parameters (marginalised ones at init)."""
    import arviz as az
    post = az.from_netcdf(exp_dir / "posterior.nc").posterior
    total = int(post.sizes["chain"]) * int(post.sizes["draw"])
    idx = np.random.default_rng(seed).choice(total, size=min(n, total), replace=False)
    draws = {}
    for p in cfg.params:
        if str(getattr(p, "dist", "")).lower() == "delta":
            continue
        if p.name in post.data_vars:
            draws[p.name] = np.asarray(post[p.name].values, dtype=float).reshape(-1)[idx]
        else:                                             # marginalised (offsets): no column effect
            draws[p.name] = np.full(idx.size, float(p.init))
    return draws, idx.size


def summarise(exp_dir, n: int = 500, seed: int = 0, out: str = "limb_summary.nc", level: float = 0.5):
    """Limb profiles for ``n`` posterior draws of a finished retrieval, saved as netCDF."""
    import xarray as xr
    from .build_model import build_forward_model
    from .read_yaml import read_yaml
    from .run_retrieval import build_retrieval_inputs

    from .help_io import run_output_dir
    run = Path(exp_dir)
    config_path = run if run.suffix in (".yaml", ".yml") else run / "retrieval_config.yaml"
    in_dir, exp_dir = config_path.resolve().parent, run_output_dir(config_path)
    cfg = read_yaml(config_path)
    obs, _ = build_retrieval_inputs(cfg, in_dir)
    fm = build_forward_model(cfg, obs, return_highres=True, exp_dir=in_dir)
    draws, m = _posterior_draws(exp_dir, cfg, n, seed)
    one = jax.jit(lambda q: limb_profiles(fm(q)["limb"]))
    rows = [one({k: jnp.asarray(v[i]) for k, v in draws.items()}) for i in range(m)]
    prof = {k: np.stack([np.asarray(r[k]) for r in rows]) for k in rows[0]}
    p_lay = prof.pop("p_lay")[0] / 1e6                     # dyne cm^-2 -> bar
    data = {k: (("sample", "layer"), v) for k, v in prof.items()}
    for L in LIMBS:
        data[f"p_cld_top_{L}"] = (("sample",), cloud_top(p_lay, prof[f"f_cld_{L}"], level))
    ds = xr.Dataset(data, coords={"p_bar": ("layer", p_lay)},
                    attrs={"rt_scheme": str(cfg.physics.rt_scheme), "n_samples": m, "seed": seed,
                           "cloud_top_level": level, "exp_dir": str(exp_dir.resolve())})
    ds.to_netcdf(exp_dir / out)
    return ds


def _report(ds, p_ref=(1e-3, 1e-2, 1e-1)):
    p = ds["p_bar"].values
    print(f"  {ds.attrs['rt_scheme']}, {ds.attrs['n_samples']} draws")
    for pr in p_ref:
        i = int(np.argmin(np.abs(np.log10(p) - np.log10(pr))))
        q = {L: np.percentile(ds[f"T_{L}"].values[:, i], [16, 50, 84]) for L in LIMBS}
        print(f"  T at {p[i]:.1e} bar: " + "  ".join(f"{L} {q[L][1]:.0f} (+{q[L][2]-q[L][1]:.0f}/-{q[L][1]-q[L][0]:.0f})"
                                                    for L in LIMBS))
    for L in LIMBS:
        v = ds[f"p_cld_top_{L}"].values
        ok = np.isfinite(v)
        txt = f"median {np.median(np.log10(v[ok])):.2f}" if ok.any() else "no cloud"
        print(f"  log10 cloud top [bar] {L}: {txt} (cloudy in {100 * ok.mean():.0f}% of draws)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("exp_dirs", nargs="+", help="retrieval_<name>.yaml or a folder with retrieval_config.yaml")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--level", type=float, default=0.5)
    a = ap.parse_args()
    jax.config.update("jax_enable_x64", True)
    for d in a.exp_dirs:
        print(d)
        _report(summarise(d, a.n, a.seed, level=a.level))


if __name__ == "__main__":
    main()

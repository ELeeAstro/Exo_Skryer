#!/usr/bin/env python3
"""
gen_lxmie_optics_grid.py
========================

Size-distribution-averaged Mie optics grid for ``physics.opac_cloud: optics_grid``
(``registry_cloud.read_cloud_optics_grid``), from LX-MIE (Kitzmann & Heng 2018) single-particle
efficiencies. Log-normal size distributions, n(r) ~ 1/r exp(-ln^2(r/r_g) / (2 ln^2 sigma_g)).

Run with Python bindings of LX-MIE (see README.md in this directory; ``make_grids.sh`` makes every grid):

    python gen_lxmie_optics_grid.py --nk Fe                 # nk_data/Fe.txt -> opac_data/cld/fe_optics_grid.zarr.zip
    python gen_lxmie_optics_grid.py --nk <name> --check     # convergence test on a few cells

Output: ``opac_data/cld/<name>_optics_grid.zarr.zip`` with the datasets of the existing Mg2SiO4 grid
(r_g_micron, sigma_g, wavelength_micron, c_ext_cm2, c_sca_cm2, c_abs_cm2, asymmetry_parameter,
single_scattering_albedo, mean_particle_volume_cm3, mean_geometric_cross_section_cm2, r_eff_micron,
n_real, n_imag) plus ``computed`` (nr, ns): False where a cell was extrapolated (see below).

Integration (the gCMCRT / LX-MIE rule). With u = ln(r / r_g) / ln(sigma_g) the distribution is the unit
Gaussian in u, and <C> = int C(r) n(r) dr / int n(r) dr is the trapezium rule on a uniform ln r grid with the
Gaussian weight exp(-u^2/2) / sqrt(2 pi) (gCMCRT's z = u / sqrt 2: the same quadrature). The limits differ
from both codes:

- lower u = -n_w (default 5): every cross section weights the distribution by r^k with k >= 2, so the
  integrand peaks at u = k s (s = ln sigma_g) and its lower tail is shorter than the number distribution's.
- upper u = min(6 s + n_w, max(2 s + n_w, u(x = x_cut))): in the geometric regime C ~ r^2 (peak at 2 s);
  Rayleigh scattering C_sca ~ r^6 (peak at 6 s) only while the particles are small, so the r^6 tail is
  followed only up to size parameter x_cut (default 100) at each wavelength. gCMCRT's fixed |z| <= 5
  (|u| <= 7.1) misses the r^6 tail for broad distributions (half of it at sigma_g = 3); LX-MIE's default
  upper limit 6 s + 6 always covers it, reaching ~1e6 r_g at sigma_g = 3 (metre-sized particles, x ~ 1e9).

Two evaluation paths, both the same rule:

- broad distributions (s (6 s + 2 n_w) / n_direct > h): efficiencies Q(r, lambda) computed once on one shared
  ln r grid (spacing h, default 0.005), each (r_g, sigma_g) a weighted sum over it;
- narrow ones (sigma_g <= ~1.2): their own radii, uniform in u, with spacing min(du_max, h_direct / s)
  (h_direct = 0.001 in ln r: narrow distributions do not average the Mie resonances out).
- sigma_g = 1: a single particle of radius r_g.

Refractive indices are interpolated and extrapolated to the grid wavelengths as in gCMCRT (``nk_on_grid``);
the conducting flag comes from the first line of the gCMCRT-format tables (the repository's ``nk_data/``)
or ``--conducting``.

Every cell is computed by default. ``--reachable-only`` computes only the cells reachable with
r_eff = r_g exp(2.5 s^2) <= ``--r-eff-max`` (default the largest r_g) and fills the rest by scaling the last
computed r_g with <r^2> (geometric limit, 15-25% off at long wavelengths), flagged computed = False: cheaper,
but wrong for retrievals of the median radius log_10_cld_r with broad sigma_g.
"""

from __future__ import annotations

import argparse
import datetime
import math
import time
from pathlib import Path

import numpy as np

UM2_TO_CM2 = 1.0e-8
UM3_TO_CM3 = 1.0e-12
HERE = Path(__file__).resolve().parent
NK_DIR = HERE.parent.parent / "nk_data"          # the repository's n,k tables


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def read_nk(path: Path):
    """(wl [um], n, k, conducting, header) from a gCMCRT-format nk table (nk_data/; first line: number of points
    and the conducting flag, e.g. ``300 .True.``) or an LX-MIE compilation file (no flag: None). Data rows are
    the lines whose first three tokens are numbers; n and k are floored at 1e-12 as in gCMCRT."""
    lines = Path(path).read_text(errors="replace").splitlines()
    conducting = None
    first = lines[0].split() if lines else []
    if len(first) >= 2 and first[1].strip(".").lower() in ("true", "false", "t", "f"):
        conducting = first[1].strip(".").lower() in ("true", "t")
    rows, header = [], []
    for line in lines:
        tok = line.split()
        try:
            if len(tok) < 3:
                raise ValueError
            rows.append([float(t) for t in tok[:3]])
        except ValueError:
            header.append(line.strip().lstrip("#").strip())
    a = np.array(rows)
    if np.any(np.diff(a[:, 0]) < 0):
        raise ValueError(f"{path}: wavelengths must be increasing")
    dup = np.diff(a[:, 0]) == 0
    if dup.any():
        # Repeated wavelengths (overlapping data sources, e.g. KCl at 0.108-0.116 um): gCMCRT stops on these;
        # here n and k at a repeated wavelength are averaged in log space.
        wl_u, inv = np.unique(a[:, 0], return_inverse=True)
        cnt = np.bincount(inv)
        mean = lambda c: np.exp(np.bincount(inv, np.log(np.maximum(np.abs(a[:, c]), 1e-12))) / cnt)
        print(f"  WARNING: {Path(path).name}: {int(dup.sum())} repeated wavelengths ({a[1:, 0][dup].min():.4g}-"
              f"{a[1:, 0][dup].max():.4g} um), n and k averaged there")
        a = np.column_stack([wl_u, mean(1), mean(2)])
    return a[:, 0], np.maximum(a[:, 1], 1e-12), np.maximum(np.abs(a[:, 2]), 1e-12), conducting, \
        [h for h in header if h and not h.split()[0].isdigit()][:3]


def nk_on_grid(wl_nk, n, k, wl, conducting):
    """n, k on the grid wavelengths, as gCMCRT (cloud_tables_interp.f90):

    - inside the data: linear in log10 wavelength of log10 n and log10 k (linear_log_interp);
    - below the data: the first values;
    - above the data, non-conducting: n held at the last value, k * (wl_max / wl);
    - above the data, conducting: ln-ln extrapolation of n and k from the last point through the point at
      0.7 wl_max (at least 3 points back).
    Returns (n, k, extrapolated mask).
    """
    nwl = wl_nk.size
    lw = np.log(wl)
    n_g = np.exp(np.interp(lw, np.log(wl_nk), np.log(n)))
    k_g = np.exp(np.interp(lw, np.log(wl_nk), np.log(k)))
    lo, hi = wl < wl_nk[0], wl > wl_nk[-1]
    n_g[lo], k_g[lo] = n[0], k[0]
    if hi.any():
        if conducting:
            j = int(np.searchsorted(wl_nk, 0.7 * wl_nk[-1], side="right")) - 1   # locate(): wl[j] <= 0.7 wl_max
            if j > nwl - 4 or j < 0:
                j = nwl - 4
            fac = np.log(wl[hi] / wl_nk[-1]) / np.log(wl_nk[j] / wl_nk[-1])
            n_g[hi] = np.exp(np.log(n[-1]) + fac * np.log(n[j] / n[-1]))
            k_g[hi] = np.exp(np.log(k[-1]) + fac * np.log(k[j] / k[-1]))
        else:
            n_g[hi] = n[-1]
            k_g[hi] = k[-1] * (wl_nk[-1] / wl[hi])
    return np.maximum(n_g, 1e-99), np.maximum(k_g, 1e-99), lo | hi


def default_axes(r_min, r_max, per_decade, sigma_max, n_wl, wl_min, wl_max):
    n_r = int(round(math.log10(r_max / r_min) * per_decade)) + 1
    r_g = np.logspace(math.log10(r_min), math.log10(r_max), n_r)
    # The Mg2SiO4 grid's sigma_g nodes (fine near 1), then 0.1 steps above 2
    base = [1.0, 1.001, 1.003, 1.01, 1.02, 1.03, 1.05] + list(np.round(np.arange(1.1, 2.0001, 0.05), 3))
    extra = list(np.round(np.arange(2.1, sigma_max + 1e-9, 0.1), 3))
    sigma = np.array([s for s in base if s <= sigma_max] + extra)
    wl = np.logspace(math.log10(wl_min), math.log10(wl_max), n_wl)
    return r_g, sigma, wl


# ---------------------------------------------------------------------------
# Mie
# ---------------------------------------------------------------------------

def mie_batch(lxmie, n, k, x, chunk=400_000):
    """Q_ext, Q_sca, g for flat arrays (OpenMP-parallel, dynamic schedule, in chunks)."""
    qe, qs, g = (np.empty(x.size) for _ in range(3))
    for i in range(0, x.size, chunk):
        sl = slice(i, i + chunk)
        res = lxmie.mie(n[sl].tolist(), k[sl].tolist(), x[sl].tolist())
        qe[sl] = [r.q_ext for r in res]
        qs[sl] = [r.q_sca for r in res]
        g[sl] = [r.asymmetry_parameter for r in res]
    return qe, qs, g


def u_upper(s, r_g, wl, n_w, x_cut):
    """Upper integration limit in u per wavelength (see module docstring)."""
    u_x = np.log(x_cut * wl / (2.0 * np.pi * r_g)) / s
    return np.minimum(6.0 * s + n_w, np.maximum(2.0 * s + n_w, u_x))


def integrate(lnr, h, Qe, Qs, G, r_g, s, wl, n_w, x_cut):
    """<C_ext>, <C_sca> [um^2] and g on ln r nodes ``lnr`` with spacing h (per-node weights h):
    Qe/Qs/G (nwl, nr), NaN where not computed (only outside the limits)."""
    u_hi = u_upper(s, r_g, wl, n_w, x_cut)
    u_all = (lnr - math.log(r_g)) / s
    sl = slice(int(np.searchsorted(u_all, -n_w)), int(np.searchsorted(u_all, u_hi.max(), side="right")))
    lnr, u, Qe, Qs, G = lnr[sl], u_all[sl], Qe[:, sl], Qs[:, sl], G[:, sl]
    w = h * np.exp(-0.5 * u * u) / (s * math.sqrt(2.0 * math.pi))
    area = np.pi * np.exp(2.0 * lnr)
    mask = u[None, :] <= u_hi[:, None]
    wa = np.where(mask, (w * area)[None, :], 0.0)
    qe, qs, gg = (np.where(mask, a, 0.0) for a in (Qe, Qs, G))
    ce = np.sum(wa * qe, axis=1)
    cs = np.sum(wa * qs, axis=1)
    g = np.sum(wa * qs * gg, axis=1) / np.maximum(cs, 1e-300)
    return ce, cs, g


def direct_point(lxmie, n, k, wl, r_g, s, n_w, x_cut, h_direct, du_max):
    """A narrow distribution on its own radii, uniform in u."""
    lo = -n_w
    hi = float(np.max(u_upper(s, r_g, wl, n_w, x_cut)))
    du = min(du_max, h_direct / s)
    nu = int(math.ceil((hi - lo) / du)) + 1
    u = np.linspace(lo, hi, nu)
    lnr = math.log(r_g) + s * u
    x = 2.0 * np.pi * np.exp(lnr)[None, :] / wl[:, None]
    qe, qs, g = mie_batch(lxmie, np.repeat(n, nu), np.repeat(k, nu), x.ravel())
    shp = x.shape
    return integrate(lnr, s * (u[1] - u[0]), qe.reshape(shp), qs.reshape(shp), g.reshape(shp),
                     r_g, s, wl, n_w, x_cut)


def broad_table(lxmie, n, k, wl, points, n_w, x_cut, h, log=print):
    """Q on one shared ln r grid covering every broad point's limits at each wavelength."""
    lo = min(math.log(r) - n_w * s for r, s in points)
    hi_wl = np.max([math.log(r) + s * u_upper(s, r, wl, n_w, x_cut) for r, s in points], axis=0)  # (nwl,)
    nr = int(math.ceil((hi_wl.max() - lo) / h)) + 1
    lnr = lo + h * np.arange(nr)
    need = lnr[None, :] <= hi_wl[:, None] + h                                      # (nwl, nr)
    iw, ir = np.nonzero(need)
    x = 2.0 * np.pi * np.exp(lnr[ir]) / wl[iw]
    log(f"  shared ln r grid: {nr} radii, r = {math.exp(lo):.3g} .. {math.exp(hi_wl.max()):.3g} um, "
        f"{iw.size:,} Mie calls, x_max = {x.max():.3g}")
    t = time.perf_counter()
    qe, qs, g = mie_batch(lxmie, n[iw], k[iw], x)
    log(f"  Mie on the shared grid: {time.perf_counter() - t:.1f} s")
    Q = [np.full(need.shape, np.nan) for _ in range(3)]
    for A, v in zip(Q, (qe, qs, g)):
        A[iw, ir] = v
    return lnr, Q


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------

def build_grid(lxmie, wl, n, k, r_g, sigma, *, n_w, x_cut, h, n_direct, du_max, r_eff_max, full, h_direct=0.001,
               log=print):
    nr, ns, nwl = r_g.size, sigma.size, wl.size
    ce = np.full((nr, ns, nwl), np.nan)
    cs = np.full((nr, ns, nwl), np.nan)
    gg = np.full((nr, ns, nwl), np.nan)
    computed = np.zeros((nr, ns), bool)

    # Reachable r_g per sigma_g: up to the first node at or above r_eff_max exp(-2.5 s^2)
    jmax = np.full(ns, nr - 1)
    if not full:
        for j, sg in enumerate(sigma):
            bound = r_eff_max * math.exp(-2.5 * math.log(sg) ** 2)
            jmax[j] = min(nr - 1, int(np.searchsorted(r_g, bound * (1 - 1e-12))))

    broad, narrow = [], []
    for j, sg in enumerate(sigma):
        s = math.log(sg)
        for i in range(jmax[j] + 1):
            if s == 0.0:
                narrow.append((i, j))
            elif s * (6.0 * s + 2.0 * n_w) / n_direct > h:
                broad.append((i, j))
            else:
                narrow.append((i, j))
    log(f"  {len(broad) + len(narrow)} of {nr * ns} cells computed ({len(broad)} broad on the shared grid, "
        f"{len(narrow)} narrow/single)")

    t = time.perf_counter()
    for i, j in narrow:
        s = math.log(sigma[j])
        if s == 0.0:
            x = 2.0 * np.pi * r_g[i] / wl
            qe, qs, g = mie_batch(lxmie, n, k, x)
            a = np.pi * r_g[i] ** 2
            ce[i, j], cs[i, j], gg[i, j] = qe * a, qs * a, g
        else:
            ce[i, j], cs[i, j], gg[i, j] = direct_point(lxmie, n, k, wl, r_g[i], s, n_w, x_cut, h_direct, du_max)
        computed[i, j] = True
    log(f"  narrow / single cells: {time.perf_counter() - t:.1f} s")

    if broad:
        lnr, (Qe, Qs, G) = broad_table(lxmie, n, k, wl, [(r_g[i], math.log(sigma[j])) for i, j in broad],
                                       n_w, x_cut, h, log)
        t = time.perf_counter()
        for i, j in broad:
            ce[i, j], cs[i, j], gg[i, j] = integrate(lnr, h, Qe, Qs, G, r_g[i], math.log(sigma[j]), wl, n_w, x_cut)
            computed[i, j] = True
        log(f"  broad cells (weighted sums): {time.perf_counter() - t:.1f} s")

    # Unreachable cells: geometric-limit scaling of the last computed r_g (C ~ <r^2> ~ r_g^2)
    for j in range(ns):
        i0 = jmax[j]
        for i in range(i0 + 1, nr):
            f = (r_g[i] / r_g[i0]) ** 2
            ce[i, j], cs[i, j], gg[i, j] = ce[i0, j] * f, cs[i0, j] * f, gg[i0, j]
    if np.isnan(ce).any() or np.isnan(cs).any() or np.isnan(gg).any():
        raise RuntimeError("NaN in the grid")
    return ce * UM2_TO_CM2, cs * UM2_TO_CM2, gg, computed


def write_grid(path, species, nk_file, nk_header, wl, n, k, r_g, sigma, ce, cs, gg, computed, settings):
    import zarr
    s = np.log(sigma)
    vol = 4.0 / 3.0 * np.pi * r_g[:, None] ** 3 * np.exp(4.5 * s[None, :] ** 2) * UM3_TO_CM3
    geo = np.pi * r_g[:, None] ** 2 * np.exp(2.0 * s[None, :] ** 2) * UM2_TO_CM2
    reff = r_g[:, None] * np.exp(2.5 * s[None, :] ** 2)
    cs = np.minimum(cs, ce)
    data = {
        "r_g_micron": r_g, "sigma_g": sigma, "wavelength_micron": wl,
        "c_ext_cm2": ce, "c_sca_cm2": cs, "c_abs_cm2": ce - cs,
        "single_scattering_albedo": cs / np.maximum(ce, 1e-300), "asymmetry_parameter": gg,
        "mean_particle_volume_cm3": vol, "mean_geometric_cross_section_cm2": geo, "r_eff_micron": reff,
        "n_real": n, "n_imag": k, "computed": computed,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    store = zarr.storage.ZipStore(str(tmp), mode="w")
    # Attributes at creation: a later attrs update rewrites zarr.json, a duplicate entry in the zip.
    attrs = {
        "description": (f"Optical properties of {species} cloud particles for log-normal size distributions, "
                        "calculated with LX-MIE as a function of r_g, sigma_g, and wavelength"),
        "refractive_index": (f"{Path(nk_file).name}: {' | '.join(nk_header)}; interpolated / extrapolated to the "
                             "wavelength grid as gCMCRT (log-log; conducting flag in setting_conducting)")[:2000],
        "size_distribution": "n(r) ~ 1/r exp(-ln^2(r/r_g) / (2 ln^2(sigma_g)))",
        "integration": ("trapezium rule on uniform ln r with the log-normal Gaussian weight; u = ln(r/r_g)/ln(sigma_g) "
                        "in [-n_w, min(6 s + n_w, max(2 s + n_w, u(x = x_cut)))]"),
        "computed": "False: cell not computed (--reachable-only: unreachable with r_eff <= r_eff_max), filled by r_g^2 "
                    "scaling (geometric limit)",
        "generator": "opac_data/Mie_grid/gen_lxmie_optics_grid.py",
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        **{f"setting_{k}": v for k, v in settings.items()},
    }
    root = zarr.create_group(store=store, attributes=attrs)
    for name, arr in data.items():
        root.create_array(name, data=np.asarray(arr))
    store.close()
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Convergence check
# ---------------------------------------------------------------------------

def check(lxmie, wl, n, k, args, log=print):
    """Default settings vs tighter limits (n_w 7, x_cut 1000) and half the spacing, on a few cells."""
    cells = [(0.001, 3.0), (0.1, 3.0), (1.0, 3.0), (4.9, 3.0), (0.1, 2.0), (10.0, 2.0), (30.0, 2.0),
             (1.0, 1.5), (100.0, 1.25), (1.0, 1.1), (100.0, 1.05)]
    base = dict(n_w=args.n_w, x_cut=args.x_cut, h=args.h, n_direct=args.n_direct, du_max=args.du_max,
                h_direct=args.h_direct,
                r_eff_max=1e9, full=True, log=lambda *a: None)
    variants = {"default": base,
                "limits n_w 7, x_cut 1000": {**base, "n_w": 7.0, "x_cut": 1000.0},
                "spacing h/2": {**base, "h": args.h / 2, "du_max": args.du_max / 2, "h_direct": args.h_direct / 2}}
    log("  cell (r_g, sigma_g): time [s] (default); max relative change in C_ext, C_sca and max |dg| over wavelength")
    for r, sg in cells:
        out = {}
        for name, kw in variants.items():
            t = time.perf_counter()
            out[name] = build_grid(lxmie, wl, n, k, np.array([r]), np.array([sg]), **kw)
            if name == "default":
                dt = time.perf_counter() - t
        ref = out["default"]
        parts = [f"{name}: {np.max(abs(o[0] / ref[0] - 1)):.1e} {np.max(abs(o[1] / ref[1] - 1)):.1e} "
                 f"{np.max(abs(o[2] - ref[2])):.1e}" for name, o in list(out.items())[1:]]
        log(f"    ({r:g}, {sg:g})  {dt:6.1f}  " + "  |  ".join(parts))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nk", required=True,
                    help="n,k table: a name in the repository's nk_data/ (e.g. Mg2SiO4_amorph) or a file path "
                         "(gCMCRT / mini_cloud format with the conducting flag, or an LX-MIE compilation file)")
    ap.add_argument("--species", default=None, help="name for the attributes (default: the n,k name)")
    ap.add_argument("--out", default=None,
                    help="output .zarr.zip (default opac_data/cld/<n,k name, lower case>_optics_grid.zarr.zip)")
    ap.add_argument("--r-min", type=float, default=1e-3, help="smallest r_g [um] (default 0.001)")
    ap.add_argument("--r-max", type=float, default=100.0, help="largest r_g [um] (default 100)")
    ap.add_argument("--r-per-decade", type=int, default=15)
    ap.add_argument("--sigma-max", type=float, default=2.5)
    ap.add_argument("--n-wl", type=int, default=500)
    ap.add_argument("--wl-min", type=float, default=0.2)
    ap.add_argument("--wl-max", type=float, default=100.0)
    ap.add_argument("--n-w", type=float, default=5.0, help="Gaussian widths covered beyond each weighting peak")
    ap.add_argument("--x-cut", type=float, default=100.0, help="size parameter up to which the r^6 tail is followed")
    ap.add_argument("--h", type=float, default=0.005, help="ln r spacing of the shared grid")
    ap.add_argument("--n-direct", type=float, default=400.0, help="narrow if s (6 s + 2 n_w) / n_direct <= h")
    ap.add_argument("--du-max", type=float, default=0.1, help="largest u spacing for narrow distributions")
    ap.add_argument("--h-direct", type=float, default=0.001, help="ln r spacing for narrow distributions")
    ap.add_argument("--r-eff-max", type=float, default=None, help="largest r_eff the retrievals use (default r-max)")
    ap.add_argument("--reachable-only", action="store_true",
                    help="compute only the cells reachable with r_eff <= r_eff_max; fill the rest (r_g^2 scaling)")
    ap.add_argument("--conducting", choices=("true", "false"), default=None,
                    help="override / supply the conducting flag (gCMCRT long-wavelength extrapolation)")
    ap.add_argument("--check", action="store_true", help="convergence test on a few cells instead of a grid")
    args = ap.parse_args()

    import lxmie
    r_g, sigma, wl = default_axes(args.r_min, args.r_max, args.r_per_decade, args.sigma_max,
                                  args.n_wl, args.wl_min, args.wl_max)
    nk_path = Path(args.nk).expanduser()
    if not nk_path.is_file():
        nk_path = NK_DIR / f"{args.nk}.txt"
    if not nk_path.is_file():
        raise SystemExit(f"No n,k table {args.nk!r} (looked for a file and for {nk_path})")
    args.nk = str(nk_path)
    stem = nk_path.stem.replace("[s]", "")
    if args.species is None:
        args.species = stem
    wl_nk, n_nk, k_nk, conducting, header = read_nk(nk_path)
    if args.conducting is not None:
        conducting = args.conducting == "true"
    if conducting is None:
        raise SystemExit("The n,k file has no conducting flag (LX-MIE compilation format): give --conducting true|false, "
                         "or use a gCMCRT-format table (nk_data/).")
    n, k, outside = nk_on_grid(wl_nk, n_nk, k_nk, wl, conducting)
    print(f"[{args.species}] n,k from {args.nk}: {wl_nk.size} points, {wl_nk[0]:.3g}-{wl_nk[-1]:.3g} um, "
          f"conducting {conducting}")
    if outside.any():
        print(f"  {outside.sum()} grid wavelengths outside the n,k data ({wl[outside].min():.3g}-"
              f"{wl[outside].max():.3g} um): gCMCRT extrapolation")
    if args.check:
        check(lxmie, wl, n, k, args)
        return

    print(f"  grid: {r_g.size} r_g ({r_g[0]:g}-{r_g[-1]:g} um) x {sigma.size} sigma_g ({sigma[0]:g}-{sigma[-1]:g}) "
          f"x {wl.size} wl ({wl[0]:g}-{wl[-1]:g} um)")
    t0 = time.perf_counter()
    r_eff_max = args.r_eff_max if args.r_eff_max is not None else args.r_max
    ce, cs, gg, computed = build_grid(lxmie, wl, n, k, r_g, sigma, n_w=args.n_w, x_cut=args.x_cut, h=args.h,
                                      n_direct=args.n_direct, du_max=args.du_max, h_direct=args.h_direct,
                                      r_eff_max=r_eff_max,
                                      full=not args.reachable_only)
    out = Path(args.out) if args.out else HERE.parent / "cld" / f"{stem.lower()}_optics_grid.zarr.zip"
    settings = {k: v for k, v in vars(args).items() if k not in ("check", "out")}
    settings["nk"] = str(nk_path.relative_to(NK_DIR.parent)) if nk_path.is_relative_to(NK_DIR.parent) else str(nk_path)
    settings["conducting"] = bool(conducting)
    settings["r_eff_max"] = r_eff_max
    write_grid(out, args.species, args.nk, header, wl, n, k, r_g, sigma, ce, cs, gg, computed, settings)
    print(f"  wrote {out} ({out.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()

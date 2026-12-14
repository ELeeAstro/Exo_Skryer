#!/usr/bin/env python3
"""Sanity check of the optics grids in grids.txt: shapes, finiteness, physical ranges, n,k source.

    python check_grids.py [names ...]
"""
import sys
from pathlib import Path
import numpy as np
import zarr

HERE = Path(__file__).resolve().parent
CLD = HERE.parent / "cld"
names = sys.argv[1:] or [l.split("#")[0].strip() for l in open(HERE / "grids.txt") if l.split("#")[0].strip()]
bad = 0
print(f"{'grid':16s} {'shape':>14s} {'finite':>6s} {'ssa':>13s} {'g':>13s} {'Qext@max r':>10s} {'MB':>5s}  nk")
for n in names:
    f = CLD / f"{n.lower()}_optics_grid.zarr.zip"
    if not f.exists():
        print(f"{n:16s} MISSING"); bad += 1; continue
    z = zarr.open_group(zarr.storage.ZipStore(f, mode="r"), mode="r")
    ce, cs, ca = (np.asarray(z[k][:]) for k in ("c_ext_cm2", "c_sca_cm2", "c_abs_cm2"))
    w, g = np.asarray(z["single_scattering_albedo"][:]), np.asarray(z["asymmetry_parameter"][:])
    geo = np.asarray(z["mean_geometric_cross_section_cm2"][:])
    fin = all(np.all(np.isfinite(a)) for a in (ce, cs, ca, w, g))
    ok = fin and ce.min() > 0 and np.allclose(ce, cs + ca, rtol=1e-6) and w.min() >= 0 and w.max() <= 1 + 1e-9 \
        and g.min() >= -1 and g.max() <= 1 and bool(np.all(np.asarray(z["computed"][:])))
    qmax = float(np.median(ce[-1, 0, :20] / geo[-1, 0]))  # largest single size, shortest wavelengths: -> ~2
    bad += not ok
    print(f"{n:16s} {str(ce.shape):>14s} {str(fin):>6s} [{w.min():.3f},{w.max():.3f}] [{g.min():+.2f},{g.max():+.2f}] "
          f"{qmax:10.2f} {f.stat().st_size / 1e6:5.1f}  {Path(z.attrs.get('setting_nk', z.attrs.get('nk_file', '?'))).name}"
          + ("" if ok else "   <-- CHECK"))
print("all ok" if bad == 0 else f"{bad} grid(s) need a look")
sys.exit(bad > 0)

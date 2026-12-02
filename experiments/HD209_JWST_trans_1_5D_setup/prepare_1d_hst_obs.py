"""Write the HD 209458b full-terminator (1D) spectrum: Sing et al. (2016) HST STIS/WFC3 + JWST NIRCam.

Inputs:
    ../../obs_data/HD209458b_transmission_Sing2016.txt   (Sing et al. 2016, Nature; STIS G430L, STIS G750L,
        WFC3 G141, Spitzer IRAC 3.6 / 4.5 um; columns wl, half-width, (Rp/Rs)^2, error, response mode)
    HD209b_NIRCam_1D.txt                                 (from prepare_1d_obs.py; F322W2 + F444W)
Output:
    HD209b_HST_NIRCam_1D.txt  (wl, half-width, depth, error, response mode, offset group; sorted by wl)

As the 1D petitRADTRANS JWST + HST retrieval of Maguire et al. (2026; Sec. IV.2.2, Table A5): STIS G430L, STIS
G750L and WFC3 G141 only. The two Spitzer IRAC points in the Sing file are dropped (not used in that fit).

The Sing file has no instrument column. Its rows are assigned from the bin layout:
    wl > 3 um                              -> Spitzer (dropped)
    1.0 < wl < 2.0 um                      -> WFC3_G141
    wl < 1.0 um, half-width 0.0039/0.0156  -> STIS_G750L
    wl < 1.0 um, other half-widths         -> STIS_G430L (0.0022, and 0.0044 / 0.0088 at the blue end)
G430L and G750L overlap at 0.54-0.57 um; the half-widths separate them. Each group gets an offset_<group>
parameter in the retrieval config (paper: F322W2 reference; F444W, STIS G430L/G750L and WFC3 free).

    python prepare_1d_hst_obs.py
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SING = HERE / "../../obs_data/HD209458b_transmission_Sing2016.txt"
NIRCAM = HERE / "HD209b_NIRCam_1D.txt"
OUT = HERE / "HD209b_HST_NIRCam_1D.txt"

rows = []
for line in SING.read_text().splitlines():
    if not line.strip() or line.lstrip().startswith("#"):
        continue
    w, hw, d, e, mode = line.split()[:5]
    w, hw = float(w), float(hw)
    if w > 3.0:
        continue  # Spitzer IRAC: not used in the paper's 1D fit
    elif w > 1.0:
        group = "WFC3_G141"
    elif round(hw, 4) in (0.0039, 0.0156):
        group = "STIS_G750L"
    else:
        group = "STIS_G430L"
    rows.append((w, hw, float(d), float(e), mode, group))

for line in NIRCAM.read_text().splitlines():
    if not line.strip() or line.startswith("#"):
        continue
    w, hw, d, e, mode, group = line.split()
    rows.append((float(w), float(hw), float(d), float(e), mode, group))

rows.sort(key=lambda r: r[0])  # one wavelength-sorted list across all instruments
groups = list(dict.fromkeys(r[5] for r in sorted(rows, key=lambda r: r[0])))

lines = [
    "# HD 209458b full-terminator (1D) transit spectrum: Sing et al. (2016) HST STIS G430L/G750L + WFC3 G141,",
    "#   and JWST NIRCam F322W2 + F444W (Maguire et al., arXiv:2609.16834; HD209b_NIRCam_1D.txt).",
    "# Depth = (Rp/Rs)^2 (full depth, transit_1d convention). Written by prepare_1d_sing_obs.py.",
    "# Offset groups: " + ", ".join(f"{g} ({sum(r[5] == g for r in rows)})" for g in groups),
    "# wavelength_um half_width_um transit_depth uncertainty response_mode offset_group",
]
lines += [f"{w:.7f} {hw:.7f} {d:.10e} {e:.6e} {m} {g}" for w, hw, d, e, m, g in rows]
OUT.write_text("\n".join(lines) + "\n")
print(f"wrote {OUT.name}: {len(rows)} points, {rows[0][0]:.3f}-{rows[-1][0]:.3f} um")
for g in groups:
    w = np.array([r[0] for r in rows if r[5] == g])
    print(f"  {g:11s} {w.size:3d} points  {w.min():.4f}-{w.max():.4f} um")

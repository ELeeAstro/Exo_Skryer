"""Write the HD 209458b full-terminator (1D) NIRCam spectrum for 1D/retrieval_config.yaml.

Input (Maguire et al., arXiv:2609.16834, data release; Eureka! + harmonica, circular orbit):
    HD209_JWST_NRC_EurHarm_MornEveSpec.txt
Columns: wl(um) wl_err(um) spec(%) spec_err(%) morn(%) morn_err(%) eve(%) eve_err(%).
`spec` is the uniform-limb transit depth (R_p/R_s)^2 in per cent; it is converted to a fraction
(full depth: transit_1d convention). The offset group of each bin (F322W2 / F444W) is copied row by
row from the limb file HD209b_NIRCam_evening_east_half.txt (same 45 bins, checked here). Rows are
sorted by wavelength.

    python prepare_1d_obs.py
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SRC = HERE / "HD209_JWST_NRC_EurHarm_MornEveSpec.txt"
LIMB = HERE / "HD209b_NIRCam_evening_east_half.txt"
OUT = HERE / "HD209b_NIRCam_1D.txt"

src = np.loadtxt(SRC)
# Sort by wavelength across both filters (F322W2 and F444W overlap at 3.86-4.05 um). The likelihood
# does not depend on the order; plots draw the model in file order.
src = src[np.argsort(src[:, 0], kind="stable")]
wl, hw, spec, spec_err, morn, morn_err, eve, eve_err = src.T

limb = [line.split() for line in LIMB.read_text().splitlines() if line.strip() and not line.startswith("#")]
limb.sort(key=lambda r: float(r[0]))  # same order as the sorted source
limb_wl = np.array([float(r[0]) for r in limb])
groups = [r[5] for r in limb]
if len(limb) != len(wl) or not np.allclose(limb_wl, wl, atol=1e-6):
    raise SystemExit(f"{LIMB.name} bins do not match {SRC.name}")
if not np.allclose(0.5 * eve / 100.0, [float(r[2]) for r in limb], rtol=1e-6):
    raise SystemExit(f"{SRC.name} evening column does not reproduce {LIMB.name}: different reduction?")

lines = [
    "# HD 209458b full-terminator (1D) transit spectrum, JWST NIRCam F322W2 + F444W",
    f"# Source: {SRC.name} (Maguire et al., arXiv:2609.16834 data release; Eureka!, harmonica, circular orbit),",
    "#         column spec(%) = uniform-limb depth (R_p/R_s)^2, converted to a fraction. Written by prepare_1d_obs.py.",
    "# wavelength_um half_width_um transit_depth uncertainty response_mode offset_group",
]
lines += [f"{w:.6f} {h:.6f} {d / 100.0:.10e} {e / 100.0:.6e} boxcar {g}"
          for w, h, d, e, g in zip(wl, hw, spec, spec_err, groups)]
OUT.write_text("\n".join(lines) + "\n")
print(f"wrote {OUT.name}: {len(wl)} points, groups {', '.join(f'{g} {groups.count(g)}' for g in dict.fromkeys(groups))}, "
      f"depth {spec.min() / 100:.5f}-{spec.max() / 100:.5f}")

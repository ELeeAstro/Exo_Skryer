#!/usr/bin/env python3
"""Plot the retrieved cloud profile q_c for the slab, f_sed or constant cloud scheme.

    python plot_cloud_profile.py --config retrieval_config.yaml --posterior posterior.nc --output cloud_profile.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import yaml

import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exo_skryer.data_constants import bar  # noqa: E402


def _parse_args() -> argparse.Namespace:
    """Command line options."""
    parser = argparse.ArgumentParser(description="Plot vertical cloud profile quantiles.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("retrieval_config.yaml"),
        help="Path to retrieval_config.yaml (default: experiment folder).",
    )
    parser.add_argument(
        "--posterior",
        type=Path,
        default=Path("posterior.nc"),
        help="Path to posterior NetCDF (default: posterior.nc next to config).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("cloud_profile.png"),
        help="Output PNG path for the plot.",
    )
    return parser.parse_args()


def _load_yaml(path: Path) -> Dict:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _collect_param_defaults(cfg: Dict) -> Dict[str, float]:
    lookup: Dict[str, float] = {}
    for entry in cfg.get("params", []):
        name = entry.get("name")
        if not name:
            continue
        if "value" in entry:
            lookup[name] = float(entry["value"])
        elif entry.get("dist") == "delta" and "init" in entry:
            lookup[name] = float(entry["init"])
    return lookup


def _build_layer_pressures(p_bot_bar: float, p_top_bar: float, nlay: int) -> np.ndarray:
    p_bot = p_bot_bar * bar
    p_top = p_top_bar * bar
    nlev = nlay + 1
    p_lev = np.logspace(np.log10(p_bot), np.log10(p_top), nlev)
    p_lay = (p_lev[1:] - p_lev[:-1]) / np.log(p_lev[1:] / p_lev[:-1])
    return p_lay


def _flatten_samples(data_array) -> np.ndarray:
    arr = np.asarray(data_array, dtype=np.float64)
    return arr.reshape(-1)


def _compute_slab_profiles(
    log10_q_c: np.ndarray,
    log10_p_top_slab: np.ndarray,
    log10_dp_slab: np.ndarray,
    p_lay: np.ndarray,
) -> np.ndarray:
    """q_c (n_draw, nlay) of the slab scheme.

    Parameters
    ----------
    log10_q_c : array, shape (n_draw,)
        log10 mass mixing ratio in the slab.
    log10_p_top_slab : array, shape (n_draw,)
        log10 pressure at the top of the slab [bar].
    log10_dp_slab : array, shape (n_draw,)
        log10 pressure range of the slab, P_bot = P_top * 10^dp.
    p_lay : array, shape (nlay,)
        Layer pressure [dyne cm-2].
    """
    q_c_slab = np.power(10.0, log10_q_c)  # (n_draw,)

    # Slab limits [dyne cm-2]
    P_top = np.power(10.0, log10_p_top_slab) * bar  # (n_draw,)
    P_bot = np.power(10.0, log10_p_top_slab + log10_dp_slab) * bar  # (n_draw,)

    # (n_draw, nlay)
    p_lay_2d = p_lay[None, :]  # (1, nlay)
    P_top_2d = P_top[:, None]  # (n_draw, 1)
    P_bot_2d = P_bot[:, None]  # (n_draw, 1)

    slab_mask = (p_lay_2d >= P_top_2d) & (p_lay_2d <= P_bot_2d)

    q_profiles = q_c_slab[:, None] * slab_mask
    return q_profiles


def _compute_exponential_profiles(
    log10_q_c: np.ndarray,
    log10_f_sed: np.ndarray,
    log10_p_base: np.ndarray,
    p_lay: np.ndarray,
) -> np.ndarray:
    """q_c (n_draw, nlay) of the f_sed scheme.

    Parameters
    ----------
    log10_q_c : array, shape (n_draw,)
        log10 mass mixing ratio at the cloud base.
    log10_f_sed : array, shape (n_draw,)
        log10 power law exponent.
    log10_p_base : array, shape (n_draw,)
        log10 cloud base pressure [bar].
    p_lay : array, shape (nlay,)
        Layer pressure [dyne cm-2].
    """
    # Cloud parameters
    q_c_0 = np.power(10.0, log10_q_c)  # (n_draw,)
    alpha = np.power(10.0, log10_f_sed)  # (n_draw,)
    p_base = np.power(10.0, log10_p_base) * bar  # (n_draw,)

    # (n_draw, nlay)
    p_lay_2d = p_lay[None, :]  # (1, nlay)
    p_base_2d = np.maximum(p_base[:, None], 1e-30)  # (n_draw, 1)
    alpha_2d = alpha[:, None]  # (n_draw, 1)
    q_c_0_2d = q_c_0[:, None]  # (n_draw, 1)

    # Cloud above the base only
    cloud_mask = p_lay_2d < p_base_2d

    q_c_profile = q_c_0_2d * (p_lay_2d / p_base_2d) ** alpha_2d

    q_profiles = np.where(cloud_mask, q_c_profile, 0.0)
    return q_profiles


def _compute_const_profiles(
    log10_q_c: np.ndarray,
    p_lay: np.ndarray,
) -> np.ndarray:
    """q_c (n_draw, nlay) of the constant scheme.

    Parameters
    ----------
    log10_q_c : array, shape (n_draw,)
        log10 mass mixing ratio.
    p_lay : array, shape (nlay,)
        Layer pressure [dyne cm-2].
    """
    q_c = np.power(10.0, log10_q_c)  # (n_draw,)
    nlay = len(p_lay)
    q_profiles = np.broadcast_to(q_c[:, None], (len(q_c), nlay)).copy()
    return q_profiles


def main() -> None:
    args = _parse_args()
    config_path = args.config.resolve()
    config_dir = config_path.parent
    # Posterior samples
    posterior_path = args.posterior
    if not posterior_path.is_absolute():
        posterior_path = config_dir / posterior_path
    posterior_path = posterior_path.resolve()
    if not posterior_path.exists():
        raise FileNotFoundError(f"Posterior NetCDF not found: {posterior_path}")

    cfg = _load_yaml(config_path)
    params_lookup = _collect_param_defaults(cfg)
    # Cloud scheme and pressure grid
    physics_cfg = cfg.get("physics", {})
    nlay = int(physics_cfg.get("nlay", 99))

    vert_cloud = physics_cfg.get("vert_cloud", "slab_profile")
    print(f"[plot_cloud_profile] Using vert_cloud model: {vert_cloud}")

    p_bot_bar = params_lookup.get("p_bot")
    p_top_bar = params_lookup.get("p_top")
    if p_bot_bar is None or p_top_bar is None:
        raise KeyError("Both p_bot and p_top delta parameters must be defined in the config.")
    p_lay = _build_layer_pressures(p_bot_bar, p_top_bar, nlay)

    posterior = az.from_netcdf(posterior_path).posterior

    # Condensate profile of each draw
    if vert_cloud == "slab_profile":
        required = ["log_10_q_c", "log_10_p_top_slab", "log_10_dp_slab"]
        missing = [name for name in required if name not in posterior]
        if missing:
            raise KeyError(f"Posterior variables missing for slab_profile: {', '.join(missing)}")

        log10_q_c = _flatten_samples(posterior["log_10_q_c"].values)
        log10_p_top_slab = _flatten_samples(posterior["log_10_p_top_slab"].values)
        log10_dp_slab = _flatten_samples(posterior["log_10_dp_slab"].values)

        q_profiles = _compute_slab_profiles(log10_q_c, log10_p_top_slab, log10_dp_slab, p_lay)

    elif vert_cloud in ("f_sed", "f_sed_profile", "exponential_decay_profile", "exponential", "exp_decay"):
        # q_c = q_c0 (P/P_base)^f_sed, log_10_alpha_cld is the old parameter name
        exp_name = "log_10_f_sed" if "log_10_f_sed" in posterior else "log_10_alpha_cld"
        required = ["log_10_q_c", exp_name, "log_10_p_base"]
        missing = [name for name in required if name not in posterior]
        if missing:
            raise KeyError(f"Posterior variables missing for f_sed: {', '.join(missing)}")

        log10_q_c = _flatten_samples(posterior["log_10_q_c"].values)
        log10_f_sed = _flatten_samples(posterior[exp_name].values)
        log10_p_base = _flatten_samples(posterior["log_10_p_base"].values)

        q_profiles = _compute_exponential_profiles(log10_q_c, log10_f_sed, log10_p_base, p_lay)

    elif vert_cloud == "const_profile":
        required = ["log_10_q_c"]
        missing = [name for name in required if name not in posterior]
        if missing:
            raise KeyError(f"Posterior variables missing for const_profile: {', '.join(missing)}")

        log10_q_c = _flatten_samples(posterior["log_10_q_c"].values)
        q_profiles = _compute_const_profiles(log10_q_c, p_lay)

    elif vert_cloud in ("no_cloud", "None", None):
        print("[plot_cloud_profile] No cloud model configured, nothing to plot.")
        return

    else:
        raise ValueError(f"Unknown vert_cloud model: {vert_cloud}")

    # Quantiles
    q16, q50, q84 = np.quantile(q_profiles, [0.16, 0.5, 0.84], axis=0)
    q025, q975 = np.quantile(q_profiles, [0.025, 0.975], axis=0)

    p_lay_bar = p_lay / bar

    # Plot
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_yaxis()

    # 1 and 2 sigma ranges
    ax.fill_betweenx(
        p_lay_bar,
        q025,
        q975,
        color="tab:blue",
        alpha=0.15,
        label=r"$q_c$ ±2σ",
    )
    ax.fill_betweenx(
        p_lay_bar,
        q16,
        q84,
        color="tab:blue",
        alpha=0.35,
        label=r"$q_c$ ±1σ",
    )
    # Median
    ax.plot(q50, p_lay_bar, color="tab:blue", linewidth=2.0, label=r"Median $q_c$")

    # Axes
    ax.set_xlabel(r"Cloud mass mixing ratio $q_c$")
    ax.set_ylabel("Pressure [bar]")
    ax.set_title(f"WASP-17b Cloud Vertical Profile ({vert_cloud})")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)

    # Save the figure
    output_path = args.output
    if not output_path.is_absolute():
        output_path = config_dir / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"[plot_cloud_profile] Saved plot to {output_path}")


if __name__ == "__main__":
    main()

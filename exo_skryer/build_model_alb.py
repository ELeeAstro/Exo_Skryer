"""Reflected light (albedo) forward model. Not implemented yet."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Optional, Union

import jax.numpy as jnp
import numpy as np

__all__ = ["build_forward_model_alb"]


def build_forward_model_alb(
    cfg,
    obs: Dict,
    stellar_flux: Optional[np.ndarray] = None,
    return_highres: bool = False,
    exp_dir: Optional[Path] = None,
) -> Callable[[Dict[str, jnp.ndarray]], Union[jnp.ndarray, Dict[str, jnp.ndarray]]]:
    """Not implemented yet."""
    raise NotImplementedError(
        "physics.rt_scheme: albedo_1d is planned but not implemented yet (build_model_alb is a stub; "
        "the solvers in RT_alb_solvers are stubs too)."
    )

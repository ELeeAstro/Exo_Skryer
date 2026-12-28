"""Reflected light (albedo) solvers, not implemented yet.

Planned: ``toon89`` (two-stream, Toon et al. 1989) and ``adding`` (multi-stream doubling-adding).
Inputs are layer properties (nlay, nwl), bottom first, output is the reflected flux relative to the incident flux.
"""

from __future__ import annotations

from typing import Tuple

import jax.numpy as jnp

__all__ = ["solve_toon89_sw", "solve_adding_sw", "get_albedo_solver"]


def solve_toon89_sw(
    dtau_layers: jnp.ndarray,
    ssa: jnp.ndarray,
    g_phase: jnp.ndarray,
    mu0: jnp.ndarray,
    surface_albedo: jnp.ndarray,
    return_layer_contrib: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Toon et al. (1989) two-stream shortwave solver (stub)."""
    raise NotImplementedError("solve_toon89_sw is a stub: the shortwave Toon89 solver is not implemented yet.")


def solve_adding_sw(
    dtau_layers: jnp.ndarray,
    ssa: jnp.ndarray,
    g_phase: jnp.ndarray,
    mu0: jnp.ndarray,
    surface_albedo: jnp.ndarray,
    return_layer_contrib: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Multi-stream doubling-adding shortwave solver (stub)."""
    raise NotImplementedError("solve_adding_sw is a stub: the shortwave adding solver is not implemented yet.")


def get_albedo_solver(name: str):
    """Albedo RT solver by name: ``toon89`` or ``adding`` (both stubs for now)."""
    name = str(name).lower().strip()
    if name in ("toon89", "toon89_sw"):
        return solve_toon89_sw
    if name in ("adding", "doubling_adding"):
        return solve_adding_sw
    raise NotImplementedError(f"Unknown albedo scheme '{name}'. Options: toon89 | adding (both planned)")

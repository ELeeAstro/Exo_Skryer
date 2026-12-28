"""The Chemulator neural network, from six inputs to equilibrium abundances.

Copied from Chemulator 1.0.1 (https://gitlab.com/enasedkin/chemulator, commit 153a4a0), MIT licence. Change: the first
and last layers are padded with zeros to a multiple of ``PAD_MULTIPLE``.

Inputs are log10 T [K], log10 p [bar], [M/H], log10 C/O, log10 S/O and log10 N/O. 1/T and the log10 C, N, O and S
abundances are added. Outputs are the log10 volume mixing ratios and the log10 mean molecular weight.
"""
import json
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

INPUT_NAMES = ("log10_T", "log10_P", "metallicity", "log10_C_O", "log10_S_O", "log10_N_O")

# The XLA compiler for AMD MI300A (ROCm) fails for some matrix sizes, so pad to a multiple of 16. 0 or 1 is no padding
PAD_MULTIPLE = 16


class Model(NamedTuple):
    weights: dict  # network layers and scaling
    info: dict  # species, cnos_budget, vmr_floor, bounds, width, depth


def input_features(temperature, pressure, metallicity, c_to_o, s_to_o, n_to_o):
    """The six inputs in log space (..., 6)."""
    values = jnp.broadcast_arrays(*(jnp.asarray(v, dtype=jnp.float32) for v in
                                    (temperature, pressure, metallicity, c_to_o, s_to_o, n_to_o)))
    t, p, mh, co, so, no = values
    return jnp.stack([jnp.log10(t), jnp.log10(p), mh, jnp.log10(co), jnp.log10(so), jnp.log10(no)], axis=-1)


def encode(features, cnos_budget):
    """Add 1/T and the log10 C, N, O and S abundances (..., 11)."""
    log_t, mh, log_co, log_so, log_no = (features[..., i] for i in (0, 2, 3, 4, 5))
    ratios = jnp.stack([jnp.zeros_like(log_co), log_co, log_so, log_no], axis=-1)
    log_oxygen = mh + jnp.log10(cnos_budget) - jax.scipy.special.logsumexp(ratios * math.log(10), axis=-1) / math.log(10)
    extra = jnp.stack([10.0 ** -log_t, log_oxygen + log_co, log_oxygen + log_no, log_oxygen, log_oxygen + log_so], -1)
    return jnp.concatenate([features, extra], axis=-1)


def network(layers, x):
    """Residual network: input layer, blocks of two layers, output layer."""
    # GPUs use a lower precision by default
    dense = lambda layer, h: jnp.matmul(h, layer[0].T, precision="highest") + layer[1]
    h = jax.nn.silu(dense(layers["input"], x))
    for first, second in zip(layers["hidden"][0::2], layers["hidden"][1::2]):
        h = jax.nn.silu((h + dense(second, jax.nn.silu(dense(first, h)))) / math.sqrt(2.0))
    return dense(layers["output"], h)


def _round_up(n, multiple):
    return n if multiple <= 1 else -(-n // multiple) * multiple


def pad_layers(layers, multiple=PAD_MULTIPLE):
    """Pad the inputs of the first layer and the outputs of the last layer with zeros."""
    w_in, b_in = layers["input"]
    w_out, b_out = layers["output"]
    n_in, n_out = w_in.shape[1], w_out.shape[0]
    pad_in, pad_out = _round_up(n_in, multiple) - n_in, _round_up(n_out, multiple) - n_out
    return {
        "input": (jnp.pad(w_in, ((0, 0), (0, pad_in))), b_in),
        "hidden": layers["hidden"],
        "output": (jnp.pad(w_out, ((0, pad_out), (0, 0))), jnp.pad(b_out, (0, pad_out))),
    }


@jax.jit
def _predict(weights, features, cnos_budget):
    z = (encode(features, cnos_budget) - weights["x_mean"]) / weights["x_scale"]
    layers = weights["layers"]
    n_in = layers["input"][0].shape[1]  # size with padding
    n_out = weights["y_mean"].shape[-1]  # number of outputs
    z = jnp.pad(z, [(0, 0)] * (z.ndim - 1) + [(0, n_in - z.shape[-1])])
    return network(layers, z)[..., :n_out] * weights["y_scale"] + weights["y_mean"]


def predict_log10(model, features):
    """log10 volume mixing ratios and log10 mean molecular weight (..., n_species + 1), without limits."""
    return _predict(model.weights, jnp.asarray(features, dtype=jnp.float32), model.info["cnos_budget"])


def load_model(path, pad_multiple=PAD_MULTIPLE):
    """Read a model (.npz) and pad it. Can be used inside jit."""
    # Without this the arrays would be tracers inside jit
    with np.load(path, allow_pickle=False) as f, jax.ensure_compile_time_eval():
        info = json.loads(str(f["info"]))
        n = info["depth"] + 1
        layers = [(jnp.asarray(f[f"layer{i}_weight"]), jnp.asarray(f[f"layer{i}_bias"])) for i in range(n)]
        weights = {k: jnp.asarray(f[k]) for k in ("x_mean", "x_scale", "y_mean", "y_scale")}
        weights["layers"] = pad_layers({"input": layers[0], "hidden": layers[1:-1], "output": layers[-1]},
                                       pad_multiple)
    info["pad_multiple"] = int(pad_multiple)
    return Model(weights, info)

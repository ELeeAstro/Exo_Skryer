"""The emulator: a neural network mapping six inputs to equilibrium abundances.

Vendored from Chemulator 1.0.1 (https://gitlab.com/enasedkin/chemulator, commit 153a4a0, MIT
licence, see LICENSE in this directory); inference only. Change from upstream: the first and
last network layers are zero-padded to a multiple of ``PAD_MULTIPLE`` when a model is loaded
(see :func:`pad_layers`). The padding does not change the results.

A model is a ``Model`` tuple of plain arrays (``weights``) and a description
(``info``): species names, the solar C+N+O+S budget, the abundance floor, the
training domain and the network size. Models are stored as ``.npz`` files.

Inputs are given to the network as
``[log10 T/K, log10 P/bar, [M/H], log10 C/O, log10 S/O, log10 N/O]``,
complemented by 1/T and the log10 C, N, O and S abundances implied by the
metallicity prescription. Outputs are log10 volume mixing ratios of each species,
followed by log10 of the mean molecular weight.
"""
import json
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

INPUT_NAMES = ("log10_T", "log10_P", "metallicity", "log10_C_O", "log10_S_O", "log10_N_O")

# XLA's GPU compiler on AMD MI300A (ROCm) hangs or segfaults on matrix products with awkward sizes,
# such as the network's 11 inputs and 41 outputs. Padding these to a multiple of 16 avoids it.
# 0 or 1 disables the padding.
PAD_MULTIPLE = 16


class Model(NamedTuple):
    weights: dict   # arrays: network layers and input/output scaling
    info: dict      # species, cnos_budget, vmr_floor, bounds, width, depth, training notes


def input_features(temperature, pressure, metallicity, c_to_o, s_to_o, n_to_o):
    """Stack physical inputs into the network's six log-space inputs, shape (..., 6)."""
    values = jnp.broadcast_arrays(*(jnp.asarray(v, dtype=jnp.float32) for v in
                                    (temperature, pressure, metallicity, c_to_o, s_to_o, n_to_o)))
    t, p, mh, co, so, no = values
    return jnp.stack([jnp.log10(t), jnp.log10(p), mh, jnp.log10(co), jnp.log10(so), jnp.log10(no)], axis=-1)


def encode(features, cnos_budget):
    """Add 1/T and the log10 C, N, O and S abundances to the six inputs, shape (..., 11)."""
    log_t, mh, log_co, log_so, log_no = (features[..., i] for i in (0, 2, 3, 4, 5))
    ratios = jnp.stack([jnp.zeros_like(log_co), log_co, log_so, log_no], axis=-1)
    log_oxygen = mh + jnp.log10(cnos_budget) - jax.scipy.special.logsumexp(ratios * math.log(10), axis=-1) / math.log(10)
    extra = jnp.stack([10.0 ** -log_t, log_oxygen + log_co, log_oxygen + log_no, log_oxygen, log_oxygen + log_so], -1)
    return jnp.concatenate([features, extra], axis=-1)


def network(layers, x):
    """Residual network: input layer, blocks of two layers with a skip connection, output layer."""
    # Full float32 matrix products: GPUs otherwise default to a lower-precision mode.
    dense = lambda layer, h: jnp.matmul(h, layer[0].T, precision="highest") + layer[1]
    h = jax.nn.silu(dense(layers["input"], x))
    for first, second in zip(layers["hidden"][0::2], layers["hidden"][1::2]):
        h = jax.nn.silu((h + dense(second, jax.nn.silu(dense(first, h)))) / math.sqrt(2.0))
    return dense(layers["output"], h)


def _round_up(n, multiple):
    return n if multiple <= 1 else -(-n // multiple) * multiple


def pad_layers(layers, multiple=PAD_MULTIPLE):
    """Zero-pad the input layer's inputs and the output layer's outputs to a multiple of ``multiple``.

    The extra input columns multiply inputs that are always zero, and the extra outputs are
    discarded by :func:`predict_log10`, so the network's results are unchanged. Hidden layers
    (512 wide) already have friendly sizes.
    """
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
    n_in = layers["input"][0].shape[1]           # padded input size (static under jit)
    n_out = weights["y_mean"].shape[-1]          # true number of outputs
    z = jnp.pad(z, [(0, 0)] * (z.ndim - 1) + [(0, n_in - z.shape[-1])])
    return network(layers, z)[..., :n_out] * weights["y_scale"] + weights["y_mean"]


def predict_log10(model, features):
    """log10 volume mixing ratios and log10 mean molecular weight, shape (..., n_species + 1).

    Values are the network's raw output: they are not limited to the abundance
    floor or to a mixing ratio of one.
    """
    return _predict(model.weights, jnp.asarray(features, dtype=jnp.float32), model.info["cnos_budget"])


def load_model(path, pad_multiple=PAD_MULTIPLE):
    """Read a Chemulator ``.npz`` model, padding the first and last layers (see :func:`pad_layers`).

    Safe to call inside ``jax.jit``: the weights are always concrete arrays, so the
    model can be kept and reused after the trace (e.g. by ``get_model``'s cache).
    """
    # Inside a jit trace, jnp operations are recorded instead of evaluated and would
    # return tracers that become invalid once the trace ends.
    with np.load(path, allow_pickle=False) as f, jax.ensure_compile_time_eval():
        info = json.loads(str(f["info"]))
        n = info["depth"] + 1
        layers = [(jnp.asarray(f[f"layer{i}_weight"]), jnp.asarray(f[f"layer{i}_bias"])) for i in range(n)]
        weights = {k: jnp.asarray(f[k]) for k in ("x_mean", "x_scale", "y_mean", "y_scale")}
        weights["layers"] = pad_layers({"input": layers[0], "hidden": layers[1:-1], "output": layers[-1]},
                                       pad_multiple)
    info["pad_multiple"] = int(pad_multiple)
    return Model(weights, info)

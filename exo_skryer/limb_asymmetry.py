"""Parameter names of multi-column models: every YAML parameter ends in ``_joint`` or in the tag of a column.

- ``transit_1_5d``: ``_east`` (evening) and ``_west`` (morning)
- ``transit_1_5d_map``, ``transit_2d``, ``transit_3d`` with two reference profiles: ``_day`` and ``_night``
- ``emission_1_5d``: ``_c1`` and ``_c2``

``delta_<name>_<tag>`` gives a column as an offset from the other one, ``<name>_<tag> = <name>_<other> + delta``, and
``frac_<name>_<tag>`` as a factor.
"""

from __future__ import annotations

from typing import Dict, Iterable, Mapping, Sequence

import jax.numpy as jnp

__all__ = [
    "LIMB_TAGS",
    "JOINT_TAG",
    "EAST_TAG",
    "WEST_TAG",
    "DAY_TAG",
    "NIGHT_TAG",
    "EAST_DAY_TAG",
    "WEST_DAY_TAG",
    "EAST_NIGHT_TAG",
    "WEST_NIGHT_TAG",
    "C1_TAG",
    "C2_TAG",
    "ANCHOR_TAGS",
    "OFFSET_VECTOR_KEY",
    "anchors_for",
    "split_limb_tag",
    "is_internal_parameter_name",
    "validate_limb_parameter_names",
    "split_limb_parameter_dict",
    "merge_limb_parameter_dict",
    "stack_anchor_params",
    "get_limb_value",
    "jitter_param_name",
    "parse_offset_group_name",
]

JOINT_TAG = "joint"
EAST_TAG = "east"
WEST_TAG = "west"
DAY_TAG = "day"
NIGHT_TAG = "night"
LIMB_TAGS: tuple[str, str, str] = (JOINT_TAG, EAST_TAG, WEST_TAG)
EAST_DAY_TAG, WEST_DAY_TAG = "east_day", "west_day"
EAST_NIGHT_TAG, WEST_NIGHT_TAG = "east_night", "west_night"
C1_TAG, C2_TAG = "c1", "c2"
# Tags of each rt_scheme, offsets are resolved in this order
ANCHOR_TAGS: Dict[str, tuple[str, ...]] = {
    "transit_1_5d": (EAST_TAG, WEST_TAG),
    "transit_1_5d_map": (DAY_TAG, NIGHT_TAG),
    "transit_3d": (EAST_DAY_TAG, WEST_DAY_TAG, EAST_NIGHT_TAG, WEST_NIGHT_TAG),
    "transit_2d": (EAST_DAY_TAG, WEST_DAY_TAG, EAST_NIGHT_TAG, WEST_NIGHT_TAG),  # same tags as transit_3d
    "emission_1_5d": (C1_TAG, C2_TAG),
}
# Column an offset is taken from. With two columns it is the other one, otherwise
# west day from east day and each night from its day
_DELTA_REFERENCE: Dict[str, tuple[str, ...]] = {
    EAST_DAY_TAG: (WEST_DAY_TAG,),
    WEST_DAY_TAG: (EAST_DAY_TAG,),
    EAST_NIGHT_TAG: (EAST_DAY_TAG,),
    WEST_NIGHT_TAG: (WEST_DAY_TAG,),
}
# Compound tags first, so "_east_day" is not read as "_day"
_ALL_TAGS = (EAST_DAY_TAG, WEST_DAY_TAG, EAST_NIGHT_TAG, WEST_NIGHT_TAG,
             JOINT_TAG, EAST_TAG, WEST_TAG, DAY_TAG, NIGHT_TAG, C1_TAG, C2_TAG)
OFFSET_VECTOR_KEY = "__offset_values__"


def anchors_for(rt_scheme: str | None) -> tuple[str, ...] | None:
    """Column tags of an rt_scheme, None for untagged schemes."""
    return ANCHOR_TAGS.get(str(rt_scheme).strip().lower())


def split_limb_tag(name: str) -> tuple[str, str | None]:
    """Return ``(base_name, tag)``, tag is None without a known tag."""
    for tag in _ALL_TAGS:
        token = f"_{tag}"
        if name.endswith(token):
            return name[: -len(token)], tag
    return name, None


def is_internal_parameter_name(name: str) -> bool:
    """Names starting with ``__`` are set at runtime and need no tag."""
    return str(name).startswith("__")


DELTA_PREFIX = "delta_"
FRAC_PREFIX = "frac_"
OFFSET_PREFIXES = (DELTA_PREFIX, FRAC_PREFIX)  # added to or multiplied with the reference column


def _offset_split(base: str) -> tuple[str | None, str]:
    """``(prefix, target)`` of an offset name, ``delta_x`` -> ``("delta_", "x")``, otherwise ``(None, base)``."""
    for pre in OFFSET_PREFIXES:
        if base.startswith(pre):
            return pre, base[len(pre):]
    return None, base


def _references(tag: str, anchors: Sequence[str]) -> tuple[str, ...]:
    """Columns that ``delta_<name>_<tag>`` may be taken from."""
    if len(anchors) == 2:
        return tuple(t for t in anchors if t != tag)
    return _DELTA_REFERENCE.get(tag, ())


def _resolve_order(given: set, deltas: set, anchors: Sequence[str]) -> list | None:
    """(column, reference) pairs that fill ``deltas`` from ``given``, None if some cannot be resolved."""
    resolved, order, todo = set(given), [], set(deltas)
    while todo:
        step = [(a, r) for a in anchors if a in todo for r in _references(a, anchors) if r in resolved][:1]
        if not step:
            return None
        a, r = step[0]
        order.append((a, r)); resolved.add(a); todo.discard(a)
    return order


def validate_limb_parameter_names(names: Iterable[str], anchors: Sequence[str] = (EAST_TAG, WEST_TAG)) -> set[str]:
    """Check the tags and return the base names given for every column.

    A column may be given as an offset (``delta_``, ``frac_``) from its reference column.
    """
    anchors = tuple(anchors)
    label = "/".join(f"_{t}" for t in anchors)
    tagged: dict[str, set[str]] = {}
    untagged: set[str] = set()
    foreign: set[str] = set()

    # Sort the names by tag
    for raw_name in names:
        name = str(raw_name)
        if is_internal_parameter_name(name):
            continue
        base, tag = split_limb_tag(name)
        if tag is None:
            untagged.add(base)
            continue
        if tag != JOINT_TAG and tag not in anchors:
            foreign.add(name)
            continue
        tagged.setdefault(base, set()).add(tag)

    # Errors in the names
    if untagged:
        raise ValueError(
            f"Tagged multi-column models require every YAML parameter to end in _joint or {label}. "
            f"Untagged parameter(s): {', '.join(sorted(untagged))}"
        )
    if foreign:
        raise ValueError(f"Parameters with tags of another geometry (expected _joint or {label}): "
                         f"{', '.join(sorted(foreign))}")

    mixed_joint = sorted(base for base, tags in tagged.items() if JOINT_TAG in tags and tags & set(anchors))
    if mixed_joint:
        raise ValueError(
            f"Parameters cannot mix _joint with {label} for the same base name: {', '.join(mixed_joint)}"
        )

    # Each target needs a value or an offset for every column
    targets = {b for b in tagged if _offset_split(b)[0] is None}
    bad_delta, missing = [], []
    # Offsets need their parameter in another column
    for base, tags in tagged.items():
        pre, target = _offset_split(base)
        if pre is not None:
            others = set().union(*(tagged.get(p + target, set()) for p in OFFSET_PREFIXES if p != pre))
            if (target not in targets or JOINT_TAG in tagged.get(target, set())
                    or tags & tagged.get(target, set()) or tags & others):
                bad_delta.append(base)
    # Every column has to follow from the values and offsets
    for target in targets:
        tags = tagged[target]
        if JOINT_TAG in tags:
            continue
        deltas = set().union(*(tagged.get(p + target, set()) for p in OFFSET_PREFIXES))
        if tags | deltas != set(anchors) or _resolve_order(tags, deltas, anchors) is None:
            missing.append(target)
    # Report the errors
    if bad_delta:
        raise ValueError(
            "Offsets delta_<name>_<anchor> / frac_<name>_<anchor> need <name> given (not joint, not for the "
            "same anchor, not both delta_ and frac_ for one anchor) and resolvable from its reference anchor. "
            f"Invalid: {', '.join(sorted(bad_delta))}"
        )
    if missing:
        raise ValueError(
            f"Each anchor-specific base name needs an entry (or a delta_ offset) for every anchor ({label}). "
            f"Missing or unresolvable for: {', '.join(sorted(missing))}"
        )
    return {base for base, tags in tagged.items() if tags == set(anchors)}


def split_limb_parameter_dict(
    params: Mapping[str, jnp.ndarray],
    anchors: Sequence[str] = (EAST_TAG, WEST_TAG),
) -> tuple[Dict[str, jnp.ndarray], ...]:
    """Split tagged parameters into ``(joint, <column 1>, <column 2>, ...)`` and resolve the offsets."""
    anchors = tuple(anchors)
    validate_limb_parameter_names(params.keys(), anchors)

    # Values of all columns, and of each column
    joint: Dict[str, jnp.ndarray] = {}
    per: Dict[str, Dict[str, jnp.ndarray]] = {t: {} for t in anchors}
    for name, value in params.items():
        if is_internal_parameter_name(name):
            joint[name] = value
            continue
        base, tag = split_limb_tag(str(name))
        if tag == JOINT_TAG:
            joint[base] = value
        elif tag in per:
            per[tag][base] = value
        else:
            raise ValueError(
                f"Parameter '{name}' is missing an explicit _joint/{'/'.join('_' + t for t in anchors)} tag."
            )

    # Add the offsets, starting from the column with a value
    targets = {_offset_split(k)[1] for t in anchors for k in per[t] if _offset_split(k)[0] is not None}
    for target in targets:
        given = {t for t in anchors if target in per[t]}
        deltas = {t for t in anchors if any(p + target in per[t] for p in OFFSET_PREFIXES)}
        for a, r in _resolve_order(given, deltas, anchors):
            if DELTA_PREFIX + target in per[a]:
                per[a][target] = per[r][target] + per[a].pop(DELTA_PREFIX + target)
            else:
                per[a][target] = per[r][target] * per[a].pop(FRAC_PREFIX + target)

    return (joint, *(per[t] for t in anchors))


def merge_limb_parameter_dict(
    joint: Mapping[str, jnp.ndarray],
    limb_specific: Mapping[str, jnp.ndarray],
) -> Dict[str, jnp.ndarray]:
    """Joint and limb parameters in one dictionary, as the 1D kernels expect."""
    out = dict(joint)
    out.update(limb_specific)
    return out


def stack_anchor_params(
    params: Mapping[str, jnp.ndarray],
    anchors: Sequence[str],
) -> tuple[Dict[str, jnp.ndarray], Dict[str, jnp.ndarray]]:
    """``(joint, columns)``, with the full parameters of every column stacked on a leading axis in ``anchors`` order."""
    joint, *per = split_limb_parameter_dict(params, anchors)
    merged = [merge_limb_parameter_dict(joint, a) for a in per]
    keys = set(merged[0])
    if any(set(m) != keys for m in merged):
        raise ValueError("All anchor columns must share identical parameter base names: "
                         + "; ".join(str(sorted(set(m) ^ keys)) for m in merged))
    return joint, {k: jnp.stack([jnp.asarray(m[k]) for m in merged]) for k in sorted(keys)}


def get_limb_value(param_map: Mapping[str, object], base_name: str, limb: str) -> object:
    """Value for the given limb, or the _joint value."""
    limb_key = f"{base_name}_{limb}"
    joint_key = f"{base_name}_{JOINT_TAG}"
    if limb_key in param_map:
        return param_map[limb_key]
    if joint_key in param_map:
        return param_map[joint_key]
    raise KeyError(f"Missing parameter '{limb_key}' or '{joint_key}'")


def jitter_param_name(rt_scheme: str | None) -> str:
    """Name of the jitter parameter of an rt_scheme."""
    return "c_joint" if anchors_for(rt_scheme) else "c"


def parse_offset_group_name(param_name: str, rt_scheme: str | None) -> str | None:
    """Observation offset group in a parameter name, or None."""
    name = str(param_name)
    if anchors_for(rt_scheme):
        base, tag = split_limb_tag(name)
        if tag != JOINT_TAG:
            return None
        if not base.startswith("offset_"):
            return None
        return base[7:]

    if name.startswith("offset_"):
        return name[7:]
    return None

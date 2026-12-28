"""Print the config."""

from types import SimpleNamespace
from typing import Any, Dict, List


__all__ = [
    "format_duration",
    "print_cfg"
]

def format_duration(seconds: float) -> str:
    """Duration [s] as "<d>d <h>h <m>m <s>s"."""
    days, rem = divmod(seconds, 24 * 3600)
    hours, rem = divmod(rem, 3600)
    minutes, seconds_final = divmod(rem, 60)

    return f"{int(days)}d {int(hours)}h {int(minutes)}m {seconds_final:.3f}s"


def _format_value(value: Any) -> str:
    """Value as a short string."""
    # Single values
    if value is None:
        return "None"
    if isinstance(value, bool):
        return str(value).lower()
    # Sections of the config
    if isinstance(value, SimpleNamespace):
        entries = [f"{k}={_format_value(v)}" for k, v in vars(value).items()]
        return ", ".join(entries) if entries else "{}"
    if isinstance(value, dict):
        entries = [f"{k}={_format_value(v)}" for k, v in value.items()]
        return ", ".join(entries) if entries else "{}"
    # Lists, written out if short
    if isinstance(value, (list, tuple)):
        if not value:
            return "[]"
        if all(isinstance(v, SimpleNamespace) for v in value):
            count = len(value)
            plural = "entry" if count == 1 else "entries"
            return f"{count} {plural}"
        if all(not isinstance(v, (list, tuple, dict, SimpleNamespace)) for v in value) and len(value) <= 5:
            return "[" + ", ".join(str(v) for v in value) + "]"
        return f"{len(value)} items"
    return str(value)


def _print_kv_table(title: str, data: Dict[str, Any]) -> None:
    """Print a key and value table."""
    print()
    print("=" * 60)
    print(title)
    print("=" * 60)

    if not data:
        print("(none)")
        return

    k_width = max(len(k) for k in data.keys())
    for k, v in data.items():
        print(f"{k.ljust(k_width)}  : {_format_value(v)}")


def _print_params_table(params: List[SimpleNamespace]) -> None:
    """Print the parameters."""
    print()
    print("=" * 60)
    print("PARAMETERS")
    print("=" * 60)

    if not params:
        print("(no parameters defined)")
        return

    header = ["name", "dist", "transform", "value/low", "high", "init"]
    rows: List[List[str]] = []

    # One row for each parameter
    for p in params:
        name = str(getattr(p, "name", ""))
        dist = str(getattr(p, "dist", ""))
        transform = str(getattr(p, "transform", ""))

        if dist == "delta":
            val = getattr(p, "value", "")
            low_str = "" if val is None else str(val)
            high_str = ""
        else:
            low = getattr(p, "low", "")
            high = getattr(p, "high", "")
            low_str = "" if low is None else str(low)
            high_str = "" if high is None else str(high)

        init = getattr(p, "init", "")
        init_str = "" if init is None else str(init)

        rows.append([name, dist, transform, low_str, high_str, init_str])

    # Column widths
    cols = list(zip(header, *rows))
    widths = [max(len(str(x)) for x in col) for col in cols]

    def fmt_row(row):
        return "  ".join(str(x).ljust(w) for x, w in zip(row, widths))

    print(fmt_row(header))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print(fmt_row(r))


def _print_opac_list(title: str, items: List[SimpleNamespace]) -> None:
    """Print the entries of one opacity type."""
    print()
    print("=" * 60)
    print(title)
    print("=" * 60)

    if not items:
        print("(none)")
        return

    # Keys of all entries
    all_keys = set()
    for it in items:
        all_keys.update(vars(it).keys())

    # species and path first
    preferred = ["species", "path"]
    keys = [k for k in preferred if k in all_keys] + \
           [k for k in sorted(all_keys) if k not in preferred]

    header = keys
    # One row for each entry
    rows: List[List[str]] = []
    for it in items:
        d = vars(it)
        rows.append([_format_value(d.get(k, "")) for k in keys])

    # Column widths
    cols = list(zip(header, *rows))
    widths = [max(len(str(x)) for x in col) for col in cols]

    def fmt_row(row):
        return "  ".join(str(x).ljust(w) for x, w in zip(row, widths))

    print(fmt_row(header))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print(fmt_row(r))


def print_cfg(cfg: SimpleNamespace) -> None:
    """Print the config: data, physics, opac, params, sampling (chosen engine only) and runtime."""

    print("=" * 60)
    print("CONFIGURATION SUMMARY")
    print("=" * 60)

    # Data
    data = getattr(cfg, "data", SimpleNamespace())
    _print_kv_table(
        "DATA",
        {k: v for k, v in vars(data).items()},
    )

    # Physics
    physics = getattr(cfg, "physics", SimpleNamespace())
    _print_kv_table(
        "PHYSICS",
        {k: v for k, v in vars(physics).items()},
    )

    # Opacities
    opac = getattr(cfg, "opac", SimpleNamespace())

    _print_kv_table(
        "OPACITY CONFIG (overview)",
        {k: v for k, v in vars(opac).items()},
    )

    # Line
    line_cfg = getattr(opac, "line", None)
    if isinstance(line_cfg, list):
        _print_opac_list("OPACITY [line]", line_cfg)
    else:
        _print_kv_table("OPACITY [line]", {"line": line_cfg})

    # CIA
    cia_cfg = getattr(opac, "cia", None)
    if isinstance(cia_cfg, list):
        _print_opac_list("OPACITY [cia]", cia_cfg)
    else:
        _print_kv_table("OPACITY [cia]", {"cia": cia_cfg})

    # Rayleigh
    ray_cfg = getattr(opac, "ray", None)
    if isinstance(ray_cfg, list):
        _print_opac_list("OPACITY [ray]", ray_cfg)
    else:
        _print_kv_table("OPACITY [ray]", {"ray": ray_cfg})

    # Cloud
    cld_cfg = getattr(opac, "cloud", None)
    if isinstance(cld_cfg, list):
        _print_opac_list("OPACITY [cloud]", cld_cfg)
    else:
        _print_kv_table("OPACITY [cloud]", {"cloud": cld_cfg})

    # Parameters
    params = getattr(cfg, "params", []) or []
    _print_params_table(params)

    # Sampling, chosen engine only
    sampling = getattr(cfg, "sampling", SimpleNamespace())
    if vars(sampling):
        engine = getattr(sampling, "engine", None)

        _print_kv_table(
            "SAMPLING (ENGINE CHOICE)",
            {"engine": engine} if engine is not None else {},
        )

        # Settings of the chosen sampler only
        if engine is not None:
            chosen = getattr(sampling, engine, None)

            if isinstance(chosen, SimpleNamespace):
                chosen_dict = vars(chosen).copy()

                # jaxns.termination is its own table
                if engine == "jaxns":
                    term = chosen_dict.pop("termination", None)

                    _print_kv_table(
                        f"SAMPLING [{engine}]",
                        chosen_dict,
                    )

                    if isinstance(term, SimpleNamespace):
                        _print_kv_table(
                            "SAMPLING [jaxns] - termination",
                            vars(term),
                        )
                else:
                    _print_kv_table(
                        f"SAMPLING [{engine}]",
                        chosen_dict,
                    )
            else:
                _print_kv_table(
                    f"SAMPLING [{engine}]",
                    {},
                )
    else:
        _print_kv_table("SAMPLING", {})

    # Runtime
    runtime = getattr(cfg, "runtime", SimpleNamespace())
    _print_kv_table(
        "RUNTIME",
        {k: v for k, v in vars(runtime).items()},
    )

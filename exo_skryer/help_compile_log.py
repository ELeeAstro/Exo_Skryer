"""Readable JIT-compilation progress: what is being compiled, and how long it took.

JAX's ``jax_log_compiles`` reports every compilation (including tiny internal ops) as several
WARNING log lines. :func:`enable_compile_log` turns these into one line when a real compilation
starts and one when it finishes, e.g.::

    [compile] 10:42:07 compiling jit(_loglike_jax) on rocm ...
    [compile] 10:45:11 jit(_loglike_jax) compiled in 184.2 s (trace 3.1 s, lowering 6.0 s, XLA 175.1 s)

The likelihood / forward-model programs are always reported. Any other compilation is announced
only once it has run for ``min_report_s`` (so the many quick internal ones stay silent but are
counted); :func:`compile_summary` gives the totals.
Enabled from ``run_retrieval`` with ``runtime.log_compiles`` (default true).
"""
from __future__ import annotations

import logging
import re
import threading
import time

__all__ = ["enable_compile_log", "compile_summary"]

_SOURCES = ("jax._src.dispatch", "jax._src.interpreters.pxla")
_TRACE = re.compile(r"Finished tracing (.+?) for jit in ([0-9.eE+-]+) sec")
_START = re.compile(r"Compiling (jit\(.+?\)) ")
_LOWER = re.compile(r"Finished jaxpr to MLIR module conversion (jit\(.+?\)) in ([0-9.eE+-]+) sec")
_XLA = re.compile(r"Finished XLA compilation of (jit\(.+?\)) in ([0-9.eE+-]+) sec")
_ALWAYS = re.compile(r"log_?like|loglik|forward|fwd|spectrum|model", re.I)


class _CompileLog(logging.Filter):
    """Logger filter that consumes JAX's compile messages and prints a summary per compilation."""

    def __init__(self, platform: str, min_report_s: float):
        super().__init__()
        self.platform = platform
        self.min_report_s = min_report_s
        self.trace_s: dict[str, float] = {}
        self.lower_s: dict[str, float] = {}
        self.n_compiles = 0
        self.total_s = 0.0
        self.slowest: tuple[str, float] = ("", 0.0)
        self.pending: dict[str, threading.Timer] = {}
        self.announced: set[str] = set()
        self.lock = threading.Lock()

    def _announce(self, name: str, t0: str) -> None:
        with self.lock:
            self.pending.pop(name, None)
            self.announced.add(name)
        print(f"[compile] {t0} compiling {name} on {self.platform} ...", flush=True)

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        if m := _TRACE.search(msg):
            self.trace_s[f"jit({m.group(1)})"] = float(m.group(2))
            return False
        if m := _START.search(msg):
            name, t0 = m.group(1), time.strftime("%H:%M:%S")
            if _ALWAYS.search(name):
                self._announce(name, t0)
            else:  # announce only if still compiling after min_report_s
                timer = threading.Timer(self.min_report_s, self._announce, (name, t0))
                timer.daemon = True
                with self.lock:
                    self.pending[name] = timer
                timer.start()
            return False
        if m := _LOWER.search(msg):
            self.lower_s[m.group(1)] = float(m.group(2))
            return False
        if m := _XLA.search(msg):
            name, xla = m.group(1), float(m.group(2))
            trace, lower = self.trace_s.pop(name, 0.0), self.lower_s.pop(name, 0.0)
            total = trace + lower + xla
            self.n_compiles += 1
            self.total_s += total
            if total > self.slowest[1]:
                self.slowest = (name, total)
            with self.lock:
                timer = self.pending.pop(name, None)
                shown = name in self.announced
                self.announced.discard(name)
            if timer is not None:
                timer.cancel()
            if shown or total >= self.min_report_s:
                print(f"[compile] {time.strftime('%H:%M:%S')} {name} compiled in {total:.1f} s "
                      f"(trace {trace:.1f} s, lowering {lower:.1f} s, XLA {xla:.1f} s)", flush=True)
            return False
        return True


_ACTIVE: _CompileLog | None = None


def enable_compile_log(platform: str, min_report_s: float = 1.0) -> None:
    """Turn on ``jax_log_compiles`` and print one start and one finish line per compilation."""
    global _ACTIVE
    import jax

    if _ACTIVE is not None:
        return
    _ACTIVE = _CompileLog(platform, min_report_s)
    for name in _SOURCES:
        logger = logging.getLogger(name)
        logger.addFilter(_ACTIVE)
        if logger.getEffectiveLevel() > logging.WARNING:
            logger.setLevel(logging.WARNING)
    jax.config.update("jax_log_compiles", True)


def compile_summary() -> str | None:
    """One-line total of the compilations seen so far, or None if logging is off."""
    if _ACTIVE is None or _ACTIVE.n_compiles == 0:
        return None
    name, slow = _ACTIVE.slowest
    return (f"[compile] total {_ACTIVE.total_s:.1f} s over {_ACTIVE.n_compiles} compilations "
            f"(slowest: {name}, {slow:.1f} s)")

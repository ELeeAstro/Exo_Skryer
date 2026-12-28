"""Print a line when a JIT compilation starts and finishes (runtime.log_compiles).

The likelihood and forward model are always printed, others only if they take longer than ``min_report_s``.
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
    """Logging filter that replaces the JAX compile messages."""

    def __init__(self, platform: str, min_report_s: float):
        # Times of each function, and the total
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
        """Read the JAX log messages, print one line for each compilation."""
        # Tracing
        msg = record.getMessage()
        if m := _TRACE.search(msg):
            self.trace_s[f"jit({m.group(1)})"] = float(m.group(2))
            return False
        # Start of a compilation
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
        # Lowering
        if m := _LOWER.search(msg):
            self.lower_s[m.group(1)] = float(m.group(2))
            return False
        # End of a compilation, add up its parts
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
            # Stop the timer, print the time
            if timer is not None:
                timer.cancel()
            if shown or total >= self.min_report_s:
                print(f"[compile] {time.strftime('%H:%M:%S')} {name} compiled in {total:.1f} s "
                      f"(trace {trace:.1f} s, lowering {lower:.1f} s, XLA {xla:.1f} s)", flush=True)
            return False
        return True


_ACTIVE: _CompileLog | None = None


def enable_compile_log(platform: str, min_report_s: float = 1.0) -> None:
    """Turn on the compile messages."""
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
    """Total of the compilations so far, None if the messages are off."""
    if _ACTIVE is None or _ACTIVE.n_compiles == 0:
        return None
    name, slow = _ACTIVE.slowest
    return (f"[compile] total {_ACTIVE.total_s:.1f} s over {_ACTIVE.n_compiles} compilations "
            f"(slowest: {name}, {slow:.1f} s)")

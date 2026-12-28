"""Set the runtime environment (platform, devices, threads). Must run before JAX is imported."""

import os

__all__ = ["apply_runtime_env", "normalize_runtime_platform"]


_PLATFORM_ALIASES = {
    "gpu": "cuda",  # old name
    "amd": "rocm",
    "hip": "rocm",
}
_SUPPORTED_PLATFORMS = frozenset(("cpu", "cuda", "rocm"))


def normalize_runtime_platform(platform):
    """JAX platform name of runtime.platform."""
    normalized = str(platform or "cpu").strip().lower()
    normalized = _PLATFORM_ALIASES.get(normalized, normalized)
    if normalized not in _SUPPORTED_PLATFORMS:
        choices = "cpu, cuda, rocm (or the legacy gpu alias)"
        raise ValueError(
            f"Unsupported runtime.platform {platform!r}; choose one of: {choices}"
        )
    return normalized


def _append_env_flags(name, flags):
    """Add flags to an environment variable, keeping the ones already set."""
    current = os.environ.get(name, "").strip()
    os.environ[name] = " ".join(part for part in (current, flags) if part)


# Rank of the process on its node, set by the MPI or Slurm launcher
_LOCAL_RANK_VARS = (
    "OMPI_COMM_WORLD_LOCAL_RANK",
    "MPI_LOCALRANKID",
    "PMI_LOCAL_RANK",
    "MV2_COMM_WORLD_LOCAL_RANK",
    "SLURM_LOCALID",
)


def _limit_cpu_threads(threads):
    """Limit the process to a number of CPU cores (Linux only).

    XLA has no thread flag, it uses the cores the process is allowed to run on. Processes on the same node take
    different cores.
    """
    # Only on Linux
    if threads < 1:
        raise ValueError(f"runtime.threads must be >= 1, got {threads}")
    if not hasattr(os, "sched_setaffinity"):
        print(
            f"[warn] runtime.threads={threads} cannot be enforced on this OS; "
            "JAX will use all available cores."
        )
        return
    # Cores that this process can use
    allowed = sorted(os.sched_getaffinity(0))
    if threads >= len(allowed):
        return
    # Different cores for each task on a node
    local_rank = next(
        (int(os.environ[v]) for v in _LOCAL_RANK_VARS if os.environ.get(v, "").isdigit()),
        0,
    )
    start = (local_rank * threads) % len(allowed)
    cores = {allowed[(start + i) % len(allowed)] for i in range(threads)}
    os.sched_setaffinity(0, cores)


def apply_runtime_env(rc):
    """Set the environment from the runtime config. Must run before JAX is imported.

    Options::

        runtime:
          platform: cpu | cuda | rocm    # gpu is the same as cuda
          cuda_visible_devices: "0,1"
          rocm_visible_devices: "0,1"
          preallocate: true | false      # GPU memory
          mem_fraction: 0.75             # GPU memory fraction
          threads: 4                     # CPU cores
          blackjax_threads: 4            # CPU devices
          numpyro_threads: 4             # CPU devices
          numpyro_platform: cpu | cuda | rocm

    Returns
    -------
    int or None
        Number of NumPyro host devices.
    """
    rt = getattr(rc, "runtime", rc)
    if rt is None:
        return None

    platform = normalize_runtime_platform(getattr(rt, "platform", "cpu"))
    os.environ["JAX_PLATFORMS"] = platform
    # JAX_PLATFORM_NAME would override JAX_PLATFORMS
    os.environ.pop("JAX_PLATFORM_NAME", None)

    # CUDA settings
    if platform == "cuda":
        visible = getattr(rt, "cuda_visible_devices", None)
        if visible is not None and str(visible) != "":
            os.environ["CUDA_VISIBLE_DEVICES"] = str(visible)

        tf_gpu_allocator = getattr(rt, "tf_gpu_allocator", None)
        if tf_gpu_allocator:
            os.environ.setdefault("TF_GPU_ALLOCATOR", str(tf_gpu_allocator))

        _append_env_flags(
            "XLA_FLAGS",
            "--xla_gpu_enable_latency_hiding_scheduler=true "
            "--xla_gpu_enable_highest_priority_async_stream=true "
            "--xla_gpu_deterministic_ops=true",
        )
        # Put short kernel sequences into CUDA graphs, less launch overhead
        if "--xla_gpu_graph_min_graph_size" not in os.environ.get("XLA_FLAGS", ""):
            _append_env_flags("XLA_FLAGS", "--xla_gpu_graph_min_graph_size=2")
    elif platform == "rocm":
        visible = getattr(rt, "rocm_visible_devices", None)
        if visible is not None and str(visible) != "":
            # ROCR_VISIBLE_DEVICES is the AMD recommendation for Linux
            os.environ["ROCR_VISIBLE_DEVICES"] = str(visible)
    else:
        # Do not look for GPUs
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        # jax_threads is the old name of threads
        threads = getattr(rt, "threads", None)
        if threads is None:
            threads = getattr(rt, "jax_threads", None)
        if threads is not None:
            _limit_cpu_threads(int(threads))

    if platform in ("cuda", "rocm"):
        # An exported environment variable takes priority over runtime.preallocate
        from . import PREALLOCATE_ENV_FROM_USER
        want = "true" if bool(getattr(rt, "preallocate", False) or False) else "false"
        if not PREALLOCATE_ENV_FROM_USER:
            if want != os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"):
                import sys
                xb = sys.modules.get("jax._src.xla_bridge")
                if xb is not None and getattr(xb, "_backends", None):
                    print(f"[warn] runtime.preallocate: {want} ignored: the JAX backend was initialised before "
                          f"apply_runtime_env ran; using XLA_PYTHON_CLIENT_PREALLOCATE="
                          f"{os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE')}")
            os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = want
        mem_fraction = getattr(rt, "mem_fraction", 0.75)
        os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", str(mem_fraction))

    # NumPyro platform replaces JAX_PLATFORMS
    np_platform = getattr(rt, "numpyro_platform", None)
    if np_platform:
        os.environ["JAX_PLATFORMS"] = normalize_runtime_platform(np_platform)

    # Adding-doubling splits the wavelengths over CPU devices, one per thread
    phys = getattr(rc, "physics", None)
    em_scheme = str(getattr(phys, "em_scheme", "") or "").lower()
    if (platform == "cpu" and em_scheme in ("adding_doubling", "ad")
            and getattr(rt, "blackjax_threads", None) is None
            and "--xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", "")):
        n_dev = getattr(rt, "threads", None) or getattr(rt, "jax_threads", None) or os.cpu_count() or 1
        _append_env_flags("XLA_FLAGS", f"--xla_force_host_platform_device_count={int(n_dev)}")

    # Threads of blackjax and NumPyro
    blackjax_threads = getattr(rt, "blackjax_threads", None)
    if blackjax_threads is not None:
        _append_env_flags(
            "XLA_FLAGS",
            f"--xla_force_host_platform_device_count={int(blackjax_threads)}",
        )

    numpyro_threads = getattr(rt, "numpyro_threads", None)
    return int(numpyro_threads) if numpyro_threads is not None else None

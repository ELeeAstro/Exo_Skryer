import os as _os

# No GPU memory preallocation by default, must be set before JAX starts
# An exported environment variable takes priority over runtime.preallocate
PREALLOCATE_ENV_FROM_USER = "XLA_PYTHON_CLIENT_PREALLOCATE" in _os.environ
_os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

try:
    from .version import version as __version__
except ImportError:
    __version__ = ''

# Modules are not imported here, so that the platform can be set before JAX is imported

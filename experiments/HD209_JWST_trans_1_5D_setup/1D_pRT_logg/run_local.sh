#!/bin/bash
# Local CPU run of this setup. Output: ES_local.out; resumes from nautilus_checkpoint.hdf5 if present.
cd "$(dirname "$0")"
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
~/.pixi/bin/pixi run --manifest-path ../../../pyproject.toml \
    python -u -m exo_skryer.run_retrieval --config retrieval_config.yaml
echo "RUN_DONE $(date) exit $?"

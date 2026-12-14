.. _install:

************
Installation
************


First: Get the code
-------------------

Clone the repository:

.. code-block:: bash

   git clone https://github.com/ELeeAstro/Exo_Skryer.git

Change into the repository directory:

.. code-block:: bash

   cd Exo_Skryer

.. note::

    **JAX and GPU support:** ``Exo_Skryer`` installs CPU ``jax`` automatically.
    For GPU acceleration use the CUDA or ROCm routes below (Linux only), which
    install the matching JAX packages for you.

Recommended: install in a clean environment
-------------------------------------------

We strongly recommend installing Exo_Skryer into a dedicated environment (not ``base``),
to avoid dependency conflicts (JAX, NumPyro, plotting, etc.). Exo_Skryer requires
Python 3.14.

Pixi
^^^^

`Pixi <https://pixi.sh>`_ builds the environment from ``pyproject.toml`` and the
committed ``pixi.lock``, so every machine gets the same package versions. Compiled
libraries (NumPy, SciPy, HDF5, netCDF, …) come from conda-forge; JAX and the
JAX-based packages come from PyPI so the latest JAX release is used. No conda
installation or ``base`` environment is needed.

**Step 1** — install pixi (once per machine):

.. code-block:: bash

   curl -fsSL https://pixi.sh/install.sh | sh

**Step 2** — create the environment from the repository root:

.. code-block:: bash

   pixi install

**Step 3** — run commands inside the environment, either one at a time or from
an activated shell:

.. code-block:: bash

   pixi run retrieval experiments/<experiment>/retrieval_config.yaml   # or retrieval_<name>.yaml (outputs in <name>/)
   pixi shell                  # activated shell; leave with `exit`

The environments defined in ``pyproject.toml`` (all Python 3.14) are:

=============  ==========================================================
Environment    Contents
=============  ==========================================================
``default``    CPU JAX, atmodeller and the test tools (macOS arm64 and
               Linux x86-64)
``cuda``       NVIDIA GPU JAX (``jax[cuda13]``), Linux x86-64 only
``rocm``       AMD GPU JAX for a system ROCm 10.2, Linux x86-64 only
``docs``       Sphinx documentation build
=============  ==========================================================

Every environment includes pocoMC, PyMultiNest, nessai, PyTorch and the compiled
MultiNest library, so all of these samplers run without further setup.

Select one with ``-e``. The tasks (``pixi task list``) are:

.. code-block:: bash

   pixi run retrieval <config.yaml>          # run a retrieval (add -e cuda / -e rocm on a GPU)
   pixi run devices                          # JAX version and the devices JAX can see
   pixi run test                             # test suite
   pixi run docs                             # HTML docs in docs/_build/html

.. note::

   On a cluster, set ``PIXI_CACHE_DIR`` to a scratch or project directory
   before ``pixi install`` to keep the package cache out of your home quota.

Conda / Mambaforge
^^^^^^^^^^^^^^^^^^

The quickest route is the ready-made environment file in the repository root, which
mirrors the pixi ``default`` environment:

.. code-block:: bash

   conda env create -f environment.yml
   conda activate exo_skryer

Or step by step:

**Step 1** — create a fresh environment:

.. code-block:: bash

   conda create -n exo_skryer python=3.14 -y

**Step 2** — activate the environment:

.. code-block:: bash

   conda activate exo_skryer

**Step 2b** — install pip, the MultiNest library that PyMultiNest loads, and PyTorch
with nessai from conda-forge:

.. code-block:: bash

   conda install -c conda-forge pip multinest pytorch nessai

.. note::

   pocoMC and nessai need PyTorch. Installed from conda-forge it shares the OpenMP
   runtime with conda's NumPy; leaving it to pip in step 3 brings a second OpenMP
   runtime from the PyPI wheels, which can crash at start-up (``OMP: Error #15``).

**Step 3** — install Exo Skryer and its dependencies (add ``[atmodeller]`` for the
atmodeller chemistry backend, as ``environment.yml`` does):

.. code-block:: bash

   python -m pip install -e .


Python venv (alternative)
^^^^^^^^^^^^^^^^^^^^^^^^^

**Step 1** — create a venv inside the repo with a Python 3.14 interpreter:

.. code-block:: bash

   python3.14 -m venv .venv

**Step 2** — activate the venv:

.. code-block:: bash

   source .venv/bin/activate

.. note::

   On Windows use: ``.venv\Scripts\activate``

**Step 3** — install Exo Skryer and its dependencies:

.. code-block:: bash

   python -m pip install -e .

Optional packages
^^^^^^^^^^^^^^^^^

Add further packages as extras, for example
``python -m pip install -e ".[atmodeller]"``:

* ``atmodeller``: the atmodeller chemistry backend
* ``gpu``: NVIDIA GPU JAX (``jax[cuda13]``); see below
* ``rocm``: AMD GPU JAX for a system ROCm 10.2 (AMD's ``jax-rocm10`` plugin); see below
* ``test`` and ``docs``: pytest, and the Sphinx documentation build

Every sampler and the bundled Chemulator emulator (the ``emulators`` package, with
its trained weights) are installed by default.

.. note::

   pip installs the PyMultiNest wrapper but cannot install the compiled MultiNest
   library it loads. In a venv, the ``pymultinest`` engine stops with an error until
   you `build MultiNest <https://johannesbuchner.github.io/PyMultiNest/install.html>`_.
   All other samplers are unaffected. The pixi and conda routes include the library.

GPU Installation (NVIDIA/CUDA)
------------------------------

GPU support requires Linux with an NVIDIA GPU (SM ≥ 7.5, i.e. Turing or newer)
and NVIDIA driver ≥ 580. GPU JAX wheels are not available for macOS or Windows.

**Option 1 — pip (GPU extra)**

Install the ``gpu`` optional dependency group, which pulls in ``jax[cuda13]``
including the CUDA runtime:

.. code-block:: bash

   python -m pip install -e ".[gpu]"

Verify that JAX sees your GPU:

.. code-block:: bash

   python -c "import jax; print(jax.devices())"

You should see a ``CudaDevice`` listed alongside the CPU device.

**Option 2 — pixi (recommended for HPC clusters)**

The ``cuda`` environment installs ``jax[cuda13]``, including the CUDA runtime,
so only the NVIDIA driver is needed on the system:

.. code-block:: bash

   pixi install -e cuda
   pixi run -e cuda devices

**Option 3 — conda**

A ready-made conda environment file is provided. Like ``environment.yml`` it takes
the compiled libraries (NumPy, SciPy, PyTorch, MultiNest, ...) from conda-forge and
installs Exo_Skryer with pip, here with the ``gpu`` extra, so JAX comes from PyPI as
``jax[cuda13]`` (its wheels bundle the CUDA runtime; only the NVIDIA driver is needed).
Linux x86-64 only. Run this from the repository root:

.. code-block:: bash

   conda env create -f environment_gpu.yml
   conda activate exo_skryer_gpu

.. note::

   The JAX team recommends ``jax[cuda13]`` (CUDA 13, cuDNN ≥ 9.8) and plans
   to drop CUDA 12 support in a future release. See the
   `JAX installation guide <https://docs.jax.dev/en/latest/installation.html>`_
   for the latest requirements.

AMD APU Installation (ROCm)
----------------------------

Exo Skryer supports AMD GPUs and APUs through JAX's ROCm plugin on Linux. ROCm
does not support every Ryzen APU, so first check the Ryzen APU and operating
system tables in AMD's current `ROCm compatibility matrix
<https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html>`_.
The graphics model or LLVM target reported by ``rocminfo`` must be supported;
having an AMD integrated GPU alone is not sufficient.

**Option 1 — AMD's JAX container (recommended)**

AMD publishes a preconfigured ``rocm/jax`` image. From the repository root:

.. code-block:: bash

   docker pull rocm/jax:latest
   docker run --rm -it \
       --device=/dev/kfd --device=/dev/dri \
       --group-add video --ipc=host --shm-size 16G \
       -v "$PWD":/workspace -w /workspace \
       rocm/jax:latest bash
   python -m pip install -e .

For reproducible work, replace ``latest`` with a versioned tag whose Python and
JAX versions satisfy this project. AMD's `JAX on ROCm installation guide
<https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/jax/install.html>`_
lists current validated images and matching package versions.

**Option 2 — bare metal (ROCm 10.2, the default)**

Install ROCm 10.2 for the exact APU or GPU and Linux release (on a cluster with
environment modules, load it, for example ``module load gcc rocm/10.2``; batch jobs need
the same), then install Exo Skryer with the ``rocm`` extra. It pins JAX 0.11.2 with AMD's
``jax-rocm10`` plugin and PJRT built for exactly ROCm 10.2.0, which use the system ROCm.
Those two wheels are on AMD's package index, so pip needs it as an extra index:

.. code-block:: bash

   rocminfo | grep -m1 gfx
   export LLVM_PATH=/opt/rocm/llvm
   python -m pip install -e ".[rocm]" --extra-index-url https://stable.repo.amd.com/rocm/whl-next/
   python -c "import jax; print(jax.devices())"

The JAX check should show a ``RocmDevice``. If device access is denied, ensure
the user belongs to the system's ``render`` and ``video`` groups, then log out
and back in.

**Option 3 — pixi**

The ``rocm`` environment installs the same ``rocm`` extra (it adds AMD's index itself)
on Python 3.14, and sets ``LLVM_PATH=/opt/rocm/llvm`` when it is activated. Make ROCm
10.2 available first, as above:

.. code-block:: bash

   pixi install -e rocm
   pixi run -e rocm devices

**Option 4 — conda**

``environment_rocm.yml`` installs the ``rocm`` extra on the same conda-forge base as
``environment.yml``. Linux x86-64 only. Make ROCm 10.2 available first, then from the
repository root:

.. code-block:: bash

   conda env create -f environment_rocm.yml
   conda activate exo_skryer_rocm
   python -c "import jax; print(jax.devices())"

.. note::

   With an older system ROCm 7.x, install JAX's own build for it instead of the
   ``rocm`` extra: ``python -m pip install -e . "jax[rocm7-local]"``.

Finally select ROCm in the retrieval configuration. On a single-APU machine,
``rocm_visible_devices`` may be omitted:

.. code-block:: yaml

   runtime:
     platform: rocm
     rocm_visible_devices: "0"
     preallocate: false
     mem_fraction: 0.75
     threads: 4

On CPU runs, ``threads`` limits the cores JAX uses by restricting the process's
CPU affinity. This is Linux-only; on macOS JAX uses every core and a warning is
printed. Processes sharing a node under MPI or Slurm take consecutive blocks of
``threads`` cores by local rank.

The ``gpu`` platform remains a CUDA alias for compatibility and will not select
an AMD device. APU memory is shared with the CPU; reduce ``mem_fraction`` if the
desktop or retrieval is being starved of memory.

If JAX fails with ``assert _default_backend is not None``, first check the
configuration for ``platform: gpu``. That value forces CUDA; change it to
``platform: rocm`` for an AMD APU. If ROCm then fails during startup, compare
the installed JAX packages and confirm device access:

.. code-block:: bash

   python -m pip list | grep -E '^jax|rocm'
   rocminfo | grep -m1 gfx
   ls -l /dev/kfd /dev/dri/render*

Install via pip (coming soon)
-----------------------------

Once ``exo_skryer`` is available on PyPI, you will be able to install it with:

.. code-block:: bash

   python -m pip install exo_skryer


Verify installation
-------------------

Check that the package imports correctly:

.. code-block:: bash

   python -c "import exo_skryer, emulators; print('exo_skryer import ok')"

Building the docs
-----------------

With pixi, build the docs from the repository root with:

.. code-block:: bash

   pixi run docs

Otherwise, the easiest method is via tox from the repository root.

Install tox:

.. code-block:: bash

   python -m pip install tox

Build the docs:

.. code-block:: bash

   tox -e build-docs

The built HTML documentation will be in:

- ``docs/_build/html/index.html``

Running the web app (config generator)
--------------------------------------

The web interface is a Streamlit app in ``web_interface/``. It generates
retrieval YAML configuration files.

Navigate to the web interface directory:

.. code-block:: bash

   cd web_interface

Install the app dependencies:

.. code-block:: bash

   python -m pip install -r requirements.txt

Start the app:

.. code-block:: bash

   streamlit run app.py

Streamlit will print a local URL (typically ``http://localhost:8501``).

Next steps
----------

See :doc:`gettingstarted` for next steps, and running a test retrieval model!

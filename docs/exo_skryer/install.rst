.. _install:

************
Installation
************

Exo Skryer needs Python 3.14 and runs on Linux and macOS. GPUs need Linux.

.. code-block:: bash

   git clone https://github.com/ELeeAstro/Exo_Skryer.git
   cd Exo_Skryer

There are three ways to install it. Pixi is recommended, as every machine gets the same package versions.

Pixi
----

Install `pixi <https://pixi.sh>`_ once per machine, then make the environment from the repository root:

.. code-block:: bash

   curl -fsSL https://pixi.sh/install.sh | sh
   pixi install

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Environment
     - Content
   * - ``default``
     - CPU, with atmodeller and the test tools
   * - ``cuda``
     - NVIDIA GPU (``jax[cuda13]``), Linux x86-64
   * - ``rocm``
     - AMD GPU with ROCm 10.2, Linux x86-64
   * - ``docs``
     - to build the documentation

All samplers are included. Choose the environment with ``-e``:

.. code-block:: bash

   pixi run retrieval experiments/<setup>/retrieval_config.yaml           # CPU
   pixi run -e cuda retrieval experiments/<setup>/retrieval_config.yaml   # NVIDIA GPU
   pixi run devices                                                       # devices that JAX sees
   pixi shell                                                             # activated shell, leave with exit

On a cluster, set ``PIXI_CACHE_DIR`` to a scratch folder to keep the package cache out of your home folder.

Conda
-----

.. code-block:: bash

   conda env create -f environment.yml
   conda activate exo_skryer

Use ``environment_gpu.yml`` for NVIDIA and ``environment_rocm.yml`` for AMD GPUs.

venv and pip
------------

.. code-block:: bash

   python3.14 -m venv .venv
   source .venv/bin/activate
   python -m pip install -e .

Optional packages are added as e.g. ``python -m pip install -e ".[atmodeller]"``:

- ``atmodeller``: the atmodeller chemistry
- ``gpu``, ``rocm``: JAX for NVIDIA and AMD GPUs
- ``test``, ``docs``: pytest and Sphinx

pip does not install the MultiNest library. For the ``pymultinest`` sampler `build it
<https://johannesbuchner.github.io/PyMultiNest/install.html>`_ first, or use pixi or conda.

If you add packages to a conda environment by hand, take PyTorch from conda-forge. The PyPI version has its own OpenMP,
which can crash at the start with ``OMP: Error #15``.

NVIDIA GPUs
-----------

Only the NVIDIA driver is needed (580 or later, for Turing GPUs or newer), CUDA 13 is installed with JAX.

.. code-block:: bash

   pixi install -e cuda
   pixi run -e cuda devices

or with pip:

.. code-block:: bash

   python -m pip install -e ".[gpu]"
   python -c "import jax; print(jax.devices())"

This should print a ``CudaDevice``. Set ``runtime.platform: cuda`` in the YAML file.

AMD GPUs
--------

Check first that AMD supports your GPU or APU in the `ROCm compatibility matrix
<https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html>`_, and install ROCm 10.2.
On a cluster load it as a module, also in the batch job.

.. code-block:: bash

   module load gcc rocm/10.2
   pixi install -e rocm
   pixi run -e rocm devices

or with pip, using the package index of AMD:

.. code-block:: bash

   export LLVM_PATH=/opt/rocm/llvm
   python -m pip install -e ".[rocm]" --extra-index-url https://stable.repo.amd.com/rocm/whl-next/
   python -c "import jax; print(jax.devices())"

This should print a ``RocmDevice``. Set ``runtime.platform: rocm`` in the YAML file. ``platform: gpu`` means CUDA.

With ROCm 7 use ``python -m pip install -e . "jax[rocm7-local]"``. AMD also has a container with JAX, ``rocm/jax``:

.. code-block:: bash

   docker run --rm -it --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host --shm-size 16G \
       -v "$PWD":/workspace -w /workspace rocm/jax:latest bash
   python -m pip install -e .

If it does not work:

- access denied: your user must be in the groups ``render`` and ``video``
- ``assert _default_backend is not None``: check that the platform in the YAML file is ``rocm``
- compare the JAX packages with the ROCm version: ``python -m pip list | grep -E '^jax|rocm'``
- an APU shares its memory with the CPU, lower ``runtime.mem_fraction`` if it runs out

Check the installation
----------------------

.. code-block:: bash

   python -c "import exo_skryer, emulators"

Documentation
-------------

.. code-block:: bash

   pixi run -e docs docs

The pages are written to ``docs/_build/html``.

Web app
-------

The app in ``web_interface/`` makes YAML files. It is also `online <https://exoskryer.streamlit.app/>`__.

.. code-block:: bash

   cd web_interface
   python -m pip install -r requirements.txt
   streamlit run app.py

Continue with :doc:`gettingstarted`.

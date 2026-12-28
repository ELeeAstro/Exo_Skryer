********
Samplers
********

The sampler is set with ``sampling.engine``, with its options in a block of the same name:

.. code-block:: yaml

   sampling:
     engine: nautilus
     nautilus:
       n_live: 1000

.. list-table::
   :header-rows: 1
   :widths: 18 42 20 20

   * - ``engine``
     - Method
     - Evidence
     - Gradients
   * - ``dynesty``
     - nested sampling
     - yes
     - no
   * - ``nautilus``
     - importance nested sampling with neural networks
     - yes
     - no
   * - ``pymultinest``
     - ellipsoidal nested sampling (MultiNest)
     - yes
     - no
   * - ``ultranest``
     - nested sampling
     - yes
     - no
   * - ``jaxns``
     - nested sampling in JAX
     - yes
     - no
   * - ``blackjax_ns``
     - nested slice sampling in JAX
     - yes
     - no
   * - ``nessai``
     - nested sampling with normalising flows
     - yes
     - no
   * - ``blackjax_smc``
     - persistent sampling (sequential Monte Carlo) in JAX
     - yes
     - no
   * - ``pocomc``
     - preconditioned Monte Carlo with normalising flows
     - yes
     - no
   * - ``nuts``
     - Hamiltonian Monte Carlo, with NumPyro or BlackJAX
     - no
     - yes

- The options of each sampler are listed in :doc:`yaml_configuration`.
- Not all priors are available for every sampler. ``uniform``, ``normal``, ``lognormal`` and ``delta`` work for all of
  them.
- Integrate the instrument offsets and the jitter ``c`` out of the likelihood with ``marginalise: true`` where possible.
  There are fewer parameters to sample, and the evidence is the same.
- ``batch_size`` sets how many models are calculated together, and so the memory and speed. It does not change the
  result.
- Compare two samplers, or two seeds, before using a small difference in evidence.

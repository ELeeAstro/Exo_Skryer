*********************
Mean molecular weight
*********************

The mean molecular weight :math:`\overline{\mu}` [g mol\ :sup:`-1`] is set with ``physics.vert_mu``, see
`~exo_skryer.vert_mu`.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - ``vert_mu``
     - Value
   * - ``dynamic``
     - from the VMRs in each layer, or from the chemistry scheme if it gives one
   * - ``constant``
     - parameter ``mu``
   * - ``auto``
     - ``constant`` if ``mu`` is a parameter, otherwise ``dynamic``
   * - ``file``
     - ``mu_amu`` column of ``profile.tp_file``

For ``dynamic``, with volume mixing ratio :math:`X_{i}` and molecular weight :math:`\mu_{i}`:

.. math::

   \overline{\mu} = \sum_{i} X_{i} \mu_{i}

.. code-block:: yaml

   physics:
     vert_mu: constant

   params:
     - { name: mu, dist: uniform, low: 2.0, high: 3.0, transform: logit, init: 2.3 }

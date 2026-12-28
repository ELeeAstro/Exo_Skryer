**************************
Correlated-k mixing: TRANS
**************************

The transmission of each species is averaged over g and then multiplied, for transmission spectra only:

.. math::

   \mathcal{T}_{i} = \prod_{s} \sum_{g} w_{g} \, e^{-\tau_{i, s, g}}

It assumes that the species are not correlated, as random overlap does, and does not mix the k-distributions.

.. code-block:: yaml

   opac:
     ck: True
     ck_mix: TRANS

*************************
Correlated-k mixing: PRAS
*************************

The k-distributions of the species are sampled at random, added and sorted again. The random numbers are fixed for each
layer and wavelength, so the spectrum is always the same for the same parameters.

It is available for ``transit_1d`` and the emission schemes.

.. code-block:: yaml

   opac:
     ck: True
     ck_mix: PRAS

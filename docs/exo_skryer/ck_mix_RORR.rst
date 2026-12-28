*************************
Correlated-k mixing: RORR
*************************

Random overlap with resorting and rebinning (Amundsen et al. 2017), the default.

Species are added one at a time. The :math:`n_g^2` pairs of the two k-distributions are sorted and averaged in the bins
of the quadrature, which conserves the mean opacity of the band.

.. code-block:: yaml

   opac:
     ck: True
     ck_mix: RORR

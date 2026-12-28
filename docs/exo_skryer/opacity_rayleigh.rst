*******************
Rayleigh scattering
*******************

.. code-block:: yaml

   physics:
     opac_ray: os     # os and ck are the same

   opac:
     ray:
       - {species: H2}
       - {species: He}

The cross sections are calculated on the model wavelengths, see :py:mod:`exo_skryer.registry_ray` for the species and
references. H2O is not available. Free electrons (``e-``) use the Thomson cross section.

Use ``null`` to leave out Rayleigh scattering.

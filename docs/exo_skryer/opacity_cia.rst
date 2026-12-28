**********************************
Collision-induced absorption (CIA)
**********************************

.. math::

   \kappa = \frac{n_{i} n_{j} \, \sigma_{ij}(\lambda, T)}{\rho}

with the CIA cross section :math:`\sigma_{ij}` [cm\ :sup:`5` molecule\ :sup:`-2`].

.. code-block:: yaml

   physics:
     opac_cia: os     # os and ck are the same

   opac:
     cia:
       - {species: H2-H2, path: ../../opac_data/cia/H2-H2_2011.zarr.zip}
       - {species: H2-He, path: ../../opac_data/cia/H2-He_2011.zarr.zip}

- The opacity is zero below the lowest temperature of the table and held at the edge above the highest.
- Pairs with atomic H need ``log_10_H_over_H2`` in the constant VMR schemes.
- H\ :sup:`-` is a special opacity, see :doc:`opacity_special`.

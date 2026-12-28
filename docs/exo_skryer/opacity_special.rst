*****************
Special opacities
*****************

Special opacities are continuum sources without a line, CIA or Rayleigh table. H\ :sup:`-` is the only one, with
bound-free and free-free absorption (John 1988).

.. code-block:: yaml

   physics:
     opac_special: on

   opac:
     special:
       - {species: H-, bf: true, ff: true}

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Process
     - Needs
   * - Bound-free
     - ``H-`` in the chemistry, ``log_10_f_H-`` for constant VMRs
   * - Free-free
     - ``H`` in the chemistry (``log_10_H_over_H2`` for constant VMRs), and ``log_10_ne_over_ntot``, or ``e-`` from a
       FastChem grid

H\ :sup:`-` needs its own entry in ``opac.special``, other entries give an error. ``bf`` is on and ``ff`` is off if not
given.

The bound-free opacity has no correction for stimulated emission.

*****************
Altitude profiles
*****************

The altitude of each level is from hydrostatic equilibrium, see `~exo_skryer.vert_alt`. The scheme is set with
``physics.vert_alt``.

Constant gravity
----------------

``hypsometric`` starts from the bottom of the grid:

.. math::

   \Delta z = \frac{k_{\rm b} T}{\overline{\mu} \, {\rm amu} \, g} \ln\left(\frac{p_{\rm lower}}{p_{\rm upper}}\right)

.. code-block:: yaml

   physics:
     vert_alt: hypsometric

   params:
     - { name: log_10_g, dist: uniform, low: 2.7, high: 3.3, transform: logit, init: 3.0 }

Variable gravity
----------------

With ``variable_g`` the gravity falls with radius :math:`r = R_{\rm p} + z`:

.. math::

   g(z) = g_{\rm ref} \left(\frac{R_{\rm p}}{R_{\rm p} + z}\right)^{2}

For constant temperature and mean molecular weight in each layer:

.. math::

   \frac{1}{r_{i+1}} = \frac{1}{r_{i}} - \frac{k_{\rm b} T_{i}}{\overline{\mu}_{i} \, {\rm amu} \, g_{\rm ref}
   R_{\rm p}^{2}} \ln\left(\frac{p_{i}}{p_{i+1}}\right)

``R_p`` and ``log_10_g`` are at the bottom of the grid.

.. code-block:: yaml

   physics:
     vert_alt: variable_g

   params:
     - { name: log_10_g, dist: uniform, low: 2.0, high: 5.0, transform: logit, init: 3.5 }
     - { name: R_p, dist: uniform, low: 0.8, high: 1.5, transform: logit, init: 1.0 }

Variable gravity with a reference pressure
------------------------------------------

``p_ref`` is the same, with ``R_p`` and ``log_10_g`` at the reference pressure ``log_10_p_ref`` [bar]. Levels below it
have a negative altitude. The reference pressure is limited to the pressure grid.

.. code-block:: yaml

   physics:
     vert_alt: p_ref

   params:
     - { name: log_10_g, dist: uniform, low: 2.0, high: 5.0, transform: logit, init: 3.5 }
     - { name: R_p, dist: uniform, low: 0.8, high: 1.5, transform: logit, init: 1.0 }
     - { name: log_10_p_ref, dist: delta, value: 0.0, transform: identity, init: 0.0 }

Planet mass
-----------

In 1D the gravity can be from the planet mass ``M_p`` [M\ :sub:`jup`]:

- ``M_p`` and ``R_p`` give the gravity, :math:`g = G M_{\rm p} / R_{\rm p}^{2}`
- ``M_p`` and ``log_10_g`` give the radius

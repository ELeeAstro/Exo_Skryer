"""Machine-learned emulators bundled with Exo Skryer, with their Exo Skryer interfaces.

Each subpackage is self-contained (pure JAX + NumPy) and ships its trained weights, so it works
on any backend without extra installs:

- :mod:`emulators.chemulator`: Chemulator, a neural-network emulator of FastChem
  equilibrium chemistry (used by ``physics.vert_chem: chemulator``).
"""

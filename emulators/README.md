Emulators bundled with Exo Skryer, each with its Exo Skryer interface. This directory is a
Python package (`emulators`), installed together with `exo_skryer`.

- `chemulator/`: Chemulator, a neural-network emulator of FastChem equilibrium chemistry
  (vendored inference code, trained weights, licence and provenance README), and
  `chem_chemulator.py`, the `physics.vert_chem: chemulator` kernel.
- `sync_chemulator.py`: compares the bundled Chemulator with an upstream checkout.

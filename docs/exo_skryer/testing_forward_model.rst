*************************
Testing the forward model
*************************

Calculate one spectrum before starting a retrieval, to check the opacity paths, units and parameter names. The folders
``experiments/forward_model_trans`` and ``experiments/forward_model_em`` have an example for transmission and emission:

.. code-block:: bash

   cd experiments/forward_model_trans
   python run_forward_model.py --config forward_config.yaml
   python plot_spectrum.py --spectrum forward_spectrum_highres.txt

- All parameters have ``dist: delta``, and there is no ``sampling`` block.
- ``--obs <file>`` also gives the spectrum in the bins of a data file.
- ``forward_config_profile.yaml`` uses T-p, VMR and cloud profiles from files, see ``profile`` in
  :doc:`yaml_configuration`.

To call the forward model from Python, see ``run_forward_model.py``. Set ``jax_enable_x64`` before making any arrays.

# Web app

A Streamlit app that makes the YAML file of a retrieval. It is also [online](https://exoskryer.streamlit.app/).

```
cd web_interface
pip install -r requirements.txt
streamlit run app.py
```

It opens at `http://localhost:8501`.

| Section | Content |
|---|---|
| Data | observed spectra, stellar spectrum, NASA-9 folder |
| Physics | geometry, T-p profile, chemistry, clouds, opacity sources |
| Chemistry Backend | options of the chemistry scheme |
| Opacity | line, Rayleigh, CIA and H- tables |
| Parameters | fixed and sampled parameters, offsets and error inflation |
| Sampling | sampler and its options |
| Runtime | CPU or GPU |
| Preview & Export | shows and downloads the YAML file |

Not available in the app: `transit_1_5d_map`, `transit_2d`, `transit_3d` and `emission_1_5d`, the `file` and `optics_grid` schemes, and the precision of the emission. Add these to the YAML file by hand, see the [documentation](../docs/exo_skryer/yaml_configuration.rst).

Run the forward model once before a retrieval, the app does not check the paths.

# DACE tools

Scripts to convert cross sections of the [DACE opacity database](https://dace.unige.ch/opacityDatabase/) into opacity tables for Exo Skryer.

| Script | Use |
|---|---|
| `Gen_os_table_R_zarr.py` | opacity sampling tables, input file `input_os.txt` |
| `Gen_ck_table_R_zarr.py` | correlated-k tables with 16 g-points, input file `input_ck.txt` |
| `convert_aux_to_zarr.py` | FastChem grids (`.npz`) and optics grids (`.h5`) to `.zarr.zip` |
| `rechunk_zarr_zip.py` | change the chunks of a table for faster reading |

```
python Gen_ck_table_R_zarr.py --input input_ck.txt
```

- The first 14 lines of the input file set the wavelength range [um], resolution and file names. The species follow, one per line, up to the first blank line. Lines with `#` are skipped.
- DACE files are in cm2 g-1, those of Fe and FeII in cm2 molecule-1. The tables are log10 of the cross section [cm2 molecule-1].
- Move the tables and the wavelength file to `opac_data/os/` or `opac_data/ck/`, and use the `.zarr.zip` files in the YAML file.

The format of the files and tables is in the [documentation](../../docs/exo_skryer/dace_tools.rst).

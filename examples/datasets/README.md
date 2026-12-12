# Input datasets of the examples

The example scripts in `examples/chaos_paper` and `examples/tests` read observational data
and syntheses from this folder. Only inputs live here. Simulation outputs are written to
the (ignored) `data/` folders next to each script.

**None of these datasets were produced by the authors of Svalinn.** They are published,
openly available data from the authors listed below. They are redistributed here, unchanged
or converted to another file format, only so that the examples can be reproduced. The MIT
license of this repository does **not** apply to them. Each dataset stays under the terms
of its original source. If you use any of these data, cite the original references
(listed [at the bottom](#references)), not this repository.

## Files

| File | Content | Original authors | Original source | Read with | Used by |
|---|---|---|---|---|---|
| `PADM2Mstar.mat` | PADM2M palaeomagnetic axial dipole moment model, 0–2 Ma (signed, normalized) | L. B. Ziegler, C. G. Constable, C. L. Johnson, L. Tauxe | [Ziegler et al. (2011)](https://doi.org/10.1111/j.1365-246X.2010.04905.x); model at [EarthRef ERDA 1138](https://earthref.org/ERDA/1138/) | `read_synthesis` | chaos_paper, tests 2 and 3 |
| `Sint2000.mat` | Sint-2000 virtual axial dipole moment stack, 0–2 Ma (signed, normalized) | J.-P. Valet, L. Meynadier, Y. Guyodo | [Valet et al. (2005)](https://doi.org/10.1038/nature03674) | `read_synthesis` | chaos_paper, tests 2 and 3 |
| `Ziegler2011_RPI.csv` | The 76 relative paleointensity (RPI) records used to build PADM2M | Compiled by L. B. Ziegler, C. G. Constable, C. L. Johnson, L. Tauxe from the original authors of each record | [Ziegler et al. (2011)](https://doi.org/10.1111/j.1365-246X.2010.04905.x); compilation at [EarthRef ERDA 1139](https://earthref.org/ERDA/1139/) | `read_rpi` | chaos_paper, test 3 |
| `GPTS_CK95.txt` | Geomagnetic polarity timescale CK95 (start and end of each normal chron, Ma) | S. C. Cande, D. V. Kent | [Cande and Kent (1995)](https://doi.org/10.1029/94JB03098) | `read_polarity` | chaos_paper, tests 1 and 3 |
| `GPTS_2012.txt` | Geomagnetic polarity timescale GPTS 2012, same format as `GPTS_CK95.txt` | J. G. Ogg | [Ogg (2012)](https://doi.org/10.1016/B978-0-444-59425-9.00005-6) | `read_polarity` | test 1 |
| `CK95-GPTS2012.csv` | Both timescales side by side; `GPTS_2012.txt` is extracted from it | S. C. Cande, D. V. Kent; J. G. Ogg | [Cande and Kent (1995)](https://doi.org/10.1029/94JB03098), [Ogg (2012)](https://doi.org/10.1016/B978-0-444-59425-9.00005-6) | — | — |
| `Albertietal-SI-data.xlsx` | ChRM inclination record from Maud Rise (Weddell Sea), 36–25 Ma | T. Alberti (data curator: F. Florindo) | [Zenodo, doi:10.5281/zenodo.8340034](https://doi.org/10.5281/zenodo.8340034), supplementary data of [Alberti et al. (2023)](https://doi.org/10.1029/2023GL105646) | `XLSX` | test 3 (`main_alberti.jl`) |
| `ThreeDL1.mat` | Axial dipole (g10) of a reversing 3D geodynamo simulation. **Not included** (see below) | N. Schaeffer, A. Fournier, T. Gastine | Described in [Gwirtz et al. (2020)](https://doi.org/10.1093/gji/ggaa542) | `MAT` | test 3 (optional) |

Two scripts document how the converted files were produced:

| Script | What it does |
|---|---|
| `convert_rpi.py` | Produces `Ziegler2011_RPI.csv` from a Python pickle of the 76 records |
| `convert_GPTS2012.jl` | Produces `GPTS_2012.txt` from `CK95-GPTS2012.csv` |

## Details and licenses

- **PADM2M** (`PADM2Mstar.mat`). A processed version (labelled PADM2M*) of the PADM2M model
  of Ziegler et al. (2011): 2000 values at 1 kyr spacing over 0–2 Ma (`t` in kyr, `d` the
  dipole moment), signed by polarity (negative during reverse chrons) and normalized to a
  dimensionless scale. It is stored as a MATLAB file. The original model is distributed by the authors
  through the EarthRef Digital Archive, [ERDA 1138](https://earthref.org/ERDA/1138/)
  ("PADM2M model"). Materials on EarthRef are licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) unless otherwise noted
  ([EarthRef disclaimer](https://earthref.org/information/disclaimer.htm)).
  The MATLAB file was prepared by Kyle Gwirtz and is the same version of PADM2M used in
  Gwirtz et al. (2020). It is redistributed here with his permission.
- **Sint-2000** (`Sint2000.mat`). A processed version of the Sint-2000 stack of Valet et
  al. (2005), in the same format as `PADM2Mstar.mat`: 2000 values at 1 kyr spacing over
  0–2 Ma, signed by polarity and normalized to a dimensionless scale. It is stored as a
  MATLAB file. The file was prepared by Kyle Gwirtz and is the same version of Sint-2000
  used in Gwirtz et al. (2020). It is redistributed here with his permission.
- **RPI records** (`Ziegler2011_RPI.csv`). The 76 sedimentary RPI records used to build
  PADM2M. Each record is the work of its original authors, cited in Ziegler et al. (2011).
  The compilation is distributed by Ziegler et al. through the EarthRef Digital Archive,
  [ERDA 1139](https://earthref.org/ERDA/1139/) ("PADM2M database"), under the EarthRef
  terms above (CC BY 4.0). The CSV was converted with `convert_rpi.py` from a Python pickle
  of these 76 records prepared by Kyle Gwirtz, who agreed to its redistribution here. For
  each record the pickle holds its file name, the scale factor that converts RPI to VADM,
  whether the age model was adjusted, and the columns latitude, longitude, age, RPI and
  mean RPI.
- **CK95 and GPTS 2012** (`GPTS_CK95.txt`, `GPTS_2012.txt`, `CK95-GPTS2012.csv`). Chron
  boundary ages copied by hand from the published tables of Cande and Kent (1995) and Ogg
  (2012). The values are those of the papers; no other processing was applied.
  `GPTS_CK95.txt` and `GPTS_2012.txt` contain the same values in the tab-separated format
  read by `read_polarity`.
- **Alberti (2023)** (`Albertietal-SI-data.xlsx`). The supplementary data of Alberti et al.
  (2023), redistributed unchanged from
  [Zenodo record 8340034](https://doi.org/10.5281/zenodo.8340034) under its
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license.
- **ThreeDL1** (`ThreeDL1.mat`). The dipole component of the reversing numerical 3D
  geodynamo simulation described in Gwirtz et al. (2020). The simulation was produced by
  N. Schaeffer (ISTerre, CNRS, Université Grenoble Alpes), A. Fournier and T. Gastine
  (Université de Paris, Institut de Physique du Globe de Paris). It is **not
  redistributed** here and is ignored by git. `examples/tests/3_ordinal_pattern/main.jl`
  skips it when the file is missing.

## Notes

When these files are read, `read_rpi` skips one record (`21-pc02`) because it has negative
RPI values, and `read_polarity` drops 6 rows of `GPTS_CK95.txt` with missing or
non-numeric values. Both warnings are expected.

## References

- Alberti, T. (2023). Supplementary Data for "Unveiling Geomagnetic Reversals: Insights
  from Tipping Points Theory" (v1) [Data set]. Zenodo.
  doi:[10.5281/zenodo.8340034](https://doi.org/10.5281/zenodo.8340034)
- Alberti, T., Florindo, F., De Michelis, P. and Consolini, G. (2023). Unveiling
  geomagnetic reversals: insights from tipping points theory. *Geophysical Research
  Letters*, 50(20). doi:[10.1029/2023GL105646](https://doi.org/10.1029/2023GL105646)
- Cande, S. C. and Kent, D. V. (1995). Revised calibration of the geomagnetic polarity
  timescale for the Late Cretaceous and Cenozoic. *Journal of Geophysical Research: Solid
  Earth*, 100(B4), 6093–6095.
  doi:[10.1029/94JB03098](https://doi.org/10.1029/94JB03098)
- Gwirtz, K., Morzfeld, M., Fournier, A. and Hulot, G. (2020). Can one use Earth's
  magnetic axial dipole field intensity to predict reversals? *Geophysical Journal
  International*, 225(1), 277–297.
  doi:[10.1093/gji/ggaa542](https://doi.org/10.1093/gji/ggaa542)
- Ogg, J. G. (2012). Geomagnetic polarity time scale. In Gradstein, F. M., Ogg, J. G.,
  Schmitz, M. D. and Ogg, G. M. (eds.), *The Geologic Time Scale 2012*, Elsevier, 85–113.
  doi:[10.1016/B978-0-444-59425-9.00005-6](https://doi.org/10.1016/B978-0-444-59425-9.00005-6)
- Valet, J.-P., Meynadier, L. and Guyodo, Y. (2005). Geomagnetic dipole strength and
  reversal rate over the past two million years. *Nature*, 435, 802–805.
  doi:[10.1038/nature03674](https://doi.org/10.1038/nature03674)
- Ziegler, L. B., Constable, C. G., Johnson, C. L. and Tauxe, L. (2011). PADM2M: a
  penalized maximum likelihood model of the 0–2 Ma palaeomagnetic axial dipole moment.
  *Geophysical Journal International*, 184(3), 1069–1089.
  doi:[10.1111/j.1365-246X.2010.04905.x](https://doi.org/10.1111/j.1365-246X.2010.04905.x)
- EarthRef Digital Archive: [ERDA 1138](https://earthref.org/ERDA/1138/) (PADM2M model)
  and [ERDA 1139](https://earthref.org/ERDA/1139/) (PADM2M database), contributed by
  L. B. Ziegler.

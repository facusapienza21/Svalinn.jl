# Input datasets of the examples

Observational data and syntheses read by the example scripts (`examples/chaos_paper` and
`examples/tests`). Only inputs live here; simulation outputs are written to the (ignored)
`data/` folders next to each script. Please cite the original sources below when using
these data.

| File | Content | Read with | Used by |
|---|---|---|---|
| `PADM2Mstar.mat` | PADM2M axial dipole moment synthesis, 0–2 Ma (labelled PADM2M*) | `read_synthesis` | chaos_paper, tests 2 and 3 |
| `Sint2000.mat` | Sint-2000 virtual axial dipole moment stack, 0–2 Ma | `read_synthesis` | chaos_paper, tests 2 and 3 |
| `Ziegler2011_RPI.csv` | The 76 relative paleointensity (RPI) records used to build PADM2M | `read_rpi` | chaos_paper, test 3 |
| `GPTS_CK95.txt` | Geomagnetic polarity timescale CK95 (start and end of each normal chron, in Ma) | `read_polarity` | chaos_paper, tests 1 and 3 |
| `GPTS_2012.txt` | Geomagnetic polarity timescale GPTS 2012, same format as `GPTS_CK95.txt` | `read_polarity` | test 1 |
| `CK95-GPTS2012.csv` | Table with both timescales, from which `GPTS_2012.txt` is extracted | — | — |
| `Albertietal-SI-data.xlsx` | Supplementary data of Alberti (2023), Maud Rise record | `XLSX` | test 3 (`main_alberti.jl`) |
| `ThreeDL1.mat` | 3D geodynamo simulation (g10). **Not tracked in git** (93 MB); scripts skip it when missing | `MAT` | test 3 |
| `convert_rpi.py` | Produces `Ziegler2011_RPI.csv` from the original Python pickle | — | — |
| `convert_GPTS2012.jl` | Produces `GPTS_2012.txt` from `CK95-GPTS2012.csv` | — | — |

## Sources

- **PADM2M**: Ziegler, L. B., Constable, C. G., Johnson, C. L. and Tauxe, L. (2011).
  PADM2M: a penalized maximum likelihood model of the 0–2 Ma palaeomagnetic axial dipole
  moment. *Geophysical Journal International*, 184(3), 1069–1089.
  doi:[10.1111/j.1365-246X.2010.04905.x](https://doi.org/10.1111/j.1365-246X.2010.04905.x)
  <!-- TODO: where PADM2Mstar.mat was obtained, and what the "star" version is -->
- **Sint-2000**: Valet, J.-P., Meynadier, L. and Guyodo, Y. (2005). Geomagnetic dipole
  strength and reversal rate over the past two million years. *Nature*, 435, 802–805.
  doi:[10.1038/nature03674](https://doi.org/10.1038/nature03674)
  <!-- TODO: where Sint2000.mat was obtained -->
- **RPI records**: the records compiled by Ziegler et al. (2011), available from the
  EarthRef Digital Archive, [ERDA 1139](https://earthref.org/ERDA/1139/). The CSV was
  produced from a Python pickle of the 76 records used in that study (each with its file
  name, the scale factor to convert RPI to VADM, whether the age model was adjusted, and
  columns latitude, longitude, age, RPI and mean RPI), prepared by Kyle
  <!-- TODO: full name -->, and converted with `convert_rpi.py`.
- **CK95**: Cande, S. C. and Kent, D. V. (1995). Revised calibration of the geomagnetic
  polarity timescale for the Late Cretaceous and Cenozoic. *Journal of Geophysical
  Research*, 100(B4), 6093–6095.
  doi:[10.1029/94JB03098](https://doi.org/10.1029/94JB03098)
- **GPTS 2012**: Ogg, J. G. (2012). Geomagnetic polarity time scale. In Gradstein, F. M.,
  Ogg, J. G., Schmitz, M. D. and Ogg, G. M. (eds.), *The Geologic Time Scale 2012*,
  Elsevier, 85–113.
  <!-- TODO: source of CK95-GPTS2012.csv -->
- **Alberti (2023)**: Alberti, T. (2023). Supplementary Data for "Unveiling Geomagnetic
  Reversals: Insights from Tipping Points Theory" (v1) [Data set]. Zenodo.
  doi:[10.5281/zenodo.8340034](https://doi.org/10.5281/zenodo.8340034).
  Redistributed here unchanged under its [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license.
- **ThreeDL1**: <!-- TODO: reference of the 3D geodynamo simulation and where to obtain
  ThreeDL1.mat -->

## Notes

When these files are read, `read_rpi` skips one record (`21-pc02`) because it has negative
RPI values, and `read_polarity` drops 6 rows of `GPTS_CK95.txt` with missing or
non-numeric values. Both warnings are expected.

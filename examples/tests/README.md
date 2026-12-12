# Correlation time of the geodynamo noise: three tests

Scripts that reproduce the results and figures of

> F. Sapienza, F. Valdez, P. Groisman and K. Gwirtz, *Memory as the Price of Reduction:
> Correlations in Stochastic Models of the Geodynamo*.

Each test compares the Davis and Buffett (2021) SDE (`:Davis2021`) with paleomagnetic data
over a grid of noise correlation times θ. For every θ the noise amplitude σ is calibrated
so that the model's mean chron length is the same.

| Manuscript | Script | Output |
|---|---|---|
| (θ, σ) calibration used by all tests | `calibrate_sigma_theta.jl` | `data/sigma_calibration.txt`, `figures/sigma_calibration.pdf` |
| Test No1: clustering of chrons (Figure 2) | `1_chron_length/main_run.jl`, then `1_chron_length/main_plot.jl` | `1_chron_length/figures/test1_figure.pdf` |
| Test No2: asymmetry around a reversal (Figure 3) | `2_asymmetry/main.jl` | `2_asymmetry/figures/test2_figure.pdf` |
| Test No3: ordinal patterns (Figure 4, `fig:ordinal-pattern`) | `3_ordinal_pattern/main.jl` | `3_ordinal_pattern/figures/test3_figure.pdf` |

The panel letters, legends and layout of the published figures were finished by hand. The
data in them is what these scripts produce.

## Environment

All scripts use the environment in `examples/` (`Project.toml` + `Manifest.toml`, Julia
1.10). The Manifest pins Svalinn (this repository, `path = ".."`) and two forks that
contain the majorization code used in Test No3. Neither fork is released:

- ComplexityMeasures.jl:
  [facusapienza21/ComplexityMeasures.jl](https://github.com/facusapienza21/ComplexityMeasures.jl)
  at commit `ef2ffe0` (branch `majorization`)
- StatsOrdinalPatterns.jl:
  [facusapienza21/StatsOrdinalPatterns.jl](https://github.com/facusapienza21/StatsOrdinalPatterns.jl)
  at tag `chaos-paper-v1`

From the root of the repository:

```bash
julia +1.10 --project=examples -e 'using Pkg; Pkg.instantiate()'
```

## Running

Run the steps in this order, from the root of the repository. The θ loops are
multithreaded, so start Julia with `-t auto`:

```bash
julia -t auto --project=examples examples/tests/calibrate_sigma_theta.jl        # optional, see below
julia -t auto --project=examples examples/tests/1_chron_length/main_run.jl
julia -t auto --project=examples examples/tests/1_chron_length/main_plot.jl
julia -t auto --project=examples examples/tests/2_asymmetry/main.jl
julia -t auto --project=examples examples/tests/3_ordinal_pattern/main.jl
```

Each step takes a few minutes on a laptop: about 3 min for the calibration, 1 min for
Test No1, 1 min for Test No2 and 2–3 min for Test No3, with 5 threads. Every random
stream is seeded per θ, so the results don't depend on the number of threads.

- **Calibration.** `data/sigma_calibration.txt` is committed, so this step can be skipped.
  Rerunning it regenerates the same table byte for byte.
- **Caches.** `main_run.jl` always reruns its simulations. Tests No2 and No3 cache their
  per-θ results under `data/` together with a stamp of the parameters, and recompute a θ
  only when the stamp changes. The stamp doesn't include the version of Svalinn or of
  its dependencies. To recompute from scratch, delete the `data/` folder of the test or
  set `recompute = true` at the top of the script. Generated `data/` and `figures/` are
  not tracked by git.
- **ThreeDL1.** Panel c of Test No3 shows the dipole of the 3D geodynamo simulation
  ThreeDL1, which we are not able to redistribute. If `examples/datasets/ThreeDL1.mat` is
  missing, the script prints a warning and leaves that point out of the plot. Nothing
  else changes.

Input data is in `examples/datasets/` (see its README for sources and licenses).

## Other scripts

- `ExploreDavis2021.jl`: sample trajectories of the model for a few calibrated θ.
- `3_ordinal_pattern/main_alberti.jl`: Test No3 on the Alberti et al. (2023) Maud Rise
  record. This is exploratory and not part of the manuscript.
- `other_models/`: the calibration and the three tests repeated for other double-well
  drifts (generalized logistic with p ∈ {0.5, 1.5, 3}, quartic) and for the Pétrélis et
  al. (2009) model. These support the robustness statement in the Discussion. They are
  copies of the scripts above and are not maintained as part of the reproducible set.
- `compare_current_solver_statistics.jl`: development check of an earlier solver.
  It is kept for the record and is not needed for the results.

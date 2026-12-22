# Particle filter on synthetic data

These scripts check the particle filter on a synthetic DB21 record: the maximum of the likelihood of the rate $\gamma$ and the position $\bar{X}$ of the wells should be close to the true parameters.
The tutorial "Particle filter on synthetic data" in the documentation explains them step by step.

| Script | Content |
|---|---|
| `setup.jl` | True parameters, synthetic record, and the model as a function of $(\gamma, \bar{X})$ (included by the other two scripts) |
| `diagnostics.jl` | One run of the filter at the truth, and the spread of $\log \hat{Z}$ over seeds for several numbers of particles |
| `likelihood_grid.jl` | $\log \hat{Z}$ on a 30 × 30 grid of $(\gamma, \bar{X})$ |

They save two figures in `figures/` and the grid values in `data/`:

| Output | Content |
|---|---|
| `figures/figure_filter_diagnostics.pdf` | Record, filtering mean and truth; effective sample size (ESS) and reversals; zoom around the minimum ESS |
| `figures/figure_likelihood_gamma_xbar.pdf` | Heatmap of $\log \hat{Z} - \max \log \hat{Z}$ over $(\gamma, \bar{X})$, with the grid maximum and the truth |
| `data/loglik_grid.txt` | $\gamma$, $\bar{X}$ and $\log \hat{Z}$ at each grid point |

## Running

From the root of the repository, install the environment once and run the scripts with threads:

```bash
julia --project=examples/filtering -e 'using Pkg; Pkg.develop(path = "."); Pkg.instantiate()'
julia -t 10 --project=examples/filtering examples/filtering/diagnostics.jl
julia -t 10 --project=examples/filtering examples/filtering/likelihood_grid.jl
```

The first command adds this checkout of Svalinn to the environment.
With 10 threads, `likelihood_grid.jl` runs in about 5 minutes.
Every run is seeded, so the outputs are the same at every run, whatever the number of threads.

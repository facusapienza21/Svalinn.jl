# Particle filter on synthetic data

`particle_filter.jl` checks the particle filter on a synthetic DB21 record: the maximum of the likelihood of the rate $\gamma$ and the position $\bar{X}$ of the wells should be close to the true parameters.
It runs the filter at the truth, measures the spread of $\log \hat{Z}$ over seeds, and computes $\log \hat{Z}$ on a 30 × 30 grid of $(\gamma, \bar{X})$.

The script is also the tutorial "Particle filter on synthetic data" of the documentation: `docs/make.jl` turns it into a page with [Literate.jl](https://github.com/fredrikekre/Literate.jl) and runs its code, with a smaller grid (15 × 15, $N = 500$).
Text lines start with `# `; lines that end with `#src` (saving the outputs) run only in the script.

It saves two figures in `figures/` and the grid values in `data/`:

| Output | Content |
|---|---|
| `figures/figure_filter_diagnostics.pdf` | Record, filtering mean and truth; effective sample size (ESS) and reversals; zoom around the minimum ESS |
| `figures/figure_likelihood_gamma_xbar.pdf` | Heatmap of $\log \hat{Z} - \max \log \hat{Z}$ over $(\gamma, \bar{X})$, with the grid maximum and the truth |
| `data/loglik_grid.txt` | $\gamma$, $\bar{X}$ and $\log \hat{Z}$ at each grid point |

## Running

From the root of the repository, install the environment once and run the script with threads:

```bash
julia --project=examples/filtering -e 'using Pkg; Pkg.develop(path = "."); Pkg.instantiate()'
julia -t 10 --project=examples/filtering examples/filtering/particle_filter.jl
```

The first command adds this checkout of Svalinn to the environment.
Every run is seeded, so the outputs are the same at every run, whatever the number of threads.

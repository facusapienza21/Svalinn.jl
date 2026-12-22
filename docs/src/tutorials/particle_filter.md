# Particle filter on synthetic data

This tutorial checks the particle filter on a synthetic DB21 record [Davis_Buffett_2021](@cite).
It simulates a record at known parameters, runs the filter at the truth, and computes the likelihood surface of two free parameters, the rate ``\gamma`` and the position ``\bar{X}`` of the wells.
The maximum of the likelihood should be close to the true parameters.

The scripts are in [`examples/filtering/`](https://github.com/facusapienza21/Svalinn.jl/tree/main/examples/filtering):

- [`setup.jl`](https://github.com/facusapienza21/Svalinn.jl/blob/main/examples/filtering/setup.jl): true parameters, synthetic record, and the model as a function of ``(\gamma, \bar{X})``;
- [`diagnostics.jl`](https://github.com/facusapienza21/Svalinn.jl/blob/main/examples/filtering/diagnostics.jl): one run of the filter at the truth, and the spread of ``\log \hat{Z}`` over seeds;
- [`likelihood_grid.jl`](https://github.com/facusapienza21/Svalinn.jl/blob/main/examples/filtering/likelihood_grid.jl): ``\log \hat{Z}`` on a grid of ``(\gamma, \bar{X})``.

## Running the scripts

The example has its own environment.
From the root of the repository, install it once and run the scripts with threads:

```bash
julia --project=examples/filtering -e 'using Pkg; Pkg.develop(path = "."); Pkg.instantiate()'
julia -t 10 --project=examples/filtering examples/filtering/diagnostics.jl
julia -t 10 --project=examples/filtering examples/filtering/likelihood_grid.jl
```

`-t 10` runs 10 threads: one seed per thread in `diagnostics.jl`, one grid point per thread in `likelihood_grid.jl`.
With 10 threads, `likelihood_grid.jl` runs in about 5 minutes.
The figures are saved in `examples/filtering/figures/` and the grid values in `examples/filtering/data/loglik_grid.txt`.

## Model and synthetic record

The hidden state follows DB21, in the notation of [sapienza2026memory](@citet):

```math
dX_t = -\gamma\, \frac{X_t}{\bar{X}} \left(|X_t| - \bar{X}\right) dt + g\, \eta_t\, dt,
```

with ``\eta_t`` an Ornstein–Uhlenbeck process of level ``\sigma`` and correlation time ``\theta``.
The record is the state divided by a known calibration ``c``, plus Gaussian noise:

```math
y_k = X_{t_k} / c + \varepsilon_k, \qquad \varepsilon_k \sim \mathcal{N}(0, \sigma_{\mathrm{obs}}^2).
```

The true parameters are the DB21 defaults:

| Parameter | Value |
|:-- |:-- |
| ``\gamma`` | ``100\ \mathrm{Myr}^{-1}`` (relaxation time 10 kyr) |
| ``\bar{X}`` | ``5.23 \times 10^{22}\ \mathrm{A\,m^2}`` |
| ``g`` | ``\sqrt{6.8 \times 10^{46}}`` |
| ``\theta`` | ``0.5\ \mathrm{kyr}`` |
| ``\sigma^2`` | ``1/(2\theta)`` |
| ``c`` | ``5.23 \times 10^{22}\ \mathrm{A\,m^2}`` |
| ``\sigma_{\mathrm{obs}}`` | ``0.05`` |

The calibration ``c`` is fixed and known, so ``\bar{X}`` is identifiable (see [Observation models](../observation_models.md)).
In `setup.jl`, the noise and the observation model are fixed, and the drift depends on the two free parameters:

```julia
using Svalinn
using Distributions: Normal
using Random

const noise = OUNoise(g_true, σ²_true, θ_true)                         # fixed g, σ², θ
const obs   = AdditiveObservation{1}(Base.Fix2(/, c_obs), Normal(0.0, σ_obs))

build_model(γ, X̄) = StateSpaceModel(LogisticDoubleWell(γ, X̄), noise, obs)
```

`synthetic_data()` simulates DB21 at the true parameters from ``-2.5`` to ``0`` Myr with `simulate_colored_sde`, drops the first 0.5 Myr, and observes the state every 1 kyr with `sample_obs`:

```julia
rng = Xoshiro(seed_data)
ds  = simulate_colored_sde(LogisticDoubleWell(γ_true, X̄_true), noise;
                           tspan = (-2.5, 0.0), saveat = 1e-3, rng = rng,
                           detect_reversals = true, h0 = 0.5)
```

The record has ``T = 2001`` observations over 2 Myr, with 8 reversals.

## Filter at the truth

`diagnostics.jl` runs the filter at the true parameters, with ``N = 1000`` particles and the default burn-in (200 kyr):

```julia
data  = synthetic_data()
model = build_model(γ_true, X̄_true)
r     = particle_filter(model, data.y, data.t; N = 1000, rng = Xoshiro(11))
```

`r.X_mean` and `r.X_std` are the filtering mean and standard deviation of the state, and `r.ess` the ESS at each observation (see [Particle filter](../particle_filter.md)).
The root-mean-square error of the filtering mean is ``0.046`` in units of ``X/c``, close to ``\sigma_{\mathrm{obs}} = 0.05``.
The mean ESS is ``0.37\,N``.
The ESS collapses come from large noise kicks, not from reversals: 9% of the steps with ``\mathrm{ESS} < 0.05\,N`` are within 5 kyr of a reversal, against 4% of all steps.

The script then runs the filter with 20 seeds for each ``N``, in parallel:

| ``N`` | mean ``\log \hat{Z}`` | sd ``\log \hat{Z}`` | time per run (s) |
|--:|--:|--:|--:|
| 250 | 1187.9 | 5.5 | 0.2 |
| 500 | 1197.4 | 4.0 | 0.4 |
| 1000 | 1203.1 | 3.1 | 0.8 |
| 2000 | 1206.9 | 1.8 | 1.7 |

The mean of ``\log \hat{Z}`` increases with ``N`` because ``\log \hat{Z}`` is biased low by about half its variance.

`figure_filter_diagnostics.pdf` shows the record, the filtering mean and the truth, and the ESS against the reversals, over the full record and around the minimum of the ESS.

## Likelihood surface

`likelihood_grid.jl` computes ``\log \hat{Z}`` on a ``30 \times 30`` grid, ``\gamma \in [20, 180]\ \mathrm{Myr}^{-1}`` and ``\bar{X} \in [3.0, 7.5] \times 10^{22}\ \mathrm{A\,m^2}``, with ``N = 2000`` particles:

```julia
loglik(γ, X̄, seed) = particle_filter(build_model(γ, X̄), data.y, data.t; N = 2000,
                                     dt = 1e-4, rng = Xoshiro(seed)).log_Z

Threads.@threads :dynamic for I in vec(collect(CartesianIndices(L)))
    L[I] = loglik(γs[I[1]], X̄s[I[2]], seed_pf)
end
```

- Every grid point uses the same seed (common random numbers), so the differences of ``\log \hat{Z}`` between grid points have less Monte Carlo noise than the values.
- The sub-step `dt` is fixed: the default depends on ``\gamma``, and a different number of sub-steps would change the random stream.

The maximum of the grid is at ``\gamma = 119.3\ \mathrm{Myr}^{-1}`` and ``\bar{X} = 1.019\, \bar{X}_{\mathrm{true}}``.
The truth should lie in the asymptotic 95% confidence region, ``2(\ell_{\max} - \ell) \le 5.99`` (``\chi^2`` with 2 degrees of freedom), where ``\ell = \log \hat{Z}``.
With the grid seed, ``2(\ell_{\max} - \ell_{\mathrm{true}}) = 9.2``.
This value is biased upward: the grid maximum is the largest of 900 noisy estimates.
The script compares the grid maximum and the truth again with 10 new seeds, the same seed at both points: ``2(\ell_{\max} - \ell_{\mathrm{true}}) = 2.7 \pm 1.8`` (standard error), and the truth is inside the 95% region.

`figure_likelihood_gamma_xbar.pdf` shows ``\log \hat{Z} - \max \log \hat{Z}`` as a heatmap, with the grid maximum and the truth.

!!! warning "Burn-in"

    With no burn-in, the particles start at ``\pm \bar{X}`` for each ``\bar{X}`` of the grid.
    This prior favors some parameters over others, and in this example it moved the truth outside the 95% region.
    The default burn-in removes this effect.

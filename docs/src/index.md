# Svalinn.jl documentation

`Svalinn.jl` is a Julia package for data assimilation and physics-informed machine learning modeling of the geomagnetic dipole.
Our models are based on stochastic and dynamical models of geomagnetic polarity reversals that are compared against the paleomagnetic record.
It simulates axial-dipole models, detects reversals and chrons in their trajectories, and compares them with observed polarity timescales and paleointensity records through statistical tests.
It also computes the likelihood of a record under a stochastic model with a particle filter.

## Quick install

`Svalinn.jl` is not registered.
Install it from GitHub:

```julia
julia> using Pkg

julia> Pkg.add(url = "https://github.com/facusapienza21/Svalinn.jl")
```

!!! info

    `Svalinn.jl` requires Julia v1.10 or later, the version used in continuous integration (CI).

## Documentation overview

The documentation, which you can navigate through the left-hand-side panel, is structured in the following way:

  - *Tutorials*: worked examples, each with its script in `examples/`.
      + *Quick start*: read the paleomagnetic data and simulate the models of the package.
      + *Inference on synthetic data*: likelihood of two DB21 parameters on a synthetic record, estimated with a particle filter.
  - *How to use Svalinn*: one page per part of the package, with the docstrings of its types and functions, internal ones included.
      + *Data*: paleointensity types, dataset containers, and readers for polarity timescales, syntheses and relative paleointensity records.
      + *Models*: the drift interface and the geodynamo models behind `simulate(; model = ...)`.
      + *Noise models*: colored (Ornstein–Uhlenbeck) and white noise, with their interpretation.
      + *SDE solver*: the splitting integrator for a scalar SDE, shared with the particle filter.
      + *Reversals and chrons*: reversal detection during integration and conversion to chron sequences.
      + *Statistics*: the ``H`` statistic and the Kolmogorov–Smirnov (KS) tests on chrons.
      + *Observation models*: the law of a record given the state of the model.
      + *Particle filter*: state-space models and the marginal likelihood of a record.
      + *API*: every docstring of the package on a single page.

!!! note "Units"
    
    Times in the code are in Ma (Myr), with the past at negative times.
    The papers give correlation times in kyr: `θ = 0.5e-3` in the code is 0.5 kyr.

## Papers using `Svalinn.jl`

  - F. Sapienza, F. Valdez, P. Groisman and K. Gwirtz, *Memory as the Price of Reduction: Correlations in Stochastic Models of the Geodynamo*, [arXiv:2612.19872](https://arxiv.org/abs/2612.19872) (2026).
    Figures 2–4, with the scripts in `examples/tests/`.
  - F. Sapienza, *Noise Effects on Ordinal Pattern Statistics via Majorization*, [arXiv:2608.22463](https://arxiv.org/abs/2608.22463) (2026).
    Figure 6, with the scripts in `examples/chaos_paper/`.

## Developers

`Svalinn.jl` is developed by [Facundo Sapienza](https://facusapienza.org/) (*Université Grenoble Alpes, IGE*).

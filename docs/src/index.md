# Svalinn.jl documentation

`Svalinn.jl` is a Julia package to test stochastic and dynamical models of geomagnetic polarity reversals against the paleomagnetic record.
It simulates axial-dipole models, detects reversals and chrons in their trajectories, and compares them with observed polarity timescales and paleointensity records through statistical tests.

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

  - *How to use Svalinn*: one page per part of the package, with the docstrings of its types and functions, internal ones included.
      + *Data*: paleointensity types, dataset containers, and readers for polarity timescales, syntheses and relative paleointensity records.
      + *Models*: the drift interface and the geodynamo models behind `simulate(; model = ...)`.
      + *SDE solver*: the integrator for a scalar SDE with colored (Ornstein–Uhlenbeck) or white noise.
      + *Reversals and chrons*: reversal detection during integration and conversion to chron sequences.
      + *Statistics*: the ``H`` statistic and the Kolmogorov–Smirnov (KS) tests on chrons.
      + *API*: every docstring of the package on a single page.

!!! note "Units"
    
    Times in the code are in Ma (Myr), with the past at negative times.
    The papers give correlation times in kyr: `θ = 0.5e-3` in the code is 0.5 kyr.

## Models

| Symbol | Model |
|:-- |:-- |
| `:Davis2021` | Bistable dipole driven by colored (Ornstein–Uhlenbeck) noise of correlation time `θ` (Davis & Buffett, 2021); `θ = 0` gives the white-noise limit |
| `:DW` | Stochastic double well with white noise (Buffett, Ziegler & Constable, 2013) |
| `:P09` | Stochastic phase model (Pétrélis et al., 2009) |
| `:G12` | Three-component deterministic geodynamo model (Gissinger, 2012) |

## Papers using `Svalinn.jl`

  - F. Sapienza, F. Valdez, P. Groisman and K. Gwirtz, *Memory as the Price of Reduction: Correlations in Stochastic Models of the Geodynamo*.
    Figures 2–4, with the scripts in `examples/tests/`.
  - F. Sapienza, *Noise Effects on Ordinal Pattern Statistics via Majorization*, [arXiv:2608.22463](https://arxiv.org/abs/2608.22463) (2026).
    Figure 6, with the scripts in `examples/chaos_paper/`.

## Developers

`Svalinn.jl` is developed by [Facundo Sapienza](https://facusapienza.org/) (*Université Grenoble Alpes, IGE*).

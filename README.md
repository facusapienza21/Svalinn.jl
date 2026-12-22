<p align="center">
  <img src="docs/src/assets/logo_name.svg" alt="Svalinn.jl" width="250">
</p>

[![Build Status](https://github.com/facusapienza21/Svalinn.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/facusapienza21/Svalinn.jl/actions/workflows/CI.yml?query=branch%3Amain)

Svalinn is a Julia package for testing stochastic and dynamical models of geomagnetic polarity reversals against the paleomagnetic record.
It simulates axial-dipole models, detects reversals and chrons in their trajectories, and compares them with observed polarity timescales and paleointensity records through statistical tests.

## What's in the package

- **Models** (`simulate(; model = ...)`):
  - `:Davis2021`: bistable dipole driven by colored (Ornstein–Uhlenbeck) noise with
    correlation time `θ`, after Davis & Buffett (2021). Integrated with an exact OU
    update (Gillespie, 1996) and a Strang splitting of the drift, so the step size does
    not depend on `θ`; `θ = 0` gives the white-noise limit.
  - `:DW`: stochastic double-well model (Morzfeld & Buffett, 2019).
  - `:P09`: stochastic phase model (Pétrélis et al., 2009).
  - `:G12`: three-component deterministic geodynamo model (Gissinger, 2012).
- **Data**: readers for polarity timescales (e.g. CK95, GPTS 2012), paleointensity
  syntheses (PADM2M, Sint-2000) and relative paleointensity records.
- **Reversals and chrons**: reversal detection during integration (zero crossing or
  hysteresis with threshold `h0`), and conversion to chron sequences.
- **Statistics**: the `H` statistic and Poisson/KS tests for clustering of chrons.

## Paper figures

- [`examples/chaos_paper/`](examples/chaos_paper): Figure 6 of F. Sapienza, *Noise Effects
  on Ordinal Pattern Statistics via Majorization*,
  [arXiv:2608.22463](https://arxiv.org/abs/2608.22463) (2026), with its pinned environment
  and data. See the README in that folder.
- [`examples/tests/`](examples/tests): Figures 2–4 of F. Sapienza, F. Valdez, P. Groisman
  and K. Gwirtz, *Memory as the Price of Reduction: Correlations in Stochastic Models of
  the Geodynamo*, [arXiv:2612.19872](https://arxiv.org/abs/2612.19872) (2026), with the
  (θ, σ) calibration and the three tests. See the README in that folder.

The input datasets of the examples are published data from other authors, redistributed
in [`examples/datasets/`](examples/datasets) with their sources, licenses and references.
Please cite the original sources when using them.

# Observation models

An observation model is the law ``g(y \mid x)`` of an observation ``y`` given the state ``x`` of the model.
It links a hidden state, simulated by a drift and a noise model, to a record, and enters the likelihood computed by the [Particle filter](particle_filter.md).

Observation models are subtypes of `AbstractObservationModel{D,P}`:

- ``D`` is the dimension of the state ``x``, the same as for the drift and the noise.
- ``P`` is the dimension of the observation ``y``, which can differ from ``D`` (e.g. the norm of a 3D dipole, ``D = 3``, ``P = 1``).

Observations at different times are independent given the states.
A model implements two methods:

- `logpdf_obs(m, x, y)`: ``\log g(y \mid x)``.
- `sample_obs(m, x, rng)`: a draw ``y \sim g(\cdot \mid x)``, used to make synthetic records.

## Additive observations

`AdditiveObservation` is an observation operator ``H`` plus an independent additive error,

```math
y = H(x) + \varepsilon,
```

where the law of ``\varepsilon`` is any `Distributions.Distribution` (`Normal`, `TDist`, `MvNormal`, ...).
The observation dimension ``P`` is inferred from the error law:

```julia
using Svalinn
using Distributions: Normal
using Random

c = 5.23e22                                                  # calibration of the record (A m²)
obs = AdditiveObservation{1}(x -> x / c, Normal(0.0, 0.05))  # D = 1, P = 1

x = 4.8e22
y = sample_obs(obs, x, Xoshiro(1))
logpdf_obs(obs, x, y)
```

Normalization belongs to ``H``, with its own scale ``c``: the calibration of the record.
For relative paleointensity, ``c`` is unknown; for an absolute virtual axial dipole moment (VADM) in A m², ``c = 1``.
The calibration ``c`` is distinct from the position ``\bar{X}`` of the wells of the drift.
With ``c`` fixed and known, ``\bar{X}`` is identifiable from the record; if ``c`` is also free, only ``\bar{X}/c`` is.

## Types and functions

```@autodocs
Modules = [Svalinn]
Pages = ["src/stats/observation_model.jl"]
```

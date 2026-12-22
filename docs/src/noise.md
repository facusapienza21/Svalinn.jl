# Noise models

A stochastic model of the dipole is the SDE

```math
dX_t = v(X_t)\, dt + (\text{noise}),
```

with the drift ``v`` given by an `AbstractDrift{D}` (see [Models](models.md)) and the noise by an `AbstractNoise{D}`.
The type parameter ``D`` is the dimension of the state ``X_t``.
Drift and noise must have the same ``D``; only scalar models (``D = 1``) exist for now.

The noise models follow the notation of [sapienza2026memory](@citet): coupling ``g``, noise level ``\sigma`` (standard deviation) and correlation time ``\theta``.

| Type | Forcing | Parameters |
|:-- |:-- |:-- |
| `OUNoise` | ``g\, \eta_t\, dt``, with ``\eta_t`` a stationary Ornstein–Uhlenbeck (OU) process | ``g``, ``\sigma^2`` (variance of ``\eta_t``), ``\theta`` |
| `WhiteNoise` | ``g \sqrt{2D} \circ dW_t`` (Stratonovich), the limit ``\theta \to 0`` of `OUNoise` | ``g``, ``D`` (intensity) |

The intensity ``D`` of `WhiteNoise` is a field, not the dimension parameter of `AbstractNoise{D}`.
With constant ``g``, only the product ``g\sigma`` (or ``g\sqrt{D}``) enters the dynamics of ``X_t``: ``g`` and ``\sigma`` are not two free parameters.

!!! note "Notation of older code"

    The keyword method `simulate_colored_sde(d; ḡ, θ, σ)`, kept from older versions of the package, calls the coupling `ḡ` and passes the **variance** ``\sigma^2`` of the noise as `σ`.
    The noise types store the variance in the field `σ²`; the keyword constructor `OUNoise(; σ, θ, g)` takes the standard deviation ``\sigma``, the positional constructor `OUNoise(g, σ², θ)` the variance ``\sigma^2``.

```julia
using Svalinn

θ = 0.5e-3                                  # Myr (0.5 kyr)
n = OUNoise(; σ = sqrt(1 / (2θ)), θ = θ, g = sqrt(6.8e46))
n = OUNoise(sqrt(6.8e46), 1 / (2θ), θ)      # the same noise, from the variance
w = WhiteNoise(; D = 0.5, g = sqrt(6.8e46))
```

A noise model has an internal state ``\zeta`` (the value of ``\eta_t`` for `OUNoise`, none for `WhiteNoise`).
It implements two methods:

- `initial_noise_state(n, rng)`: a draw of ``\zeta`` from its stationary law.
- `noise_step(n, ζ, Δt, rng)`: the exact update of ``\zeta`` over a step ``\Delta t`` and the kick added to ``X``.
  It is documented with the integrator in [SDE solver](solver.md).

## Noise types

```@autodocs
Modules = [Svalinn]
Pages = ["src/dynamics/noise.jl"]
```

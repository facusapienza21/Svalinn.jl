# SDE solver

`simulate_colored_sde` integrates a scalar SDE

```math
dX_t = v(X_t)\, dt + (\text{noise}),
```

with a drift of type `AbstractDrift{1}` (see [Models](models.md)) and additive noise of type `AbstractNoise{1}` (see [Noise models](noise.md)).
It returns the observable of the drift (by default ``X/x^*``, with ``x^*`` the equilibrium) in a `SynthesisDataset`, and can detect reversals during the integration.

There are two methods:

```julia
using Svalinn
using Random

d = LogisticDoubleWell(100.0, 5.23e22)            # γ (Myr⁻¹), X̄ (A m²)
θ = 0.5e-3
n = OUNoise(sqrt(6.8e46), 1 / (2θ), θ)            # g, σ², θ

# Drift and noise as objects, with an explicit random number generator
ds = simulate_colored_sde(d, n; tspan = (-2.0, 0.0), saveat = 1e-3, rng = Xoshiro(1))

# Keyword method of older versions: coupling ḡ and variance σ; θ = 0 gives WhiteNoise
ds = simulate_colored_sde(d; ḡ = sqrt(6.8e46), θ = θ, σ = 1 / (2θ), tspan = (-2.0, 0.0))
```

All random draws come from `rng` (default `Random.default_rng()`), and `seed` seeds it before the run.
Two runs with the same seed give the same trajectory.

## Integration step

Each step is `sde_step`, a Strang splitting:

1. a drift half-step with `drift_flow` (the exact flow when the drift provides it, RK4 otherwise);
2. the exact noise step `noise_step`, which updates the internal noise state and returns the kick added to ``X``;
3. another drift half-step.

The noise step is exact at any step size: for `OUNoise`, the pair ``\left(\int_t^{t+\Delta t} \eta_s\, ds,\ \eta_{t+\Delta t}\right)`` is drawn from its joint Gaussian transition [Gillespie_1996](@cite).
The step therefore does not need to resolve the correlation time ``\theta``.
The remaining error is the splitting error, controlled by ``\Delta t`` over the relaxation time of the drift.

The particle filter (see [Particle filter](particle_filter.md)) propagates its particles with the same `sde_step`, so a model simulated by the solver and a model filtered by the particle filter are the same discrete chain.

## Solver

```@autodocs
Modules = [Svalinn]
Pages = ["src/sde/solver.jl", "src/sde/step.jl"]
```

## Noise increments

```@autodocs
Modules = [Svalinn]
Pages = ["src/sde/noise_kernels.jl"]
```

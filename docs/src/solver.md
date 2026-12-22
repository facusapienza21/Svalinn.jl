# SDE solver

`simulate_colored_sde` integrates a scalar SDE with drift `d::AbstractDrift` and additive colored (Ornstein–Uhlenbeck) noise.
It uses a Strang splitting: drift half-steps with `drift_flow`, and an exact update of the noise in between.
It can detect reversals during the integration.

## Solver

```@autodocs
Modules = [Svalinn]
Pages = ["src/sde/solver.jl"]
```

## Noise increments

```@autodocs
Modules = [Svalinn]
Pages = ["src/sde/utils_noise.jl"]
```

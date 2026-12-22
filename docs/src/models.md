# Models

All models are simulated through `simulate(; model = ...)`, which returns a `SynthesisDataset` of the signed dipole.
Stochastic models of a scalar dipole are defined by a drift, a subtype of `AbstractDrift`, and integrated by the solver described in [SDE solver](@ref).

## Model dispatcher

```@autodocs
Modules = [Svalinn]
Pages = ["src/models/models.jl"]
```

## Drift interface

A new drift implements the methods of the `AbstractDrift` interface.

```@autodocs
Modules = [Svalinn]
Pages = ["src/sde/utils_drift.jl"]
```

## Davis and Buffett (2021)

```@autodocs
Modules = [Svalinn]
Pages = ["src/models/Davis2021.jl"]
```

## Double well with white noise

```@autodocs
Modules = [Svalinn]
Pages = ["src/models/DW.jl"]
```

## Pétrélis et al. (2009)

```@autodocs
Modules = [Svalinn]
Pages = ["src/models/P09.jl"]
```

## Gissinger (2012)

```@autodocs
Modules = [Svalinn]
Pages = ["src/models/G12.jl"]
```

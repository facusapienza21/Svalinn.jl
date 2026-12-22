# Models

All models are simulated through `simulate(; model = ...)`, which returns a `SynthesisDataset` of the signed dipole.
Stochastic models of a scalar dipole are defined by a drift, a subtype of `AbstractDrift{1}`, and a noise model (see [Noise models](noise.md)), and integrated by the solver described in [SDE solver](@ref).

`Svalinn.jl` has implemented different stochastic and deterministic models used in the literature.

| Symbol | Model |
|:-- |:-- |
| `:Davis2021` | DB21: bistable dipole driven by colored (Ornstein–Uhlenbeck) noise of correlation time ``\theta`` [Davis_Buffett_2021](@cite); ``\theta = 0`` gives the white-noise limit |
| `:DW` | Stochastic double well with white noise [Morzfeld_Buffett_2019](@cite) |
| `:P09` | Stochastic phase model [Petrelis_Fauve_Dormy_Valet_2009](@cite) |
| `:G12` | Three-component deterministic geodynamo model [Gissinger_2012](@cite) |

## Model dispatcher

```@autodocs
Modules = [Svalinn]
Pages = ["src/models/models.jl"]
```

## Drift interface

A drift is a subtype of `AbstractDrift{D}`, where ``D`` is the dimension of the state.
A new drift implements the methods of the interface below.
The DB21 drift ``v(x) = -\gamma\, (x/\bar{X})(|x| - \bar{X})`` is `LogisticDoubleWell(γ, X̄)`, documented in the [DB21](@ref) section.

```@autodocs
Modules = [Svalinn]
Pages = ["src/dynamics/drift.jl"]
```

## DB21

The model of [Davis_Buffett_2021](@citet), simulated with `model = :Davis2021`.

```@autodocs
Modules = [Svalinn]
Pages = ["src/models/Davis2021.jl"]
```

## DW: double well with white noise

The double-well model with white noise, as in [Morzfeld_Buffett_2019](@citet); the ``\theta = 0`` limit of DB21.

```@autodocs
Modules = [Svalinn]
Pages = ["src/models/DW.jl"]
```

## P09

The stochastic phase model of [Petrelis_Fauve_Dormy_Valet_2009](@citet).

```@autodocs
Modules = [Svalinn]
Pages = ["src/models/P09.jl"]
```

## G12

The three-component deterministic model of [Gissinger_2012](@citet).

```@autodocs
Modules = [Svalinn]
Pages = ["src/models/G12.jl"]
```

# ======================================================================================
# Observation models: the law of what we observe given the state,
#
#     y_k ~ g(· | x_k),
#
# where the state x_k has dimension D and the observation y_k has dimension P, both
# carried by the type: `AbstractObservationModel{D, P}`. P may differ from D (e.g. the
# norm of a 3D state, P = 1). Observations are independent given the states.
# For P = 1 the observation is a scalar.
#
# Used by the particle filter (`logpdf_obs`) and to generate synthetic data with the same
# model (`sample_obs`).
# ======================================================================================

"""
    AbstractObservationModel{D, P}

Supertype for the law ``g(y \\mid x)`` of an observation `y` of dimension `P` given a
state `x` of dimension `D`. Observations at different times are independent given the
states. For `P = 1`, `y` is a scalar.

Required methods:
- `logpdf_obs(m, x, y)`   : ``\\log g(y \\mid x)``
- `sample_obs(m, x, rng)` : a draw ``y \\sim g(\\cdot \\mid x)``
"""
abstract type AbstractObservationModel{D, P} end

"""
    AdditiveObservation{D}(H, ε) <: AbstractObservationModel{D, P}
    AdditiveObservation{D, P}(H, ε)

Observation of a state `x` of dimension `D` through an operator `H` plus an independent
additive error `ε`,

```math
y = H(x) + ε, \\qquad ε \\sim \\texttt{ε},
```

so that ``\\log g(y \\mid x) = \\log p_ε(y - H(x))``.

- `H` : observation operator, a function from the state (dimension `D`) to the predicted
        observation (dimension `P`)
- `ε` : law of the error, a `Distributions.Distribution` of dimension `P`
        (e.g. `Normal(0, σ_obs)`, `TDist`, `MvNormal`)

The observation dimension `P` is the dimension of `ε` (1 for a univariate law), so
`AdditiveObservation{D}(H, ε)` infers it; `AdditiveObservation{D, P}(H, ε)` checks it.

Normalization belongs to `H`, with its own scale: `H = x -> x / c`. The scale `c` is the
calibration of the record (unknown for relative paleointensity, `c = 1` for absolute
VADM in A m²) and is distinct from the position of the wells of the drift. Setting `c`
equal to the drift's `X̄` gives observations normalized by the model.

# Examples
```julia
obs = AdditiveObservation{1}(x -> x / 5.23e22, Normal(0.0, 0.05))     # {1, 1}
obs = AdditiveObservation{3}(x -> norm(x), Normal(0.0, 0.1))           # {3, 1}
```
"""
struct AdditiveObservation{D, P, F, E <: Distribution} <: AbstractObservationModel{D, P}
    H :: F
    ε :: E

    function AdditiveObservation{D, P, F, E}(H::F, ε::E) where {D, P, F, E <: Distribution}
        P == _obs_dim(ε) || throw(ArgumentError(
            "AdditiveObservation: P = $P but the error law has dimension $(_obs_dim(ε))"))
        return new{D, P, F, E}(H, ε)
    end
end

_obs_dim(::UnivariateDistribution)    = 1
_obs_dim(ε::MultivariateDistribution) = length(ε)

AdditiveObservation{D, P}(H, ε::Distribution) where {D, P} =
    AdditiveObservation{D, P, typeof(H), typeof(ε)}(H, ε)
AdditiveObservation{D}(H, ε::Distribution) where {D} =
    AdditiveObservation{D, _obs_dim(ε)}(H, ε)

"""
    logpdf_obs(m::AbstractObservationModel, x, y) -> log g(y | x)

Log-density of the observation `y` given the state `x`.
"""
logpdf_obs(m::AdditiveObservation, x, y) = logpdf(m.ε, y - m.H(x))

"""
    sample_obs(m::AbstractObservationModel, x, rng) -> y

Draw an observation ``y \\sim g(\\cdot \\mid x)`` using `rng`.
"""
sample_obs(m::AdditiveObservation, x, rng::AbstractRNG) = m.H(x) + rand(rng, m.ε)

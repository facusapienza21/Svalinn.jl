# ======================================================================================
# State-space model: hidden SDE (drift + noise) observed through an observation model.
# ======================================================================================

"""
    StateSpaceModel(drift, noise, obs)
    StateSpaceModel(; drift, noise, obs)

Hidden-state model for the particle filter: the state ``X_t`` of dimension `D` solves

```math
dX_t = v(X_t)\\, dt + (\\text{noise})
```

with drift `drift::AbstractDrift{D}` and noise `noise::AbstractNoise{D}`, and is observed
at discrete times through `obs::AbstractObservationModel{D, P}` (any observation dimension
`P`), ``y_k \\sim g(\\cdot \\mid X_{t_k})``.

All three components must have the same dimension `D`; a mismatch is a `MethodError`.
The model is fully specified: which parameters are free is decided by the caller, e.g.
with a closure `p -> StateSpaceModel(...)`.
"""
struct StateSpaceModel{D, Dr <: AbstractDrift{D}, N <: AbstractNoise{D},
                       O <: AbstractObservationModel{D}}
    drift :: Dr
    noise :: N
    obs   :: O
end

StateSpaceModel(; drift, noise, obs) = StateSpaceModel(drift, noise, obs)

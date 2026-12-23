# ======================================================================================
# Bootstrap particle filter (sequential Monte Carlo) for a `StateSpaceModel`.
# Ported from the original filter for the Davis2021 model (src/filtering.jl, commit
# d61f610): particles are now propagated with `sde_step` (the solver's own step), the
# model is a `StateSpaceModel`, and the weights are carried between steps when the
# filter does not resample.
# ======================================================================================

"""
    ParticleFilterResult

Outputs of a bootstrap particle filter run with `N` particles and `T` observations.

# Fields
- `log_Z`    : estimate of the marginal log-likelihood ``\\log p(y_{1:T})``
- `t`        : observation times, length `T`
- `ess`      : effective sample size ``1/\\sum_i W_i^2`` after weighting, at each time
- `n_unique` : number of distinct ancestors after resampling at each time (`N` when the
               filter did not resample); drops toward 1 when the filter collapses
- `X_mean`   : filtering mean of the state, ``\\mathbb{E}[X_{t_k} \\mid y_{1:k}]``
- `X_std`    : filtering standard deviation of the state
- `X_traj`   : particles after weighting (before resampling), size `N × T`
               (`0 × 0` unless `store_particles = true`)
- `ζ_traj`   : internal noise states, same layout as `X_traj`
- `W_traj`   : normalized weights of `X_traj`, same layout
"""
struct ParticleFilterResult
    log_Z    :: Float64
    t        :: Vector{Float64}
    ess      :: Vector{Float64}
    n_unique :: Vector{Int}
    X_mean   :: Vector{Float64}
    X_std    :: Vector{Float64}
    X_traj   :: Matrix{Float64}
    ζ_traj   :: Matrix{Float64}
    W_traj   :: Matrix{Float64}
end

"""
    _initial_particles(X0, d, N, rng) -> Vector{Float64}

Initial states: `nothing` gives `±equilibrium(d)` with a random sign per particle; a
number gives a point mass; a vector of length `N` is used as is; a function is called
as `X0(rng)` once per particle.
"""
_initial_particles(::Nothing, d, N, rng) =
    [rand(rng, Bool) ? equilibrium(d) : -equilibrium(d) for _ in 1:N]
_initial_particles(X0::Real, d, N, rng) = fill(Float64(X0), N)
function _initial_particles(X0::AbstractVector, d, N, rng)
    length(X0) == N || throw(ArgumentError("X0 must have length N = $N, got $(length(X0))"))
    return collect(Float64, X0)
end
_initial_particles(X0::Function, d, N, rng) = [Float64(X0(rng)) for _ in 1:N]

"""
    _propagate!(X, ζ, d, n, Δ, dt, rng)

Advance every particle `(X[i], ζ[i])` over a time `Δ` with `sde_step`, in equal sub-steps
no longer than `dt` (particle by particle, all its sub-steps in turn).
"""
function _propagate!(X, ζ, d, n, Δ, dt, rng)
    m = ceil(Int, Δ / dt)
    h = Δ / m
    for i in eachindex(X)
        Xi, ζi = X[i], ζ[i]
        for _ in 1:m
            Xi, ζi = sde_step(d, n, Xi, ζi, h, rng)
        end
        X[i], ζ[i] = Xi, ζi
    end
    return X, ζ
end

"""
    particle_filter(model::StateSpaceModel{1}, y, t; N, rng, dt, burnin, resample,
                    ess_threshold, X0, store_particles) -> ParticleFilterResult

Bootstrap particle filter for a scalar `model`, observed as `y[k]` at times `t[k]`.
Returns, among other diagnostics, the estimate ``\\hat Z`` of the marginal likelihood

```math
p(y_{1:T}) = p(y_1) \\prod_{k=2}^{T} p(y_k \\mid y_{1:k-1}),
```

which is unbiased for ``p(y_{1:T})`` (its logarithm, `log_Z`, is biased low by about
half its variance).

# Algorithm
1. Draw `N` particles: `X` from `X0`, the noise state from `initial_noise_state`. Then
   propagate them for a time `burnin` (as in step 2), so that the prior at `t[1]` is
   close to the stationary law of the model and does not depend on the arbitrary `X0`.
   Weight them with `y[1]`.
2. For `k ≥ 2`, propagate each particle from `t[k-1]` to `t[k]` with `sde_step` (the
   step of `simulate_colored_sde`), over equal sub-steps no longer than `dt`. Weight with
   ``g(y_k \\mid X^i)``.
3. At each `k`, add ``\\log \\sum_i \\bar W_i^{k-1} g(y_k \\mid X^i)`` to `log_Z`, where
   ``\\bar W^{k-1}`` are the normalized weights carried from the previous step (``1/N``
   after resampling). Resample when the effective sample size drops below
   `ess_threshold`.

# Arguments
- `y`, `t`  : observations and their times (strictly increasing), same length
- `N`       : number of particles (default `1000`)
- `rng`     : random number generator for every draw (default `Random.default_rng()`)
- `dt`      : maximum integration sub-step (default `0.01 ⋅ relaxation_time(drift)`)
- `burnin`  : time the particles are propagated before `t[1]` (same units as `t`);
              default 10% of the length of the record, `0.1 (t[end] - t[1])`. In a
              parameter scan the prior is a systematic term of `log_Z`, so a point-mass
              start (`burnin = 0`) biases the comparison between parameters.
- `resample`: `:systematic` (default) or `:multinomial`
- `ess_threshold` : resample when ESS < `ess_threshold`; default `Inf` (resample at every
                    step, the standard bootstrap filter); `N/2` is a common adaptive choice
- `X0`      : initial states; `nothing` (default) for `±equilibrium(drift)` with a random
              sign, a number (point mass), a vector of length `N`, or a function `rng -> X`
- `store_particles` : if `true`, store all particles, noise states and weights (`N × T`)
"""
function particle_filter(model::StateSpaceModel{1},
    y              :: AbstractVector{<:Real},
    t              :: AbstractVector{<:Real};
    N              :: Int                   = 1000,
    rng            :: AbstractRNG           = Random.default_rng(),
    dt             :: Union{Nothing, Real}  = nothing,
    burnin         :: Union{Nothing, Real}  = nothing,
    resample       :: Symbol                = :systematic,
    ess_threshold  :: Real                  = Inf,
    X0                                      = nothing,
    store_particles :: Bool                 = false,
)
    T = length(y)
    T == length(t) || throw(ArgumentError("y and t must have the same length"))
    T >= 1         || throw(ArgumentError("need at least one observation"))
    all(diff(t) .> 0) || throw(ArgumentError("t must be strictly increasing"))
    N >= 1         || throw(ArgumentError("N must be ≥ 1"))
    resample ∈ (:systematic, :multinomial) ||
        throw(ArgumentError("resample must be :systematic or :multinomial"))
    resample_fn = resample === :systematic ? resample_systematic : resample_multinomial

    d, n, obs = model.drift, model.noise, model.obs
    dt = isnothing(dt) ? 0.01 * relaxation_time(d) : Float64(dt)
    dt > 0 || throw(ArgumentError("dt must be strictly positive"))
    burnin = isnothing(burnin) ? 0.1 * (t[end] - t[1]) : Float64(burnin)
    burnin >= 0 || throw(ArgumentError("burnin must be ≥ 0"))

    # ---- initialise particles, then burn in up to t[1] ---------------------------------
    X    = _initial_particles(X0, d, N, rng)
    ζ    = [initial_noise_state(n, rng) for _ in 1:N]
    burnin > 0 && _propagate!(X, ζ, d, n, burnin, dt, rng)
    logW = fill(-log(N), N)                  # normalized log-weights carried between steps
    ℓ    = Vector{Float64}(undef, N)         # log g(y_k | X^i)

    log_Z    = 0.0
    ess      = zeros(T)
    n_unique = zeros(Int, T)
    X_mean   = zeros(T)
    X_std    = zeros(T)
    dims     = store_particles ? (N, T) : (0, 0)
    X_traj, ζ_traj, W_traj = zeros(dims), zeros(dims), zeros(dims)
    result(lZ) = ParticleFilterResult(lZ, collect(Float64, t), ess, n_unique,
                                      X_mean, X_std, X_traj, ζ_traj, W_traj)

    for k in 1:T
        # ---- propagate with the solver's step, sub-steps ≤ dt -------------------------
        k > 1 && _propagate!(X, ζ, d, n, t[k] - t[k - 1], dt, rng)

        # ---- weights and likelihood increment -----------------------------------------
        # log p(y_k | y_{1:k-1}) ≈ log Σ_i W̄_i exp(ℓ_i), computed with the log-sum-exp
        # trick: subtracting the max cancels exactly and avoids underflow of exp(ℓ).
        for i in 1:N
            ℓ[i] = logpdf_obs(obs, X[i], y[k])
        end
        a     = logW .+ ℓ
        max_a = maximum(a)
        isfinite(max_a) || return result(-Inf)
        log_inc = max_a + log(sum(exp(aᵢ - max_a) for aᵢ in a))
        log_Z  += log_inc
        logW    = a .- log_inc               # normalized weights at t[k]
        W       = exp.(logW)

        # ---- diagnostics -------------------------------------------------------------
        ess[k]    = 1.0 / sum(abs2, W)
        X_mean[k] = sum(W .* X)
        X_std[k]  = sqrt(max(sum(W .* (X .- X_mean[k]) .^ 2), 0.0))
        if store_particles
            X_traj[:, k] = X
            ζ_traj[:, k] = ζ
            W_traj[:, k] = W
        end

        # ---- resampling (when ESS < ess_threshold) -----------------------------------
        if ess[k] < ess_threshold
            idx         = resample_fn(W, N, rng)
            n_unique[k] = length(unique(idx))
            X           = X[idx]
            ζ           = ζ[idx]
            fill!(logW, -log(N))
        else
            n_unique[k] = N                  # no resampling: all particles still distinct
        end
    end

    return result(log_Z)
end

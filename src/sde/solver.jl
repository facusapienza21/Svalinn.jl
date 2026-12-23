# ======================================================================================
# Solver: scalar SDE with additive colored (OU) or white noise (see dynamics/noise.jl),
#
#     dX = v(X) dt + g η dt,      η: OU process with level σ and correlation time θ
#     dX = v(X) dt + g √(2D) ∘ dW                                  (white noise)
#
# integrated by Strang splitting (`sde_step`): drift half-step (`drift_flow`), exact noise
# kick (`noise_step`), drift half-step.
# ======================================================================================

"""
    _time_stops(tspan, saveat_vec, dt) -> Vector{Float64}

Integration grid from `tspan[1]` to `tspan[2]` that contains every time in `saveat_vec`
EXACTLY. Each interval between consecutive nodes `[tspan[1]; saveat_vec; tspan[2]]` is
split into `ceil(Δ/dt)` equal sub-steps, so no step is longer than `dt`. The noise
increment is exact for any step length, so the sub-steps do not need to be uniform
across intervals.
"""
function _time_stops(tspan, saveat_vec::Vector{Float64}, dt::Float64)
    nodes = unique([Float64(tspan[1]); saveat_vec; Float64(tspan[2])])
    t_stops = [nodes[1]]
    for k in 2:length(nodes)
        a, b = nodes[k - 1], nodes[k]
        n = ceil(Int, (b - a) / dt)
        for j in 1:(n - 1)
            push!(t_stops, a + j * (b - a) / n)
        end
        push!(t_stops, b)          # land exactly on the node
    end
    return t_stops
end

"""
    _reversal_step!(reversals, state, t0, x0, t1, x1; criterion, h0) -> state

Check the step `(t0, x0) → (t1, x1)` of the normalized trajectory for a reversal, push
its time onto `reversals` if found, and return the updated polarity `state`
(`:normal`/`:reverse`, only used by `:Gammaitoni1998`). The crossing time is placed by
linear interpolation within the step. Semantics match `reversal_callback`:

- `:zero_crossing`: every sign change of `x`.
- `:Gammaitoni1998`: hysteresis — `:normal` once `x` rises through `+h0`, `:reverse` once
  it falls through `-h0`.
"""
function _reversal_step!(reversals::Vector{Float64}, state::Symbol,
                         t0::Float64, x0::Float64, t1::Float64, x1::Float64;
                         criterion::Symbol, h0)
    if criterion === :zero_crossing
        if (x0 > 0) != (x1 > 0)
            push!(reversals, t0 + x0 / (x0 - x1) * (t1 - t0))
        end
    elseif state === :reverse && x0 < h0 && x1 >= h0
        push!(reversals, t0 + (h0 - x0) / (x1 - x0) * (t1 - t0))
        state = :normal
    elseif state === :normal && x0 > -h0 && x1 <= -h0
        push!(reversals, t0 + (-h0 - x0) / (x1 - x0) * (t1 - t0))
        state = :reverse
    end
    return state
end

"""
    simulate_colored_sde(d::AbstractDrift{1}, n::AbstractNoise{1}; tspan, saveat, dt, X0,
                         z0, rng, seed, detect_reversals, criterion, h0, name)
        -> SynthesisDataset{SignedPaleointensity}

Simulate the scalar SDE with drift `d` and additive noise `n`,

```math
dX_t = v(X_t)\\, dt + g\\, η_t\\, dt \\quad (`OUNoise`), \\qquad
dX_t = v(X_t)\\, dt + g \\sqrt{2D} \\circ dW_t \\quad (`WhiteNoise`),
```

where ``η_t`` is a stationary Ornstein–Uhlenbeck process (see `OUNoise` and `WhiteNoise`
for the parameters and the interpretation). Returns `observable(d, X)` (by default
``X/x^*``, with ``x^*`` = `equilibrium(d)`) at the `saveat` times, in a `SynthesisDataset`
named `name`. Reversals are detected on the same observable.

# Arguments
- `tspan`  : time span, negative = past (default `(-2.0, 0.0)`)
- `saveat` : output step (default `0.001`), or a sorted vector of times within `tspan`
- `dt`     : maximum integration step (default `0.01 ⋅ relaxation_time(d)`). Each interval
             between consecutive `saveat` times is split into equal steps no longer than `dt`.
- `X0`     : initial `X` (default `equilibrium(d)`)
- `z0`     : initial internal noise state ``η_0`` (default: `initial_noise_state(n, rng)`,
             a draw from the stationary law; ignored for `WhiteNoise`)
- `rng`    : random number generator for all draws (default `Random.default_rng()`)
- `seed`   : integer seed applied to `rng` before simulating (`nothing` = no seeding)
- `detect_reversals` : if `true`, detect reversals at every integration step and store
                       their times in the `reversals` field
- `criterion` : `:zero_crossing` or `:Gammaitoni1998` (default; hysteresis with threshold `h0`)
- `h0`        : threshold for `:Gammaitoni1998`, in units of ``X/x^*``
- `name`      : name of the returned dataset (default `:SDE`)

# Integrator

Each step is `sde_step`, a Strang splitting: a half-step of the drift flow (`drift_flow`,
exact when the model provides it, RK4 otherwise), a full noise step (`noise_step`), and
another drift half-step. The noise step is exact at any step size:

- `OUNoise`: the pair ``(\\int_t^{t+dt} η_s\\,ds,\\ η_{t+dt})`` is sampled from its exact
  joint Gaussian transition (Gillespie, 1996), so `dt` does not need to resolve `θ`.
  Exact integration of the OU process is possible for any time step, and direct
  numerical integration of the augmented `(X, η)` system should be avoided: it produces
  artificial spikes (spurious reversals) in the limit `θ → 0`.
- `WhiteNoise`: the increment is ``g\\sqrt{2D\\, dt}\\, \\mathcal{N}(0,1)``.

The remaining discretization error is the splitting error between drift and noise,
controlled by `dt / relaxation_time(d)`. It does not depend on `θ`: the variance of the
noise kick per step is at most its white-noise value ``g^2\\, 2σ^2θ\\, dt``.

# References
- Gillespie, D. T. (1996). Exact numerical simulation of the Ornstein–Uhlenbeck process
  and its integral. *Physical Review E*, 54(2), 2084–2091.
  https://doi.org/10.1103/PhysRevE.54.2084
"""
function simulate_colored_sde(d::AbstractDrift{1}, n::AbstractNoise{1};
    tspan              = (-2.0, 0.0),
    saveat             = 0.001,
    dt     :: Union{Nothing, Real} = nothing,
    X0     :: Union{Nothing, Real} = nothing,
    z0     :: Union{Nothing, Real} = nothing,
    rng    :: AbstractRNG = Random.default_rng(),
    seed   :: Union{Nothing, Integer} = nothing,
    detect_reversals :: Bool = false,
    criterion :: Symbol = :Gammaitoni1998,
    h0 = nothing,
    name   :: Symbol = :SDE,
)
    dt = isnothing(dt) ? 0.01 * relaxation_time(d) : Float64(dt)
    dt > 0.0 || error("dt must be strictly positive.")

    if detect_reversals
        criterion ∈ (:zero_crossing, :Gammaitoni1998) || throw(ArgumentError(
            "Unknown criterion :$criterion. Supported: :zero_crossing, :Gammaitoni1998"))
        if criterion === :Gammaitoni1998
            h0 === nothing && throw(ArgumentError("criterion=:Gammaitoni1998 requires h0"))
            h0 > 0 || throw(ArgumentError("h0 must be positive, got $h0"))
        end
    end

    # Output times: must be sorted and inside tspan
    saveat_vec = saveat isa AbstractVector ?
        collect(Float64, saveat) :
        collect(range(tspan[1], tspan[2]; step = saveat))
    issorted(saveat_vec) || throw(ArgumentError("saveat must be sorted"))
    (isempty(saveat_vec) || (saveat_vec[1] >= tspan[1] && saveat_vec[end] <= tspan[2])) ||
        throw(ArgumentError("saveat must lie within tspan = $tspan"))
    saveat_vec = unique(saveat_vec)

    # Integration grid: steps of at most dt, landing exactly on every saveat time
    t_stops = _time_stops(tspan, saveat_vec, dt)

    seed !== nothing && Random.seed!(rng, seed)
    x★ = Float64(equilibrium(d))

    # Initial state: X and the internal noise state ζ (unused by WhiteNoise)
    X = X0 === nothing ? x★ : Float64(X0)
    ζ = n isa WhiteNoise ? 0.0 :
        (z0 === nothing ? initial_noise_state(n, rng) : Float64(z0))

    X_out     = Vector{Float64}(undef, length(saveat_vec))   # observable at saveat times
    i_save    = 1                                            # next saveat index to fill
    reversals = Float64[]
    state     = observable(d, X) >= 0 ? :normal : :reverse

    if i_save <= length(saveat_vec) && saveat_vec[i_save] == t_stops[1]
        X_out[i_save] = observable(d, X)
        i_save += 1
    end

    for k in 2:length(t_stops)
        t0, t1 = t_stops[k - 1], t_stops[k]
        x0 = observable(d, X)

        X, ζ = sde_step(d, n, X, ζ, t1 - t0, rng)

        if detect_reversals
            state = _reversal_step!(reversals, state, t0, x0, t1, observable(d, X);
                                    criterion = criterion, h0 = h0)
        end
        if i_save <= length(saveat_vec) && saveat_vec[i_save] == t1
            X_out[i_save] = observable(d, X)
            i_save += 1
        end
    end
    @assert i_save == length(saveat_vec) + 1 "not every saveat time was reached"

    return SynthesisDataset(name, saveat_vec, SignedPaleointensity.(X_out), reversals)
end

"""
    simulate_colored_sde(d::AbstractDrift{1}; ḡ, θ, σ, kwargs...)
        -> SynthesisDataset{SignedPaleointensity}

Keyword interface used by `simulate_Davis2021`, `simulate_DW` and the paper scripts, in
the notation of the original code:

```math
dX = v(X)\\, dt + \\bar{g}\\, \\zeta\\, dt, \\qquad
d\\zeta = -\\frac{\\zeta}{\\theta}\\, dt + \\sqrt{\\frac{2\\sigma}{\\theta}}\\, dW,
```

- `ḡ` : coupling, the `g` of `OUNoise`
- `θ` : OU correlation time; `θ = 0` selects the white-noise limit
- `σ` : stationary **variance** of ``\\zeta`` (the `σ²` of `OUNoise`); for `θ = 0`, the
        limiting product ``\\theta\\sigma`` (the `D` of `WhiteNoise`)

It builds `OUNoise(ḡ, σ, θ)` (or `WhiteNoise(ḡ, σ)` for `θ = 0`) with the positional
constructors, which take the variance, and calls
`simulate_colored_sde(d, noise; kwargs...)`, which documents the other arguments.
"""
function simulate_colored_sde(d::AbstractDrift{1}; ḡ::Real, θ::Real, σ::Real, kwargs...)
    θ >= 0.0 || error("θ must be nonnegative.")
    σ > 0.0  || error("σ must be strictly positive.")
    n = θ == 0.0 ? WhiteNoise(ḡ, σ) : OUNoise(ḡ, σ, θ)
    return simulate_colored_sde(d, n; kwargs...)
end

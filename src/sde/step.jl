# ======================================================================================
# One integration step of dX = v(X) dt + (noise), shared by the solver
# (`simulate_colored_sde`) and the particle filter.
# ======================================================================================

"""
    sde_step(d::AbstractDrift{1}, n::AbstractNoise{1}, X, ζ, Δt, rng) -> (X_next, ζ_next)

Advance the state `X` and the internal noise state `ζ` over a step `Δt` by Strang
splitting: a drift half-step (`drift_flow`), the exact noise kick (`noise_step`), and
another drift half-step. All random draws come from `rng`.

The splitting error is controlled by `Δt / relaxation_time(d)` and does not depend on
the correlation time of the noise (see `simulate_colored_sde`).
"""
function sde_step(d::AbstractDrift{1}, n::AbstractNoise{1}, X, ζ, Δt, rng::AbstractRNG)
    ζ_next, kick = noise_step(n, ζ, Δt, rng)
    Xhalf = drift_flow(d, X, Δt / 2)
    X_next = drift_flow(d, Xhalf + kick, Δt / 2)
    return X_next, ζ_next
end

# ======================================================================================
# Shared setup of the particle-filter validation: true parameters, synthetic data and
# the model as a function of the two free parameters (γ, X̄).
#
# Model (Davis & Buffett, 2021, notation of the Memory paper):
#     dX = -γ (X/X̄)(|X| - X̄) dt + g η dt,   η: OU, level σ, correlation time θ
#     y_k = X(t_k) / c + ε_k,                ε_k ~ N(0, σ_obs²)
# The calibration c of the record is fixed and known, so X̄ is the position of the wells
# and is identifiable. Times in Myr.
# ======================================================================================

using Svalinn
using Distributions: Normal
using Random

# True parameters (DB21 defaults)
const γ_true  = 100.0                 # Myr⁻¹ (relaxation time 10 kyr)
const X̄_true  = 5.23e22               # A m²
const g_true  = sqrt(680 * 1e44)      # coupling
const θ_true  = 0.5e-3                # Myr (0.5 kyr)
const σ²_true = 1 / (2θ_true)         # stationary variance of η

# Observation model: fixed, known calibration c
const c_obs = 5.23e22
const σ_obs = 0.05                    # in units of X / c

# Data: 2 Myr at 1 kyr spacing, after a 0.5 Myr burn-in
const tspan_sim = (-2.5, 0.0)
const t_start   = -2.0
const Δt_obs    = 1e-3
const seed_data = 1

const noise = OUNoise(g_true, σ²_true, θ_true)                 # fixed: g, σ, θ
const obs   = AdditiveObservation{1}(Base.Fix2(/, c_obs), Normal(0.0, σ_obs))

"State-space model for the free parameters (γ, X̄); everything else fixed."
build_model(γ, X̄) = StateSpaceModel(LogisticDoubleWell(γ, X̄), noise, obs)

"""
    synthetic_data() -> (; t, y, X, reversals)

Simulate DB21 at the true parameters, drop the burn-in, and observe every `Δt_obs`.
"""
function synthetic_data()
    rng = Xoshiro(seed_data)
    ds  = simulate_colored_sde(LogisticDoubleWell(γ_true, X̄_true), noise;
                               tspan = tspan_sim, saveat = Δt_obs, rng = rng,
                               detect_reversals = true, h0 = 0.5)
    keep = ds.time .>= t_start - 1e-12
    t = ds.time[keep]
    X = [v.value for v in ds.value[keep]] .* X̄_true       # solver returns X / X̄
    y = [sample_obs(obs, x, rng) for x in X]
    reversals = filter(>=(t_start), ds.reversals)
    return (; t, y, X, reversals)
end

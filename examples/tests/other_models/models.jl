# ======================================================================================
# Alternative drifts for the colored-noise dipole model, defined on top of Svalinn's
# generic solver (`simulate_colored_sde`, src/sde/). Included by the scripts in the
# folders of other_models/ (one per model), which are copies of the Davis2021 scripts in
# examples/tests/ with `simulate`/`simulate_chrons` replaced by `simulate_model`/
# `simulate_chrons_model` below.
#
#   :Quartic       — quartic (Landau) double well with the same equilibria and relaxation
#                    rate as Davis2021; only the shape of the potential differs.
#   :Logistic_p<p> — generalized logistic double well (γ/p) X (1 - |X/X̄|^p), e.g.
#                    Symbol("Logistic_p1.5"); p = 1 is Davis2021, p = 2 is :Quartic.
#   :P09           — Pétrélis et al. (2009) phase model, with colored (OU) noise in the phase.
#
# All use the noise convention of simulate_Davis2021: OU forcing with correlation time θ
# and stationary variance σ (default 1/(2θ)); θ = 0 is the white-noise limit with σ the
# product θσ (default 0.5).
# ======================================================================================

using Svalinn
import Svalinn: drift, equilibrium, relaxation_time, drift_flow, observable

_default_σ(θ, σ) = isnothing(σ) ? (θ == 0.0 ? 0.5 : 1 / (2θ)) : σ

# --------------------------------------------------------------------------------------
# Quartic double well
# --------------------------------------------------------------------------------------
"""
    QuarticDoubleWell(γ, X̄)

Drift v(X) = (γ/2) X (1 - X²/X̄²) of the quartic potential U = γX⁴/(8X̄²) - γX²/4.
Same equilibria (±X̄) and relaxation rate (v'(±X̄) = -γ) as `LogisticDoubleWell(γ, X̄)`,
but smooth at X = 0. With y = X², dy/dt = γy(1 - y/X̄²) is logistic, so the flow is exact.
"""
struct QuarticDoubleWell <: AbstractDrift{1}
    γ :: Float64
    X̄ :: Float64
end

drift(d::QuarticDoubleWell, x)        = (d.γ / 2) * x * (1 - (x / d.X̄)^2)
equilibrium(d::QuarticDoubleWell)     = d.X̄
relaxation_time(d::QuarticDoubleWell) = 1 / d.γ

function drift_flow(d::QuarticDoubleWell, x::Float64, h::Float64)
    x == 0.0 && return 0.0
    y0 = x^2
    E  = exp(d.γ * h)
    X̄² = d.X̄^2
    return sign(x) * sqrt(X̄² * y0 * E / (X̄² + y0 * (E - 1)))
end

"""
    simulate_quartic(; γ, X̄, ḡ, θ, σ, tspan, saveat, kwargs...)

Quartic double well with colored noise. Arguments, defaults and units as in
`simulate_Davis2021` (γ in Myr⁻¹, times in Ma). Returns X/X̄ in a dataset named `:Quartic`.
"""
function simulate_quartic(; γ = 100.0, X̄ = 5.23e22, ḡ = sqrt(680 * 1e44), θ = 0.5 / 1000,
                            σ = nothing, dt = nothing, kwargs...)
    dt = isnothing(dt) ? 0.01 / γ : dt
    return simulate_colored_sde(QuarticDoubleWell(γ, X̄); ḡ = ḡ, θ = θ,
                                σ = _default_σ(θ, σ), dt = dt, name = :Quartic, kwargs...)
end

# --------------------------------------------------------------------------------------
# Generalized logistic double well (family containing Davis2021, p = 1, and Quartic, p = 2)
# --------------------------------------------------------------------------------------
"""
    GenLogisticWell(γ, X̄, p)

Drift v(X) = (γ/p) X (1 - |X/X̄|^p), p > 0. For every p the equilibria are ±X̄ and the
relaxation rate is v'(±X̄) = -γ; p only changes the shape of the potential between the
wells: barrier height ΔU = γX̄² / (2(p + 2)) and curvature at the barrier top v'(0) = γ/p
(small p: tall, sharp barrier; large p: low, flat barrier). p = 1 is the Davis2021 drift
and p = 2 the quartic one. With y = |X/X̄|^p, dy/dt = γy(1 - y) is logistic, so the flow
is exact for every p.
"""
struct GenLogisticWell <: AbstractDrift{1}
    γ :: Float64
    X̄ :: Float64
    p :: Float64
    function GenLogisticWell(γ, X̄, p)
        p > 0 || throw(ArgumentError("GenLogisticWell needs p > 0 (got p=$p)"))
        new(γ, X̄, p)
    end
end

drift(d::GenLogisticWell, x)        = (d.γ / d.p) * x * (1 - abs(x / d.X̄)^d.p)
equilibrium(d::GenLogisticWell)     = d.X̄
relaxation_time(d::GenLogisticWell) = 1 / d.γ

function drift_flow(d::GenLogisticWell, x::Float64, h::Float64)
    x == 0.0 && return 0.0
    y0 = abs(x / d.X̄)^d.p
    E  = exp(d.γ * h)
    y  = y0 * E / (1 + y0 * (E - 1))
    return sign(x) * d.X̄ * y^(1 / d.p)
end

"""
    simulate_genlogistic(; p, γ, X̄, ḡ, θ, σ, tspan, saveat, kwargs...)

Generalized logistic double well with colored noise. Arguments, defaults and units as in
`simulate_Davis2021` (γ in Myr⁻¹, times in Ma), plus the shape exponent `p`. Returns
X/X̄ in a dataset named `Logistic_p<p>`.
"""
function simulate_genlogistic(; p, γ = 100.0, X̄ = 5.23e22, ḡ = sqrt(680 * 1e44),
                                θ = 0.5 / 1000, σ = nothing, dt = nothing,
                                name = Symbol("Logistic_p$(p)"), kwargs...)
    dt = isnothing(dt) ? 0.01 / γ : dt
    return simulate_colored_sde(GenLogisticWell(γ, X̄, p); ḡ = ḡ, θ = θ,
                                σ = _default_σ(θ, σ), dt = dt, name = name, kwargs...)
end

"Shape exponent p from a model name `Logistic_p<p>`, or `nothing` for other models."
function _logistic_p(model::Symbol)
    s = string(model)
    startswith(s, "Logistic_p") || return nothing
    return parse(Float64, s[length("Logistic_p") + 1:end])
end

# --------------------------------------------------------------------------------------
# Pétrélis et al. (2009) phase model
# --------------------------------------------------------------------------------------
"""
    PhaseDrift(a0, a1, x_offset)

Drift v(u) = a0 + a1 sin(2u) of the Pétrélis et al. (2009) phase model. For |a0| < |a1|
there is one stable fixed point u* per period π; u* and u* + π are the two polarities,
and a reversal is a phase slip by π in the direction set by the sign of a0 (so the
process is not reversible in time). The dipole is cos(u + x_offset)/cos(u* + x_offset),
normalized so that the stable states sit at ±1. The drift flow uses RK4.
"""
struct PhaseDrift <: AbstractDrift{1}
    a0       :: Float64
    a1       :: Float64
    x_offset :: Float64
    u★       :: Float64     # stable fixed point
    function PhaseDrift(a0, a1, x_offset)
        abs(a0) < abs(a1) || throw(ArgumentError(
            "PhaseDrift needs |a0| < |a1| to have stable fixed points (got a0=$a0, a1=$a1)"))
        s  = asin(-a0 / a1)                   # fixed points: 2u = s or π - s
        u★ = a1 * cos(s) < 0 ? s / 2 : (π - s) / 2   # stable: v'(u) = 2a1 cos 2u < 0
        new(a0, a1, x_offset, u★)
    end
end

drift(d::PhaseDrift, u)        = d.a0 + d.a1 * sin(2u)
equilibrium(d::PhaseDrift)     = d.u★
relaxation_time(d::PhaseDrift) = 1 / abs(2 * d.a1 * cos(2 * d.u★))
observable(d::PhaseDrift, u)   = cos(u + d.x_offset) / cos(d.u★ + d.x_offset)

"""
    simulate_phase(; a1, a0, sigma, x_offset, θ, σ, tspan, saveat, kwargs...)

Pétrélis et al. (2009) phase model du = (a0 + a1 sin 2u) dt + ḡ ζ dt with ḡ = `sigma`
and colored noise ζ (θ = 0: white noise, which with σ = 0.5 is the original model
du = (…) dt + sigma dW). Default parameters as in `Svalinn.simulate_P09`; times in Ma
(1 time unit = 1 Myr). Returns the normalized dipole in a dataset named `:P09`.
"""
function simulate_phase(; a1 = -185.0, a0 = 0.9 * a1, sigma = 0.2 * sqrt(abs(a1)),
                          x_offset = 0.3, θ = 0.0, σ = nothing, kwargs...)
    return simulate_colored_sde(PhaseDrift(a0, a1, x_offset); ḡ = sigma, θ = θ,
                                σ = _default_σ(θ, σ), name = :P09, kwargs...)
end

"""
    model_relaxation_rate(model) -> 1/τ

Relaxation rate (Myr⁻¹) around the stable state for the default parameters of `model`,
used for the initial guess of the σ(θ) calibration.
"""
function model_relaxation_rate(model::Symbol)
    model === :Quartic && return 1 / relaxation_time(QuarticDoubleWell(100.0, 5.23e22))
    model === :P09     && return 1 / relaxation_time(PhaseDrift(0.9 * -185.0, -185.0, 0.3))
    p = _logistic_p(model)
    p === nothing || return 1 / relaxation_time(GenLogisticWell(100.0, 5.23e22, p))
    throw(ArgumentError("Unknown model :$model"))
end

# --------------------------------------------------------------------------------------
# Drop-in replacements for Svalinn's `simulate` and `simulate_chrons`
# --------------------------------------------------------------------------------------
"""
    simulate_model(; model, h0 = 0.5, kwargs...)

Like `Svalinn.simulate`, but also accepts `model = :Quartic`, `model = :P09` and
`model = Symbol("Logistic_p<p>")` (colored noise versions above). Any other model is passed
to `Svalinn.simulate`.
"""
function simulate_model(; model::Symbol, h0 = 0.5, kwargs...)
    model === :Quartic && return simulate_quartic(; h0 = h0, kwargs...)
    model === :P09     && return simulate_phase(; h0 = h0, kwargs...)
    p = _logistic_p(model)
    p === nothing || return simulate_genlogistic(; p = p, h0 = h0, name = model, kwargs...)
    return simulate(; model = model, h0 = h0, kwargs...)
end

"""
    simulate_chrons_model(; model, tspan, burnin, polarity, min_length, kwargs...)

Same as `Svalinn.simulate_chrons`, but simulating through `simulate_model`.
"""
function simulate_chrons_model(; model::Symbol, tspan = (-2.0, 0.0), burnin::Float64 = 0.0,
                                 polarity::Symbol = :normal, min_length::Real = 0.0, kwargs...)
    padded_tspan = (tspan[1] - burnin, tspan[2])
    ds = simulate_model(; model = model, tspan = padded_tspan,
                        saveat = [padded_tspan[1], padded_tspan[2]],
                        detect_reversals = true, kwargs...)

    all_chrons = chrons(ds; polarity = polarity, min_length = min_length)
    keep       = findall(>=(tspan[1]), all_chrons.start)
    if !isempty(all_chrons.stop) && all_chrons.stop[end] == ds.time[end]
        keep = filter(!=(length(all_chrons.start)), keep)
    end
    return PolarityDataset(ds.name, all_chrons.start[keep], all_chrons.stop[keep], polarity)
end

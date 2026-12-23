# ======================================================================================
# Davis et al. (2021): bistable dipole driven by colored (Ornstein–Uhlenbeck) noise.
# The drift is defined here; the numerical solver lives in src/sde/.
# ======================================================================================

"""
    LogisticDoubleWell(γ, X̄) <: AbstractDrift{1}

Drift of the Davis et al. (2021) model,

```math
v(X) = -\\gamma \\frac{X}{\\bar{X}}\\left(|X| - \\bar{X}\\right),
```

with stable equilibria at ``\\pm\\bar{X}`` and relaxation rate ``\\gamma``. For ``X > 0``
(and by odd symmetry for ``X < 0``), ``dX/dt = v(X)`` is the logistic equation, so its
flow is known in closed form (`drift_flow` is exact).
"""
struct LogisticDoubleWell <: AbstractDrift{1}
    γ  :: Float64
    X̄  :: Float64
end

drift(d::LogisticDoubleWell, x)     = -d.γ * (x / d.X̄) * (abs(x) - d.X̄)
equilibrium(d::LogisticDoubleWell)  = d.X̄
relaxation_time(d::LogisticDoubleWell) = 1 / d.γ

"""
    drift_flow(d::LogisticDoubleWell, x, h) -> x(h)

Exact solution of ``dx/dt = v(x)`` over an interval of length ``h``. For ``x > 0`` (and,
by the odd symmetry of ``v``, for ``y = |x|`` when ``x < 0``) this is the logistic ODE

```math
\\frac{dy}{dt} = \\gamma\\, y \\left(1 - \\frac{y}{\\bar{X}}\\right),
\\qquad
y(t) = \\frac{\\bar{X}\\, y_0\\, e^{\\gamma t}}{\\bar{X} + y_0 \\left(e^{\\gamma t} - 1\\right)}.
```

The flow never crosses zero.
"""
function drift_flow(d::LogisticDoubleWell, x::Float64, h::Float64)
    x == 0.0 && return 0.0
    s  = sign(x)
    y0 = abs(x)
    E  = exp(d.γ * h)
    return s * (d.X̄ * y0 * E) / (d.X̄ + y0 * (E - 1))
end

"""
    simulate_Davis2021(; γ, X̄, ḡ, θ, σ, tspan, saveat, X0, z0, seed,
                         detect_reversals, criterion, h0, dt)
        -> SynthesisDataset{SignedPaleointensity}

Simulate the Davis et al. (2021) stochastic bistable dipole model with colored
(Ornstein–Uhlenbeck) noise.  Returns a `SynthesisDataset{SignedPaleointensity}`
named `:Davis2021` whose values are ``X(t)/\\bar{X}`` (normalized so equilibria
sit at ±1).

The augmented system is:

```math
\\begin{aligned}
dX &= \\left[-\\gamma \\frac{X}{\\bar{X}}\\left(|X| - \\bar{X}\\right) + \\bar{g}\\,\\zeta\\right] dt, \\\\
d\\zeta &= -\\frac{\\zeta}{\\theta}\\, dt + \\sqrt{\\frac{2\\sigma}{\\theta}}\\, dW,
\\end{aligned}
```

where ``X`` has stable equilibria at ``\\pm\\bar{X}``, ``\\zeta`` is an OU process
with stationary variance ``\\sigma`` and correlation time ``\\theta``, and
``\\bar{g} = \\sqrt{2D}`` if ``D`` is the diffusivity.

For `θ = 0.0`, the ``\\zeta`` state is dropped entirely and `X` instead solves the
directly white-noise-driven SDE

```math
dX = \\left[-\\gamma \\frac{X}{\\bar{X}}\\left(|X| - \\bar{X}\\right)\\right] dt
     + \\bar{g}\\sqrt{2\\sigma}\\, dW,
```

i.e. the small-correlation-time limit of the system above, with `σ` here playing the
role of the limiting product ``\\theta\\sigma`` (see the `σ` argument below).

The model is `simulate_colored_sde` with drift `LogisticDoubleWell(γ, X̄)`; see there for
the integrator (Strang splitting with the exact logistic drift flow and the exact OU
update of [Gillespie_1996](@citet)).

# Arguments
- `γ`      : relaxation rate in Myr⁻¹ (default `100.0`)
- `X̄`      : equilibrium dipole moment (default `5.23e22`)
- `ḡ`      : OU–dipole coupling ``\\bar{g} = \\sqrt{2D}`` (default `√(6.8e46)`)
- `θ`      : OU correlation time in Myr (default `0.5e-3`, i.e. 0.5 kyr). `θ = 0.0`
             selects the white-noise limit.
- `σ`      : stationary variance of the OU process (default `1/(2θ)`, so that
             ``\\theta\\sigma = 0.5``). When `θ = 0.0`, `σ` is instead interpreted as
             the limiting product ``\\theta\\sigma`` and defaults to `0.5`, so both
             defaults give the same white-noise-equivalent intensity.
- `tspan`  : time span in Ma, negative = past (default `(-2.0, 0.0)`)
- `saveat` : output step in Ma (default `0.001`, i.e. 1 kyr), or a vector of times
- `X0`     : initial ``X``; defaults to ``+\\bar{X}``
- `z0`     : initial ``\\zeta``; defaults to a draw from ``\\mathcal{N}(0,\\sigma)``
             (ignored when `θ = 0.0`)
- `seed`   : integer random seed (`nothing` = no seeding)
- `detect_reversals` : if `true`, detect polarity reversals on the internal fine grid
                   and store their times (Ma) in the returned dataset's `reversals` field
- `criterion` : `:zero_crossing` or `:Gammaitoni1998` (default; hysteresis with
                threshold `h0`, see `reversal_callback`)
- `h0`        : threshold for `criterion = :Gammaitoni1998`, in units of ``X/\\bar{X}``.
                No default here; the `simulate` dispatcher supplies `h0 = 0.5`.
- `dt`        : internal integration step in Ma (default `0.01/γ`, i.e. 1% of the
                deterministic relaxation time). This is a maximum: each interval between
                consecutive `saveat` times is split into equal steps no longer than `dt`.
"""
function simulate_Davis2021(;
    γ      :: Float64 = 100.0, # Myr^{-1} = 0.1 kyr{-1}
    X̄      :: Float64 = 5.23e22,
    ḡ      :: Float64 = sqrt(680 * 1e44),
    θ      :: Float64 = 0.5 / 1000, # Myr
    σ      :: Union{Float64, Nothing} = nothing,
    tspan              = (-2.0, 0.0),
    saveat             = 0.001,
    X0     :: Union{Nothing, Real} = nothing,
    z0     :: Union{Nothing, Real} = nothing,
    seed   :: Union{Nothing, Integer} = nothing,
    detect_reversals :: Bool = false,
    criterion :: Symbol = :Gammaitoni1998,
    h0 = nothing,
    dt :: Union{Nothing, Real} = nothing,
)
    θ >= 0.0 || error("θ must be nonnegative.")
    dt = isnothing(dt) ? 0.01 / γ : Float64(dt)

    σ = if isnothing(σ)
        θ == 0.0 ? 0.5 : 1 / (2 * θ)
    else
        σ
    end

    return simulate_colored_sde(LogisticDoubleWell(γ, X̄); ḡ = ḡ, θ = θ, σ = σ,
        tspan = tspan, saveat = saveat, dt = dt, X0 = X0, z0 = z0, seed = seed,
        detect_reversals = detect_reversals, criterion = criterion, h0 = h0,
        name = :Davis2021)
end

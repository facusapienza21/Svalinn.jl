# ======================================================================================
# Noise: interface for the stochastic forcing of an SDE
#
#     dX = v(X) dt + g η dt     (η: OU process, or white noise in the limit θ → 0)
#
# Notation follows Sapienza et al. (Memory paper): coupling g, noise level σ (standard
# deviation of η) and correlation time θ. The noise adds a forcing of dimension D to dX,
# carried by the type: `AbstractNoise{D}`. Only scalar noise (D = 1) exists for now.
#
# This file declares the noise models. Their numerical increments (`noise_step`) live in
# sde/noise_kernels.jl.
# ======================================================================================

"""
    AbstractNoise{D}

Supertype for the stochastic forcing of an SDE whose state has dimension `D`.

Required methods:
- `initial_noise_state(n, rng)` : draw of the internal noise state at the initial time
                                  (from its stationary law; `0.0` if there is none)
- `noise_step(n, ζ, Δt, rng)`   : exact increment over a step `Δt`, returning the new
                                  internal state and the kick added to `X`
                                  (see sde/noise_kernels.jl)
"""
abstract type AbstractNoise{D} end

"""
    OUNoise(; σ, θ, g = 1.0) <: AbstractNoise{1}
    OUNoise(g, σ², θ)

Additive colored noise: the forcing ``g\\, η_t\\, dt`` in

```math
dX_t = v(X_t)\\, dt + g\\, η_t\\, dt,
```

where ``η_t`` is a stationary Ornstein–Uhlenbeck process with noise level `σ` (standard
deviation) and correlation time `θ`:

```math
\\mathbb{E}[η_t] = 0, \\qquad \\mathbb{E}[η_t η_s] = σ^2 e^{-|t - s|/θ}, \\qquad
dη_t = -\\frac{η_t}{θ}\\, dt + \\sqrt{\\frac{2σ^2}{θ}}\\, dW_t.
```

**Interpretation.** ``η_t`` has continuous paths, so the equation for ``X_t`` is a random
ODE: its forcing is an ordinary (Riemann) integral and needs no stochastic calculus. The
OU equation has a constant diffusion coefficient, so its Itô and Stratonovich forms
coincide.

With constant `g`, only the product `gσ` enters the dynamics of ``X_t``: never treat `g`
and `σ` as two free parameters.

The struct stores the variance `σ²`. The keyword constructor takes `σ`; the positional
constructor `OUNoise(g, σ², θ)` takes the variance.

# Fields
- `g`  : coupling of the noise to `X`
- `σ²` : stationary variance of ``η_t``
- `θ`  : correlation time (> 0)
"""
struct OUNoise <: AbstractNoise{1}
    g  :: Float64
    σ² :: Float64
    θ  :: Float64

    function OUNoise(g::Real, σ²::Real, θ::Real)
        θ > 0  || throw(ArgumentError("OUNoise: θ must be > 0 (use WhiteNoise for θ = 0), got θ = $θ"))
        σ² > 0 || throw(ArgumentError("OUNoise: σ² must be > 0, got σ² = $σ²"))
        return new(Float64(g), Float64(σ²), Float64(θ))
    end
end

OUNoise(; σ::Real, θ::Real, g::Real = 1.0) = OUNoise(g, σ^2, θ)

"""
    WhiteNoise(; D, g = 1.0) <: AbstractNoise{1}
    WhiteNoise(g, D)

Additive white noise: the forcing in

```math
dX_t = v(X_t)\\, dt + g \\sqrt{2D} \\circ dW_t,
```

with noise intensity `D` (the diffusivity of ``X_t`` when `g = 1`). It is the limit
θ → 0 of `OUNoise` with ``σ^2 θ → D``, since ``\\int_{-\\infty}^{\\infty}
\\mathbb{E}[η_t η_0]\\, dt = 2σ^2θ``.

**Interpretation.** Stratonovich (``\\circ``), because that is the limit of colored noise
(Wong–Zakai theorem; see Gardiner, 2009). For constant `g`, the Itô and Stratonovich
forms coincide.

With constant `g`, only the product ``g^2 D`` enters the dynamics of ``X_t``.

# Fields
- `g` : coupling of the noise to `X`
- `D` : noise intensity (> 0)
"""
struct WhiteNoise <: AbstractNoise{1}
    g :: Float64
    D :: Float64

    function WhiteNoise(g::Real, D::Real)
        D > 0 || throw(ArgumentError("WhiteNoise: D must be > 0, got D = $D"))
        return new(Float64(g), Float64(D))
    end
end

WhiteNoise(; D::Real, g::Real = 1.0) = WhiteNoise(g, D)

"""
    initial_noise_state(n::AbstractNoise, rng) -> ζ₀

Initial value of the internal noise state: a draw of ``η_0 \\sim \\mathcal{N}(0, σ^2)``,
the stationary law, for `OUNoise`; `0.0` for `WhiteNoise`, which has no internal state.
"""
initial_noise_state(n::OUNoise, rng::AbstractRNG)    = sqrt(n.σ²) * randn(rng)
initial_noise_state(::WhiteNoise, ::AbstractRNG)     = 0.0

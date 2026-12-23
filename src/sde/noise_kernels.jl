# ======================================================================================
# Noise kernels: exact increments of the stochastic forcing over a step of any length.
#
# Colored noise (θ > 0): ζ is an Ornstein–Uhlenbeck process, so over any step the pair
# (ζ_{t+δt}, ∫ζ ds) is EXACTLY jointly Gaussian (Gillespie, 1996) and is sampled from its
# closed-form moments, instead of numerically resolving ζ's own fast dynamics (eigenvalue
# -1/θ). White noise (θ = 0): the increment is Gaussian with variance 2σ·δt.
# ======================================================================================

"""
    _ou_bracket(u) -> Float64

Dimensionless bracket in the variance of the OU integral (see `_exact_ou_step`),

```math
\\Sigma_{22} = c\\,\\theta^3\\, b\\!\\left(\\frac{\\delta t}{\\theta}\\right),
\\qquad
b(u) = u - 2\\left(1 - e^{-u}\\right) + \\frac{1}{2}\\left(1 - e^{-2u}\\right).
```

For small ``u`` the terms of the closed form are ``O(1)`` but cancel down to ``O(u^3)``,
so in floating point the closed form loses all precision (and can turn negative). For
``u < 10^{-3}`` the Taylor series

```math
b(u) = \\frac{u^3}{3} - \\frac{u^4}{4} + \\frac{7 u^5}{60} + O(u^6)
```

is used instead; the omitted terms are below ``10^{-18}``.
"""
function _ou_bracket(u::Float64)
    if u < 1e-3
        return u^3 / 3 - u^4 / 4 + 7 * u^5 / 60
    else
        α = exp(-u)
        return u - 2 * (1 - α) + (1 - α^2) / 2
    end
end

"""
    _exact_ou_step(ζ::Float64, δt::Float64, θ::Float64, c::Float64,
                   rng = Random.default_rng()) -> (ζ_next, ΔI)

Exact update over a step `δt` of an OU process ``\\zeta_t`` described by the SDE

```math
d\\zeta_t = -\\frac{\\zeta_t}{\\theta}\\, dt + \\sqrt{c}\\, dW_t,
```

together with its integral ``I_t = \\int_0^t \\zeta_s\\, ds`` [Gillespie_1996](@cite).
For any ``\\delta t > 0``, the pair ``(\\zeta_{t+\\delta t}, I_{t+\\delta t})`` conditional
on ``(\\zeta_t, I_t)`` is normal, ``\\mathcal{N}(\\mu, \\Sigma)``, with
``\\alpha = e^{-\\delta t / \\theta}`` and

```math
\\mu =
\\begin{pmatrix}
\\alpha\\, \\zeta_t \\\\
I_t + \\theta\\, (1 - \\alpha)\\, \\zeta_t
\\end{pmatrix},
\\qquad
\\Sigma =
\\begin{pmatrix}
\\dfrac{c\\theta}{2} \\left(1 - \\alpha^2\\right) & \\dfrac{c\\theta^2}{2} (1 - \\alpha)^2 \\\\[1ex]
\\dfrac{c\\theta^2}{2} (1 - \\alpha)^2 &
c\\theta^3 \\left[\\dfrac{\\delta t}{\\theta} - 2(1 - \\alpha) + \\dfrac{1}{2}\\left(1 - \\alpha^2\\right)\\right]
\\end{pmatrix}.
```

The update is then

```math
\\begin{pmatrix} \\zeta_{t+\\delta t} \\\\ I_{t+\\delta t} \\end{pmatrix} = \\mu + L\\, n,
\\qquad
L =
\\begin{pmatrix}
\\sqrt{\\Sigma_{11}} & 0 \\\\
\\Sigma_{12} / \\sqrt{\\Sigma_{11}} & \\sqrt{\\Sigma_{22} - \\Sigma_{12}^2 / \\Sigma_{11}}
\\end{pmatrix},
```

where ``n = (n_1, n_2)`` are two independent standard normals and ``L`` is the Cholesky
factor of ``\\Sigma = L L^\\top``. That is, ``\\zeta_{t+\\delta t}`` is drawn from its
marginal distribution and ``I_{t+\\delta t}`` from its distribution conditional on
``\\zeta_{t+\\delta t}``; the shared ``n_1`` carries their correlation.

``\\Sigma_{22}`` is computed as ``c\\theta^3\\, b(\\delta t / \\theta)`` with
`_ou_bracket`, which avoids catastrophic cancellation in the closed form when
``\\delta t \\ll \\theta``.

That is, ζ_{t+δt} is drawn from its marginal distribution and I_{t+δt} from its
distribution conditional on ζ_{t+δt}; the shared n₁ carries their correlation.

Σ₂₂ is computed as cθ³ ⋅ `_ou_bracket(δt / θ)`, which avoids catastrophic cancellation
in the closed form when δt ≪ θ.

Returns ζ_{t+δt} and the increment ΔI = I_{t+δt} - I_t (independent of I_t). The two
standard normals are drawn from `rng`, n₁ first.

# References
- Gillespie, D. T. (1996). Exact numerical simulation of the Ornstein–Uhlenbeck process
  and its integral. *Physical Review E*, 54(2), 2084–2091.
  https://doi.org/10.1103/PhysRevE.54.2084
"""
function _exact_ou_step(ζ::Float64, δt::Float64, θ::Float64, c::Float64,
                        rng::AbstractRNG = Random.default_rng())
    α = exp(-δt / θ)

    # Mean of (ζ_{t+δt}, ΔI)
    μ_ζ = ζ * α
    μ_I = θ * ζ * (1 - α)

    # Covariance Σ
    Σ11 = (c * θ / 2) * (1 - α^2)
    Σ12 = (c * θ^2 / 2) * (1 - α)^2
    Σ22 = c * θ^3 * _ou_bracket(δt / θ)

    # Cholesky factor L of Σ
    L11 = sqrt(Σ11)
    L21 = Σ12 / L11
    L22 = sqrt(max(Σ22 - L21^2, 0.0))   # clamp tiny negative roundoff

    n1, n2 = randn(rng), randn(rng)
    ζ_next = μ_ζ + L11 * n1
    ΔI     = μ_I + L21 * n1 + L22 * n2

    return ζ_next, ΔI
end

"""
    _white_noise_step(δt::Float64, σ::Float64, rng = Random.default_rng()) -> ΔI

Increment over a step `δt` of the white-noise limit of the OU integral, with `σ` the
limiting product ``\\theta\\sigma``: ``\\Delta I \\sim \\mathcal{N}(0,\\, 2\\sigma\\,\\delta t)``.
"""
_white_noise_step(δt::Float64, σ::Float64, rng::AbstractRNG = Random.default_rng()) =
    sqrt(2σ * δt) * randn(rng)

# --------------------------------------------------------------------------------------
# noise_step: one exact step of a noise model (dynamics/noise.jl)
# --------------------------------------------------------------------------------------

"""
    noise_step(n::AbstractNoise, ζ, Δt, rng) -> (ζ_next, kick)

Exact increment of the noise `n` over a step `Δt`, from internal state `ζ`. Returns the
new internal state and the kick added to `X` in the noise part of the splitting:

- `OUNoise`    : `kick = g ⋅ ∫_t^{t+Δt} η_s ds`, sampled jointly with `η_{t+Δt}`
                 (`_exact_ou_step`, Gillespie, 1996).
- `WhiteNoise` : `kick = g ⋅ √(2D) ΔW`; the internal state stays `ζ` (unused).
"""
function noise_step(n::OUNoise, ζ::Float64, Δt::Float64, rng::AbstractRNG)
    c = 2 * n.σ² / n.θ               # diffusion constant of dη = -η/θ dt + √c dW
    ζ_next, ΔI = _exact_ou_step(ζ, Δt, n.θ, c, rng)
    return ζ_next, n.g * ΔI
end

function noise_step(n::WhiteNoise, ζ::Float64, Δt::Float64, rng::AbstractRNG)
    return ζ, n.g * _white_noise_step(Δt, n.D, rng)
end

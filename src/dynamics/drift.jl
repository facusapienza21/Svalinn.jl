# ======================================================================================
# Drift: interface for the deterministic part v(X) of an SDE
#
#     dX = v(X) dt + g η dt     (η: OU process, or white noise in the limit θ → 0)
#
# The state X has dimension D, carried by the type: `AbstractDrift{D}`. Only scalar
# models (D = 1) exist for now; the defaults below that need a scalar state are defined
# for `AbstractDrift{1}` only.
#
# A new model defines a subtype of `AbstractDrift{D}` and, at minimum, methods for `drift`
# and `equilibrium`. The solver (`simulate_colored_sde`) only uses the flow of the
# deterministic part, `drift_flow`; by default this is computed with RK4, and a model with
# a closed-form flow should override it (see `LogisticDoubleWell` in models/Davis2021.jl).
#
# Example:
#
#     struct MyDrift <: Svalinn.AbstractDrift{1}
#         a :: Float64
#     end
#     Svalinn.drift(d::MyDrift, x)     = -d.a * x * (x^2 - 1)
#     Svalinn.equilibrium(d::MyDrift)  = 1.0
# ======================================================================================

"""
    AbstractDrift{D}

Supertype for the drift ``v(X)`` of an SDE with state `X` of dimension `D`. Scalar drifts
(`D = 1`) are solved by `simulate_colored_sde`.

Required methods:
- `drift(d, x)`        : the drift ``v(x)``
- `equilibrium(d)`     : positive stable equilibrium ``x^*``; trajectories are returned
                         normalized by it, and it is the default initial condition

Optional methods:
- `drift_flow(d, x, h)`  : solution at time ``h`` of ``dx/dt = v(x)`` from ``x``
                           (default: RK4)
- `relaxation_time(d)`   : deterministic relaxation time around the equilibrium; sets the
                           default integration step (default: ``1/|v'(x^*)|``, numerically)
- `observable(d, x)`     : dipole returned and used for reversal detection
                           (default: x / equilibrium(d), so equilibria sit at ±1)

The defaults of `relaxation_time` and `observable` are defined for `D = 1` only.

# Examples
A cubic double well ``v(x) = a\\, x \\left(1 - x^2/\\bar{x}^2\\right)``, with stable
equilibria at ``\\pm \\bar{x}``. Define the type and the two required methods (extend
them with the `Svalinn.` prefix):
```julia
using Svalinn, Random

struct CubicDoubleWell <: AbstractDrift{1}
    a :: Float64    # rate (Myr⁻¹)
    x̄ :: Float64    # position of the wells
end
Svalinn.drift(d::CubicDoubleWell, x)    = d.a * x * (1 - (x / d.x̄)^2)
Svalinn.equilibrium(d::CubicDoubleWell) = d.x̄

d = CubicDoubleWell(100.0, 1.0)
Svalinn.relaxation_time(d)              # 1/|v'(x̄)| = 1/(2a) = 0.005 Myr (default, numerical)
```
The optional methods take their defaults (RK4 flow, numerical relaxation time,
observable ``x/\\bar{x}``). Simulate it with colored noise over the last 2 Myr:
```julia
θ  = 0.5e-3                                     # correlation time (Myr)
n  = OUNoise(; σ = sqrt(1 / (2θ)), θ = θ, g = 5.0)
ds = simulate_colored_sde(d, n; tspan = (-2.0, 0.0), saveat = 1e-3, rng = Xoshiro(1),
                          detect_reversals = true, h0 = 0.5)
ds.reversals                                    # times of the reversals (Myr)
```
"""
abstract type AbstractDrift{D} end

"""
    observable(d::AbstractDrift{1}, x) -> dipole

Dipole associated with the state `x`: what the solver returns at the `saveat` times and
what reversal detection is applied to. The default is `x / equilibrium(d)`, so that the
stable states of an odd drift sit at ``\\pm 1``. Override it when the state is not the dipole
itself (e.g. a phase, see `PhaseDrift`).
"""
observable(d::AbstractDrift{1}, x) = x / equilibrium(d)

"""
    drift(d::AbstractDrift, x) -> v(x)

Drift of the SDE. Must be defined for every subtype of `AbstractDrift`.
"""
function drift end

"""
    equilibrium(d::AbstractDrift) -> x* > 0

Positive stable equilibrium ``x^*`` of `drift(d, ⋅)`. Used to normalize the returned
trajectory (so that equilibria sit at ``\\pm 1`` when the drift is odd) and as the default
initial condition.
Must be defined for every subtype of `AbstractDrift`.
"""
function equilibrium end

"""
    relaxation_time(d::AbstractDrift{1}) -> τ

Deterministic relaxation time around the positive equilibrium ``x^*``,
``\\tau = 1/|v'(x^*)|``. The default computes ``v'(x^*)`` by central differences; override
it when known in closed form.
"""
function relaxation_time(d::AbstractDrift{1})
    x = equilibrium(d)
    ε = 1e-6 * abs(x)
    return 1 / abs((drift(d, x + ε) - drift(d, x - ε)) / (2ε))
end

"""
    drift_flow(d::AbstractDrift, x, h) -> x(h)

Solution at time ``h`` of the deterministic ODE ``dx/dt = v(x)`` started at ``x``. Used
for the drift half-steps of the Strang splitting in `simulate_colored_sde`.

The default uses classical RK4 with sub-steps no longer than `relaxation_time(d) / 20`.
The splitting half-steps are much shorter than that, so this is normally a single RK4 step
with error ``O\\left((h/\\tau)^5\\right)``. Override it when the flow is known in closed
form.
"""
function drift_flow(d::AbstractDrift, x, h)
    n  = max(1, ceil(Int, abs(h) / (relaxation_time(d) / 20)))
    δ  = h / n
    for _ in 1:n
        k1 = drift(d, x)
        k2 = drift(d, x + δ / 2 * k1)
        k3 = drift(d, x + δ / 2 * k2)
        k4 = drift(d, x + δ * k3)
        x += δ / 6 * (k1 + 2k2 + 2k3 + k4)
    end
    return x
end

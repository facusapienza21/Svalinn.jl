"""
    simulate_DW(; γ, x̄, σ, tspan, saveat, dt, seed, detect_reversals, criterion, h0)
        -> SynthesisDataset{SignedPaleointensity}

Simulate the double-well dipole model driven by white noise,

```math
dx = -\\gamma \\frac{x}{\\bar{x}}\\left(|x| - \\bar{x}\\right) dt + \\sqrt{2\\sigma}\\, dW,
```

with stable equilibria at ``\\pm\\bar{x}``. This is the drift of the
[Davis_Buffett_2021](@citet) model (`LogisticDoubleWell`) with white instead of colored
noise, i.e. the ``\\theta = 0`` limit of `simulate_Davis2021`. Parameters are given per
kyr; times (`tspan`, `saveat`, `dt`) are in Ma. Returns ``x/\\bar{x}`` (equilibria at
``\\pm 1``) in a `SynthesisDataset` named `:DW`.

Solved with `simulate_colored_sde` (``\\theta = 0``): Strang splitting with the exact
logistic drift flow and exact Gaussian noise increments.

# Arguments
- `γ`      : relaxation rate in kyr⁻¹ (default `0.1`)
- `x̄`      : equilibrium dipole moment in A m² (default `5.23e22`)
- `σ`      : diffusivity per kyr, noise amplitude ``\\sqrt{2\\sigma}`` (default `0.34e44`)
- `tspan`  : time span in Ma, negative = past (default `(-2.0, 0.0)`)
- `saveat` : output step in Ma (default `0.001`, i.e. 1 kyr), or a vector of times
- `dt`     : maximum integration step in Ma (default `0.01` relaxation times)
- `seed`   : integer random seed (`nothing` = no seeding)
- `detect_reversals` : if `true`, detect polarity reversals and store their times (Ma)
                   in the returned dataset's `reversals` field
- `criterion` : `:zero_crossing` or `:Gammaitoni1998` (default; hysteresis with
                threshold `h0`, see `reversal_callback`)
- `h0`        : threshold for `criterion = :Gammaitoni1998`, in units of ``x/\\bar{x}``
"""
function simulate_DW(;
    γ::Float64      = 0.1,      # kyr^{-1}
    x̄::Float64      = 5.23e22,  # A m^2
    σ::Float64      = 0.34e44,  # per kyr
    tspan           = (-2.0, 0.0),
    saveat          = 0.001,
    dt              = nothing,
    seed            = nothing,
    detect_reversals::Bool = false,
    criterion::Symbol = :Gammaitoni1998,
    h0 = nothing,
    )
    # Per kyr → per Myr: γ scales by 10³, and the white-noise variance rate 2σ by 10³.
    # simulate_colored_sde at θ = 0 has noise ḡ√(2σ_w) dW; take σ_w = 0.5, ḡ = √(2σ⋅10³).
    return simulate_colored_sde(LogisticDoubleWell(1000γ, x̄); ḡ = sqrt(2σ * 1000),
        θ = 0.0, σ = 0.5, tspan = tspan, saveat = saveat, dt = dt, seed = seed,
        detect_reversals = detect_reversals, criterion = criterion, h0 = h0, name = :DW)
end

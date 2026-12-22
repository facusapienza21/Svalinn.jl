"""
    simulate(; model = :G12, kwargs...) -> SynthesisDataset

Simulate the axial dipole with `model` and return a `SynthesisDataset` of its observable
(with the reversal times when `detect_reversals = true`). Supported models:

- `:Davis2021` : DB21, bistable dipole with colored (OU) noise (`simulate_Davis2021`)
- `:DW`        : double well with white noise (`simulate_DW`)
- `:P09`       : stochastic phase model of Pétrélis et al. (2009) (`simulate_P09`)
- `:G12`       : three-component deterministic model of Gissinger (2012) (`simulate_G12`)

All other keyword arguments are forwarded to the model function (see its docstring).
`saveat` accepts either a scalar (uniform spacing) or a vector of specific time points.
`h0` is the default threshold used by `criterion = :Gammaitoni1998` when
`detect_reversals = true` (see `reversal_callback`). `maxiters` (default `100_000`,
forwarded via `kwargs`, not used by `:Davis2021`) is the ODE/SDE solver's iteration
budget — a long `tspan` can exhaust it and abort the solve early (`retcode != :Success`,
reported via `@warn`); raise `maxiters` if that happens.
"""
function simulate(;
    model::Symbol = :G12,
    h0 = 0.5,
    kwargs...,
    )

    if model === :G12
        return simulate_G12(; h0 = h0, kwargs...)
    elseif model === :P09
        return simulate_P09(; h0 = h0, kwargs...)
    elseif model === :DW
        return simulate_DW(; h0 = h0, kwargs...)
    elseif model === :Davis2021
        return simulate_Davis2021(; h0 = h0, kwargs...)
    else
        throw(ArgumentError("Unknown model :$model. Supported models: :Davis2021, :DW, :P09, :G12"))
    end
end
# Run with:
#
#   julia --project=examples examples/tests/compare_current_solver_statistics.jl
#
# Follow-up to exact_ou_noise_test.jl: that script's T4 Part B showed the CURRENT solver
# (simulate_Davis2021, LambaEM) either hitting maxiters before finishing, or — once you
# divide by the span it ACTUALLY reached rather than the nominal one — reporting a
# reversal rate up to ~40x too high at small θ. Those runs used a modest maxiters budget
# (2e6) chosen to be fast, which is why several got truncated. This script gives the
# current solver a MUCH larger maxiters budget (1e8) and reports fully non-truncated
# statistics at each θ, then compares directly against the exact-noise-increment scheme
# (same physical parameters, same seed) to answer: does the current solver reproduce the
# same reversal-rate statistics once it's allowed to actually finish?
#
# Does not modify any existing solver code.

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Svalinn
using Random
using Plots
using LaTeXStrings

default(fontfamily = "Computer Modern")
figure_dir = joinpath(@__DIR__, "figures")
mkpath(figure_dir)

# --- Minimal copy of the exact-noise-scheme machinery (see exact_ou_noise_test.jl for
# the full derivation/documentation) — duplicated rather than `include`d so this script
# doesn't also re-run that file's whole T1-T4 test suite. ---
v(x::Float64, γ::Float64, x0::Float64) = -γ * (x / x0) * (abs(x) - x0)

function drift_flow(x::Float64, h::Float64, γ::Float64, x0::Float64)
    x == 0.0 && return 0.0
    s  = sign(x)
    y0 = abs(x)
    E  = exp(γ * h)
    return s * (x0 * y0 * E) / (x0 + y0 * (E - 1))
end

function ou_bracket(h::Float64, θ::Float64)
    u = h / θ
    if u < 1e-3
        return θ * (u^3 / 3 - u^4 / 4 + 7 * u^5 / 60)
    else
        E1 = exp(-h / θ)
        E2 = E1 * E1
        return h - 2θ * (1 - E1) + (θ / 2) * (1 - E2)
    end
end

function ou_exact_step(η::Float64, h::Float64, θ::Float64, σ::Float64)
    E1 = exp(-h / θ)
    E2 = E1 * E1
    μ_I   = θ * η * (1 - E1)
    μ_η   = η * E1
    varI  = 2σ * θ * ou_bracket(h, θ)
    varη  = σ * (1 - E2)
    covIη = σ * θ * (1 - E1)^2
    z1, z2 = randn(), randn()
    sqrtVarI = sqrt(varI)
    I_h = μ_I + sqrtVarI * z1
    resid_var = max(varη - covIη^2 / varI, 0.0)
    η_next = μ_η + (covIη / sqrtVarI) * z1 + sqrt(resid_var) * z2
    return I_h, η_next
end

function simulate_exact_strang(; γ, x0, ḡ, θ, σ, h, nsteps, X0 = x0, seed = nothing)
    seed !== nothing && Random.seed!(seed)
    η = sqrt(σ) * randn()
    X = X0
    Xs = Vector{Float64}(undef, nsteps + 1)
    Xs[1] = X
    for n in 1:nsteps
        I_h, η_next = ou_exact_step(η, h, θ, σ)
        Xhalf = drift_flow(X, h / 2, γ, x0)
        Xss   = Xhalf + ḡ * I_h
        X     = drift_flow(Xss, h / 2, γ, x0)
        η = η_next
        Xs[n + 1] = X
    end
    return Xs
end

function count_reversals(x::AbstractVector{<:Real}, x0::Real; frac::Real = 0.8)
    thresh = frac * x0
    side = x[1] >= 0 ? 1 : -1
    confirmed = side
    n = 0
    for xi in x
        s = xi >= 0 ? 1 : -1
        if s != confirmed && abs(xi) >= thresh
            n += 1
            confirmed = s
        end
    end
    return n
end

# ------------------------------------------------------------------------------------
# Physical parameters: src/models/Davis2021.jl's own defaults, θσ=0.5 white-noise
# convention (same as exact_ou_noise_test.jl's T4 Part B) — so σ(θ) is IDENTICAL for
# both solvers at every θ tested.
# ------------------------------------------------------------------------------------
γ, X̄, ḡ = 100.0, 5.23e22, sqrt(680 * 1e44)
θσ_product_ref = 0.5
σ0_sq = ḡ^2 * 2 * θσ_product_ref
σ_of(θ) = σ0_sq / (2 * ḡ^2 * θ)

h_exact = min(0.05 / (5γ), 0.01 * X̄^2 / σ0_sq)   # fixed step for the exact scheme

# Per-θ (T, maxiters) budget for the CURRENT solver, chosen from direct calibration runs
# so every one of these completes the FULL span (no truncation) in well under ~3 min:
#   θ=0.0001 kyr: 0.02 Ma took 5.65s  -> use T=0.3 Ma  (~85s)
#   θ=0.001  kyr: 0.2  Ma took 5.68s  -> use T=1.0 Ma   (~28s)
#   θ=0.01/0.1/0.5 kyr: 1.0 Ma took <4s already (see exact_ou_noise_test.jl calibration)
θ_runs = [
    (θ_kyr = 0.5,    T_solver = 3.0, maxiters = 5_000_000),
    (θ_kyr = 0.1,    T_solver = 3.0, maxiters = 5_000_000),
    (θ_kyr = 0.01,   T_solver = 3.0, maxiters = 10_000_000),
    (θ_kyr = 0.001,  T_solver = 1.0, maxiters = 100_000_000),
    (θ_kyr = 0.0001, T_solver = 0.3, maxiters = 100_000_000),
]
T_exact = 40.0   # Ma; cheap for the exact scheme regardless of θ
plot_window = 0.2   # Ma; common trailing window shown for every θ (must be <= the
                     # smallest T_solver in `θ_runs`, currently 0.3 Ma)

println("Comparing simulate_Davis2021 (current solver) vs the exact-noise-increment " *
        "scheme, same γ=$γ, X̄=$X̄, ḡ=$(round(ḡ,sigdigits=6)), σ0²=$(round(σ0_sq,sigdigits=6)) " *
        "(θσ=$θσ_product_ref convention), same seed=7 at every θ.\n")

results = NamedTuple[]
panels = Plots.Plot[]
for row in θ_runs
    θ = row.θ_kyr / 1000
    σ = σ_of(θ)

    nsteps_exact = round(Int, T_exact / h_exact)
    Xe = simulate_exact_strang(; γ = γ, x0 = X̄, ḡ = ḡ, θ = θ, σ = σ, h = h_exact,
                                 nsteps = nsteps_exact, X0 = X̄, seed = 7)
    n_exact = count_reversals(Xe, X̄)
    rate_exact = n_exact / T_exact / 2

    t_solver = @elapsed ds = simulate(; model = :Davis2021, γ = γ, X̄ = X̄, ḡ = ḡ, θ = θ, σ = σ,
                  tspan = (-row.T_solver, 0.0), saveat = 0.001, seed = 7,
                  detect_reversals = true, criterion = :Gammaitoni1998, h0 = 0.8,
                  maxiters = row.maxiters)
    span_reached = last(ds.time) - first(ds.time)
    truncated = span_reached < 0.999 * row.T_solver
    n_solver = length(ds.reversals)
    rate_solver = n_solver / span_reached / 2

    ratio = rate_solver / rate_exact
    flag = truncated ? "  [STILL TRUNCATED at maxiters=$(row.maxiters): only $(round(span_reached,sigdigits=3))/$(row.T_solver) Ma]" : ""
    println("θ=$(row.θ_kyr) kyr:")
    println("    exact scheme:  n=$n_exact reversals over $T_exact Ma  -> rate=$(round(rate_exact,sigdigits=4)) per well per Ma")
    println("    current solver: n=$n_solver reversals over $(round(span_reached,sigdigits=4)) Ma ($(round(t_solver,digits=1))s)" *
            " -> rate=$(round(rate_solver,sigdigits=4)) per well per Ma$flag")
    println("    ratio (solver/exact) = $(round(ratio,sigdigits=4))\n")

    push!(results, (θ_kyr = row.θ_kyr, rate_exact = rate_exact, rate_solver = rate_solver,
                     ratio = ratio, truncated = truncated))

    # --- trajectory panel: common trailing window, both curves normalized to X/X̄,
    # plotted on a RELATIVE time axis (time before the end of each run) since the two
    # solvers' runs have independent absolute time spans. ---
    n_win = round(Int, plot_window / h_exact)
    Xe_win = Xe[(end - n_win):end] ./ X̄
    t_exact_rel = range(-plot_window, 0.0; length = n_win + 1)

    solver_mask = ds.time .>= (last(ds.time) - plot_window)
    t_solver_rel = ds.time[solver_mask] .- last(ds.time)
    X_solver_win = [val.value for val in ds.value[solver_mask]]

    panel = plot(t_exact_rel, Xe_win; color = :black, lw = 0.8, label = "exact scheme",
        xlabel = "Time before end (Ma)", ylabel = L"X/\bar{X}", ylims = (-1.3, 1.3),
        title = "θ=$(row.θ_kyr) kyr  (ratio=$(round(ratio,sigdigits=3)))", titlefontsize = 10,
        size = (500, 260), legend = :outertopright)
    plot!(panel, t_solver_rel, X_solver_win; color = :firebrick, lw = 0.8, label = "current solver")
    hline!(panel, [0.8, -0.8]; color = :gray, ls = :dot, lw = 0.6, label = false)
    push!(panels, panel)
end

println("="^70)
println("Summary")
println("="^70)
println(rpad("θ (kyr)", 10), rpad("exact rate", 14), rpad("solver rate", 14), rpad("ratio", 10), "truncated?")
for r in results
    println(rpad(string(r.θ_kyr), 10), rpad(string(round(r.rate_exact, sigdigits=4)), 14),
             rpad(string(round(r.rate_solver, sigdigits=4)), 14), rpad(string(round(r.ratio, sigdigits=4)), 10),
             r.truncated ? "yes" : "no")
end

# One combined figure, one panel per θ, stacked vertically — same single-file convention
# as the other combined summary figures in this package.
traj_fig = plot(panels...; layout = grid(length(panels), 1), size = (900, 260 * length(panels)),
                 plot_title = "Trajectories: exact scheme vs current solver (last $plot_window Ma of each run)",
                 plot_titlefontsize = 12)
savefig(traj_fig, joinpath(figure_dir, "solver_comparison_trajectories.pdf"))
println("\nSaved to $figure_dir/solver_comparison_trajectories.pdf")
display(traj_fig)

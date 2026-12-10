# Run with multiple threads for speed (each θ's calibration runs independently):
#
#   julia -t auto --project=examples examples/tests/other_models/Logistic_p1.5/calibrate_sigma_theta.jl
#
# Copy of examples/tests/calibrate_sigma_theta.jl for the model MODEL below (defined in
# ../models.jl). For each θ in the grid, find the σ that makes MODEL's mean chron length
# match the Davis2021 reference (θ₀ = 0.5 kyr, σ₀ = 1000), so that every model is compared
# at the same reversal rate. Writes data/sigma_calibration.txt in this folder.
#
# Differences with the Davis2021 script:
#   - the reference run (target mean chron length) is still Davis2021;
#   - θ = 0 is calibrated too (bisection on the product θσ), and the initial guess for
#     every θ > 0 is anchored at this model's own white-noise value:
#         σ_guess(θ) = (θσ)_white (1 + γθ) / θ,    γ = relaxation rate of MODEL.

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", "..", ".."))

const MODEL = Symbol("Logistic_p1.5")
include(joinpath(@__DIR__, "..", "models.jl"))

using Svalinn
using Statistics: mean
using Plots
using LaTeXStrings

default(fontfamily = "Computer Modern")

sim_age    = 10.0   # Ma, initial span for the reference run (grown until enough chrons)
sim_burnin = 1.0    # Ma

# Reversal-detection threshold for the :Gammaitoni1998 hysteresis criterion. Must match
# the one used by the tests (1_chron_length/main_run.jl uses h0 = 0.5).
h0 = 0.5

# Reference Davis2021 parameters (target mean chron length), and the relaxation rate γ of
# MODEL (sets the θ-dependence of the initial guess below).
θ₀ = 0.5 / 1000
σ₀ = 1 / (2θ₀)
γ  = model_relaxation_rate(MODEL)   # Myr^-1

# Initial bracket center for the bisection. It keeps the stationary variance of the
# linearized dynamics around a well, Var[x] ∝ σθ / (1 + γθ), equal to that of this
# model's white-noise limit; θσ_white is set once θ = 0 is calibrated (start: 0.5).
θσ_white = Ref(0.5)
σ_of_θ_guess(θ) = θ == 0.0 ? θσ_white[] : θσ_white[] * (1 + γ * θ) / θ

# θ grid: 19 log-spaced points between 0.1 and 100 kyr, dropping the first one. The
# θ = 0.0 (white-noise limit) row is calibrated first, separately (see below).
n_grid_calib = 19
θ_grid = (10 .^ range(log10(0.1), log10(100.0); length = n_grid_calib) ./ 1000)[2:end]
n_grid = length(θ_grid)

# n_chrons_calib sets the sampling noise floor on the measured mean chron length
# (relative error ~ 1/sqrt(n_chrons_calib) for an exponential-like duration
# distribution). tol must sit safely above that floor, or the bisection chases a target
# it can never reliably resolve and oscillates instead of converging.
n_chrons_calib = 10000    # ~1.4% sampling noise floor
tol            = 0.02    # accept within ±5% of the target mean chron length
max_iters      = 25
max_bracket_expansions = 6

"""
    simulate_mean_chron_length(; θ, σ, n_chrons, ...) -> (L, chrons_per_Ma)

Mean chron length `L` (Ma) of the first `n_chrons` normal chrons from a run grown until
it has that many, together with the average number of chrons per Ma over the run
(both polarities: twice the number of complete normal chrons per Ma, since normal and
reverse chrons alternate).

The run starts at `init_age` Ma and is doubled (from scratch, same seed) up to
`max_tries` times. If `σ` is small enough that reversals become too rare to reach
`n_chrons`, returns `(Inf, rate)` instead of erroring — a `σ` this small is
unambiguously "too small", and `Inf` lets `calibrate_sigma`'s bisection use that
directional information instead of crashing on it.

`L_cap`, if given, lets it bail out *early*: after each attempt, if the partial result
already has a mean chron length above `L_cap`, there's no need to keep doubling `age`
chasing a precise number for a σ that's already obviously too small.
"""
function simulate_mean_chron_length(; θ, σ, n_chrons, burnin, init_age = sim_age,
                                     growth = 2.0, max_tries = 10, seed = 1, L_cap = nothing,
                                     model = MODEL)
    age = init_age
    local pd
    for attempt in 1:max_tries
        pd = simulate_chrons_model(; model = model, tspan = (-age, 0.0), burnin = burnin,
                                    θ = θ, σ = σ, seed = seed, h0 = h0)
        rate = 2 * length(pd.start) / age
        length(pd.start) >= n_chrons && return (mean(chron_lengths(pd)[1:n_chrons]), rate)

        if L_cap !== nothing && !isempty(pd.start) && mean(chron_lengths(pd)) > L_cap
            return (Inf, rate)
        end

        age *= growth
    end
    return (Inf, 2 * length(pd.start) / (age / growth))
end

# Span needed to collect n_chrons normal chrons with mean length L (×2 since only normal
# chrons count, ×1.3 margin). The solver's step size does not depend on θ, so neither
# does this.
span_for(n_chrons, L) = 1.3 * 2 * n_chrons * L

# Reference run. Its initial span is sized from a short pilot run (500 chrons), so it
# does not depend on how many doublings `simulate_mean_chron_length` allows.
L_pilot, _ = simulate_mean_chron_length(; θ = θ₀, σ = σ₀, n_chrons = 500,
                                         burnin = sim_burnin, seed = 1, model = :Davis2021)
L_ref, rate_ref = simulate_mean_chron_length(; θ = θ₀, σ = σ₀, n_chrons = n_chrons_calib,
                                              burnin = sim_burnin, seed = 1,
                                              init_age = span_for(n_chrons_calib, L_pilot),
                                              model = :Davis2021)
isfinite(L_ref) || error("Reference run did not reach $n_chrons_calib chrons; increase " *
                         "the initial span or max_tries in simulate_mean_chron_length.")
println("Reference Davis2021 (θ₀=$θ₀, σ₀=$σ₀): mean chron length L_ref = " *
        "$(round(L_ref, digits = 4)) Ma, $(round(rate_ref, digits = 2)) chrons/Ma")

# Initial span for every calibration probe: long enough to contain n_chrons_calib normal
# chrons at the target mean length, so almost every probe needs a single run.
init_age_calib = span_for(n_chrons_calib, L_ref)
println("Initial span per calibration probe: $(round(init_age_calib, digits = 1)) Ma")

"""
    calibrate_sigma(θ; L_target, seed) -> (σ, L, chrons_per_Ma, n_iters, converged)

Bisect (in log σ, since σ spans orders of magnitude) for the σ that makes this θ's
simulated mean chron length match `L_target`. Mean chron length is monotonically
*decreasing* in σ (more OU noise -> bigger kicks -> more frequent reversals -> shorter
chrons), so the bracket is expanded until it straddles the target before bisecting.
"""
progress_lock = ReentrantLock()
plog(msg) = lock(() -> println(msg), progress_lock)

function calibrate_sigma(θ::Float64; L_target::Float64, seed::Int = 1)
    # 5x the target is already unambiguously "too long, σ too small" for bisection's
    # purposes — no need to wait for a precise number past that.
    probe(σ) = simulate_mean_chron_length(; θ = θ, σ = σ, n_chrons = n_chrons_calib,
                                           burnin = sim_burnin, seed = seed,
                                           init_age = init_age_calib, L_cap = 5 * L_target)
    tag = "θ=$(round(θ, sigdigits = 4))"

    σ_guess = σ_of_θ_guess(θ)
    σ_lo, σ_hi = σ_guess / 3, σ_guess * 3
    (L_lo, r_lo), (L_hi, r_hi) = probe(σ_lo), probe(σ_hi)
    plog("$tag: initial bracket σ_lo=$(round(σ_lo, sigdigits=4)) (L=$(round(L_lo, digits=4))), " *
         "σ_hi=$(round(σ_hi, sigdigits=4)) (L=$(round(L_hi, digits=4))), target=$(round(L_target, digits=4))")

    n_expand = 0
    while L_lo < L_target && n_expand < max_bracket_expansions
        σ_lo /= 3
        L_lo, r_lo = probe(σ_lo)
        n_expand += 1
        plog("$tag: expanding σ_lo -> $(round(σ_lo, sigdigits=4)) (L=$(round(L_lo, digits=4)))")
    end
    n_expand = 0
    while L_hi > L_target && n_expand < max_bracket_expansions
        σ_hi *= 3
        L_hi, r_hi = probe(σ_hi)
        n_expand += 1
        plog("$tag: expanding σ_hi -> $(round(σ_hi, sigdigits=4)) (L=$(round(L_hi, digits=4)))")
    end

    if !(L_lo >= L_target >= L_hi)
        plog("$tag: WARNING could not bracket target (L_lo=$L_lo, L_hi=$L_hi, " *
             "target=$L_target) — returning closest bracket endpoint")
        return abs(L_lo - L_target) < abs(L_hi - L_target) ? (σ_lo, L_lo, r_lo, 0, false) :
                                                               (σ_hi, L_hi, r_hi, 0, false)
    end

    σ, L, r = σ_guess, NaN, NaN
    for iter in 1:max_iters
        σ = sqrt(σ_lo * σ_hi)   # geometric midpoint
        L, r = probe(σ)
        plog("$tag: iter $iter/$max_iters σ=$(round(σ, sigdigits=6)) L=$(round(L, digits=4)) " *
             "(target=$(round(L_target, digits=4)), rel.err=$(round(abs(L-L_target)/L_target, digits=4)))")
        if abs(L - L_target) / L_target <= tol
            plog("$tag: converged in $iter iters")
            return (σ, L, r, iter, true)
        end
        if L > L_target
            σ_lo = σ   # still too long -> need shorter-chron (larger σ) side
        else
            σ_hi = σ
        end
    end
    plog("$tag: did NOT converge within $max_iters iters (final rel.err=" *
         "$(round(abs(L-L_target)/L_target, digits=4)))")
    return (σ, L, r, max_iters, false)
end

# --- θ = 0.0 (white-noise limit), calibrated FIRST: bisection on σ, interpreted here as
# the product θσ. Its value anchors the initial guess for every θ > 0 (σ_of_θ_guess).
# (For Davis2021 this row is instead fixed at θσ = 0.5; see the comment in
# examples/tests/calibrate_sigma_theta.jl for why that gives a ~15% higher reversal rate.)
σ_white, L_white, rate_white, n_iters_white, conv_white = calibrate_sigma(0.0; L_target = L_ref,
                                                                         seed = 1000)
θσ_white[] = σ_white
println("θ=0.0 (white noise) -> θσ=$(round(σ_white, sigdigits = 6)), " *
        "L=$(round(L_white, digits = 4)) Ma, $(round(rate_white, digits = 2)) chrons/Ma, " *
        "$n_iters_white iters, converged=$conv_white")
white_result = (index = 0, theta = 0.0, sigma = σ_white, mean_chron_length = L_white,
                chrons_per_Ma = rate_white, n_iters = n_iters_white, converged = conv_white)

results = Vector{NamedTuple}(undef, n_grid)
Threads.@threads for iθ in eachindex(θ_grid)
    θ = θ_grid[iθ]
    plog("θ=$(round(θ, sigdigits=4)): starting calibration ($iθ/$n_grid)")
    σ, L, r, n_iters, converged = calibrate_sigma(θ; L_target = L_ref, seed = 1000 + iθ)
    results[iθ] = (index = iθ, theta = θ, sigma = σ, mean_chron_length = L,
                   chrons_per_Ma = r, n_iters = n_iters, converged = converged)
    plog("θ=$θ -> σ=$(round(σ, sigdigits = 6)), L=$(round(L, digits = 4)) Ma " *
         "(target $(round(L_ref, digits = 4)) Ma), $(round(r, digits = 2)) chrons/Ma, " *
         "$n_iters iters, converged=$converged")
end

# Columns 1–6 are read by index by the tests; ChronsPerMa is appended last.
out_dir = joinpath(@__DIR__, "data")
mkpath(out_dir)
open(joinpath(out_dir, "sigma_calibration.txt"), "w") do io
    println(io, "Index\tTheta\tSigma\tMeanChronLength\tNIters\tConverged\tChronsPerMa")
    for r in sort([white_result; results]; by = r -> r.index)
        println(io, "$(r.index)\t$(r.theta)\t$(r.sigma)\t$(r.mean_chron_length)\t" *
                     "$(r.n_iters)\t$(r.converged)\t$(r.chrons_per_Ma)")
    end
end

n_failed = count(!(r -> r.converged), results)
println("Done. Wrote sigma_calibration.txt to $out_dir " *
        "($(n_grid - n_failed)/$n_grid bisected θ>0 points converged within tol=$tol, " *
        "plus θ=0.0: converged=$(white_result.converged)).")

# ------------------------------------------------------------
# Figure: (a) calibrated σ(θ) with the closed-form approximation, (b) chrons per Ma.
# ------------------------------------------------------------
all_rows = sort([white_result; results]; by = r -> r.index)
θ_all         = [r.theta for r in all_rows]
σ_all         = [r.sigma for r in all_rows]
rate_all      = [r.chrons_per_Ma for r in all_rows]
converged_all = [r.converged for r in all_rows]

# Plain decimal tick labels instead of scientific notation.
plain_number(x) = x >= 1 ? string(isinteger(x) ? Int(x) : round(x; digits = 2)) :
                            string(round(x; digits = ceil(Int, -log10(x)) + 1))

θ_pos  = θ_all[θ_all .> 0]   # θ=0 can't sit on a log-x axis
θ_fine = 10 .^ range(log10(minimum(θ_pos)), log10(maximum(θ_pos)); length = 200)
θ_lims  = (minimum(θ_pos) / 1.5, maximum(θ_pos) * 1.5)
θ_ticks = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
pos_converged = (θ_all .> 0) .& converged_all
pos_failed    = (θ_all .> 0) .& .!converged_all

# (a) σ(θ)
fig_σ = plot(; xscale = :log10, yscale = :log10, minorgrid = true,
               xlims = θ_lims, xticks = θ_ticks,
               xformatter = plain_number, yformatter = plain_number,
               ylabel = L"\sigma", legend = :topright, title = "(a) $(MODEL): calibrated noise level",
               titlefontsize = 10)
plot!(fig_σ, θ_fine, σ_of_θ_guess.(θ_fine);
      color = :gray, lw = 1, ls = :dash,
      label = L"(\theta\sigma)_\mathrm{white} \frac{1 + \gamma\theta}{\theta}")
# Davis2021 calibration, for comparison (examples/tests/data/sigma_calibration.txt)
davis_file = joinpath(@__DIR__, "..", "..", "data", "sigma_calibration.txt")
if isfile(davis_file)
    davis_rows = [split(l, '\t') for l in Iterators.drop(eachline(davis_file), 1) if !isempty(l)]
    davis_rows = filter(c -> c[6] == "true" && parse(Float64, c[2]) > 0, davis_rows)
    plot!(fig_σ, [parse(Float64, c[2]) for c in davis_rows], [parse(Float64, c[3]) for c in davis_rows];
          marker = :circle, markersize = 3, color = :gray, lw = 0.5, alpha = 0.7,
          label = "Davis2021 (calibrated)")
end
plot!(fig_σ, θ_all[pos_converged], σ_all[pos_converged];
      marker = :circle, color = :steelblue, lw = 1, label = "calibrated (converged)")
if any(pos_failed)
    scatter!(fig_σ, θ_all[pos_failed], σ_all[pos_failed];
             marker = :xcross, markersize = 7, markerstrokewidth = 2,
             color = :firebrick, label = "did not converge")
end
scatter!(fig_σ, [θ₀], [σ₀];
         marker = :star5, markersize = 10, color = :yellow, markerstrokecolor = :black,
         markerstrokewidth = 1, label = L"\mathrm{Davis2021\ reference}\ (\theta_0, \sigma_0)")

# (b) chrons per Ma (both polarities)
fig_rate = plot(; xscale = :log10, minorgrid = true, xformatter = plain_number,
                  xlims = θ_lims, xticks = θ_ticks,
                  xlabel = L"\theta\ (\mathrm{Myr})", ylabel = "chrons per Ma",
                  legend = :topright, title = "(b) average number of chrons per Ma",
                  titlefontsize = 10)
hline!(fig_rate, [rate_ref]; color = :black, lw = 1, ls = :dash,
       label = latexstring("\\mathrm{Davis2021\\ reference}:\\ $(round(rate_ref, digits = 2))"))
hline!(fig_rate, [rate_white]; color = :darkorange, lw = 1, ls = :dot,
       label = latexstring("\\theta = 0\\ (\\theta\\sigma = $(round(σ_white, sigdigits = 3))):\\ $(round(rate_white, digits = 2))"))
plot!(fig_rate, θ_all[pos_converged], rate_all[pos_converged];
      marker = :circle, color = :steelblue, lw = 1, label = "calibrated (converged)")
if any(pos_failed)
    scatter!(fig_rate, θ_all[pos_failed], rate_all[pos_failed];
             marker = :xcross, markersize = 7, markerstrokewidth = 2,
             color = :firebrick, label = "did not converge")
end

fig = plot(fig_σ, fig_rate; layout = grid(2, 1; heights = [0.6, 0.4]),
           size = (650, 750), link = :x, left_margin = 4Plots.mm)

figure_dir = joinpath(@__DIR__, "figures")
mkpath(figure_dir)
savefig(fig, joinpath(figure_dir, "sigma_calibration.pdf"))
println("Saved to $figure_dir/sigma_calibration.pdf")
display(fig)

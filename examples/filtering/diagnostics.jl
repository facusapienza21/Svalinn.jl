# ======================================================================================
# Particle-filter diagnostics at the true parameters, before the likelihood grid:
#   1. one run: filtering mean vs truth, and effective sample size (ESS) vs reversals;
#   2. Monte Carlo spread of log Ẑ over seeds, for several numbers of particles N.
#
# Run from the root of the Svalinn repository, with threads (the spread of log Ẑ runs
# one seed per thread):
#
#   julia -t 10 --project=examples/filtering examples/filtering/diagnostics.jl
#
# On a fresh clone, instantiate the environment once first:
#   julia --project=examples/filtering -e 'using Pkg; Pkg.develop(path = "."); Pkg.instantiate()'
#
# Output: examples/filtering/figures/figure_filter_diagnostics.pdf
# ======================================================================================

ENV["GKSwstype"] = "100"                     # headless plotting
include(joinpath(@__DIR__, "setup.jl"))
using Plots, LaTeXStrings, Statistics, Printf

const figdir = joinpath(@__DIR__, "figures")
mkpath(figdir)

# Flat UI "defo" palette (dark shades for lines, light for fills)
const C_truth, C_obs, C_mean, C_fill, C_ess, C_rev =
    "#2c3e50", "#95a5a6", "#2980b9", "#3498db", "#27ae60", "#d35400"

data  = synthetic_data()
model = build_model(γ_true, X̄_true)
T     = length(data.t)
println("Data: T = $T observations, $(length(data.reversals)) reversals (h0 = 0.5)")

# ---------------------------------------------------------------------------------------
# 1. One run at the truth
# ---------------------------------------------------------------------------------------
N1 = 1000
r  = particle_filter(model, data.y, data.t; N = N1, rng = Xoshiro(11))
@printf("N = %d: log Ẑ = %.2f, mean ESS/N = %.2f, min ESS = %.1f\n",
        N1, r.log_Z, mean(r.ess) / N1, minimum(r.ess))
rmse = sqrt(mean(abs2, (r.X_mean .- data.X) ./ c_obs))
@printf("RMSE of the filtering mean (units of X/c) = %.4f   (σ_obs = %.2f)\n", rmse, σ_obs)

# Are the ESS collapses at reversals? Fraction of low-ESS steps within ±w of a reversal,
# compared with the fraction of all steps within ±w of a reversal.
w      = 5e-3                                          # 5 kyr
near   = [any(abs(tk - tr) <= w for tr in data.reversals) for tk in data.t]
low    = r.ess .< 0.05 * N1
@printf("Steps with ESS < 0.05 N: %d; of these near a reversal (±5 kyr): %.0f%%; all steps near a reversal: %.0f%%\n",
        count(low), 100 * count(low .& near) / max(count(low), 1), 100 * count(near) / T)
k_min = argmin(r.ess)
d_min = isempty(data.reversals) ? Inf : minimum(abs.(data.reversals .- data.t[k_min]))
@printf("Minimum ESS at t = %.4f Myr, %.1f kyr from the nearest reversal\n",
        data.t[k_min], 1e3 * d_min)

tk  = data.t
kyr = L"t\ \mathrm{(Myr)}"
p1 = plot(tk, data.y; seriestype = :scatter, ms = 1, msw = 0, color = C_obs,
          label = L"y_k", xlabel = kyr, ylabel = L"X / c",
          title = L"\mathrm{Synthetic\ record\ and\ filtering\ mean}\ (N = %$N1)")
plot!(p1, tk, r.X_mean ./ c_obs; ribbon = 2 .* r.X_std ./ c_obs, color = C_mean,
      fillcolor = C_fill, fillalpha = 0.3, lw = 1,
      label = L"\mathrm{E}[X_{t_k} \mid y_{1:k}] \pm 2\,\mathrm{sd}")
plot!(p1, tk, data.X ./ c_obs; color = C_truth, lw = 0.8, label = L"X_t\ \mathrm{(truth)}")
p2 = plot(tk, r.ess ./ N1; color = C_ess, lw = 0.8, label = L"\mathrm{ESS}/N",
          ylims = (0, 1.05), xlabel = kyr, ylabel = L"\mathrm{ESS}/N",
          title = L"\mathrm{Effective\ sample\ size\ and\ reversals}")
vline!(p2, data.reversals; color = C_rev, ls = :dash, lw = 0.6, label = L"\mathrm{reversals}")
win = abs.(tk .- tk[k_min]) .<= 0.02                   # ±20 kyr around the minimum ESS
p3 = plot(tk[win], data.y[win]; seriestype = :scatter, ms = 2, msw = 0, color = C_obs,
          label = false, xlabel = kyr, ylabel = L"X / c",
          title = L"\pm 20\ \mathrm{kyr\ around\ the\ minimum\ ESS}")
plot!(p3, tk[win], r.X_mean[win] ./ c_obs; ribbon = 2 .* r.X_std[win] ./ c_obs,
      color = C_mean, fillcolor = C_fill, fillalpha = 0.3, label = false)
plot!(p3, tk[win], data.X[win] ./ c_obs; color = C_truth, label = false)
p4 = plot(tk[win], r.ess[win] ./ N1; color = C_ess, label = false, ylims = (0, 1.05),
          xlabel = kyr, ylabel = L"\mathrm{ESS}/N",
          title = L"\mathrm{ESS\ around\ the\ minimum}")
vline!(p4, filter(tr -> abs(tr - tk[k_min]) <= 0.02, data.reversals); color = C_rev,
       ls = :dash, label = false)
fig = plot(p1, p3, p2, p4; layout = @layout([a{0.65w} b; c d]), size = (1100, 650),
           legendfontsize = 7, guidefontsize = 9, tickfontsize = 7, titlefontsize = 10,
           left_margin = 4Plots.mm, bottom_margin = 4Plots.mm)
figpath = joinpath(figdir, "figure_filter_diagnostics.pdf")
savefig(fig, figpath)
println("Saved ", figpath)

# ---------------------------------------------------------------------------------------
# 2. Spread of log Ẑ over seeds vs N (threads over seeds; one rng per run)
# ---------------------------------------------------------------------------------------
R = 20
println("\nSpread of log Ẑ at the truth over R = $R seeds ($(Threads.nthreads()) threads):")
println("    N    mean log Ẑ    sd log Ẑ    time per run (s)")
for N in (250, 500, 1000, 2000)
    particle_filter(model, data.y, data.t; N = N, rng = Xoshiro(0))          # warm-up
    t_run = @elapsed particle_filter(model, data.y, data.t; N = N, rng = Xoshiro(0))
    lZ = zeros(R)
    Threads.@threads for s in 1:R
        lZ[s] = particle_filter(model, data.y, data.t; N = N, rng = Xoshiro(1000 + s)).log_Z
    end
    @printf("%5d   %11.2f   %9.3f   %8.2f\n", N, mean(lZ), std(lZ), t_run)
end

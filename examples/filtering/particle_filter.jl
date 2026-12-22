# # Particle filter on synthetic data
#
# This tutorial checks the particle filter on a synthetic DB21 record [Davis_Buffett_2021](@cite).
# It simulates a record at known parameters, runs the filter at the truth, and computes the likelihood surface of two free parameters, the rate ``\gamma`` and the position ``\bar{X}`` of the wells.
# The maximum of the likelihood should be close to the true parameters.
#md # It is generated from the script [`examples/filtering/particle_filter.jl`](https://github.com/facusapienza21/Svalinn.jl/blob/main/examples/filtering/particle_filter.jl), which runs the same code.
#
# ## Running the script
#
# The example has its own environment.
# From the root of the repository, install it once and run the script with threads:
#
# ```bash
# julia --project=examples/filtering -e 'using Pkg; Pkg.develop(path = "."); Pkg.instantiate()'
# julia -t 10 --project=examples/filtering examples/filtering/particle_filter.jl
# ```
#
# `-t 10` runs 10 threads: one seed or one grid point per thread.
# With 10 threads, the script runs in about 5 minutes, most of it for the likelihood grid.
# It saves two figures as PDF in `examples/filtering/figures/` and the grid values in `examples/filtering/data/loglik_grid.txt`.
#
# ## Model
#
# The hidden state follows DB21, in the notation of [sapienza2026memory](@citet):
#
# ```math
# dX_t = -\gamma\, \frac{X_t}{\bar{X}} \left(|X_t| - \bar{X}\right) dt + g\, \eta_t\, dt,
# ```
#
# with ``\eta_t`` an Ornstein–Uhlenbeck process of level ``\sigma`` and correlation time ``\theta``.
# The record is the state divided by a known calibration ``c``, plus Gaussian noise:
#
# ```math
# y_k = X_{t_k} / c + \varepsilon_k, \qquad \varepsilon_k \sim \mathcal{N}(0, \sigma_{\mathrm{obs}}^2).
# ```
#
# The calibration ``c`` is fixed and known, so ``\bar{X}`` is identifiable (see [Observation models](../observation_models.md)).
# Times are in Myr.
# The true parameters are the DB21 defaults.

ENV["GKSwstype"] = "100"                     # headless plotting: no window opens #src

using Svalinn
using Distributions: Normal
using Random, Statistics, Printf
using Plots, LaTeXStrings
using DelimitedFiles                         #src

const γ_true  = 100.0                        # Myr⁻¹ (relaxation time 10 kyr)
const X̄_true  = 5.23e22                      # A m²
const g_true  = sqrt(680 * 1e44)             # coupling
const θ_true  = 0.5e-3                       # Myr (0.5 kyr)
const σ²_true = 1 / (2θ_true)                # stationary variance of η
const c_obs   = 5.23e22                      # calibration of the record (A m²)
const σ_obs   = 0.05                         # observation error, in units of X / c
nothing #hide

# The noise and the observation model are fixed.
# The drift depends on the two free parameters, so the model is a function of ``(\gamma, \bar{X})``:

const noise = OUNoise(g_true, σ²_true, θ_true)
const obs   = AdditiveObservation{1}(Base.Fix2(/, c_obs), Normal(0.0, σ_obs))

build_model(γ, X̄) = StateSpaceModel(LogisticDoubleWell(γ, X̄), noise, obs)
nothing #hide

# ## Synthetic record
#
# `synthetic_data` simulates DB21 at the true parameters from ``-2.5`` to ``0`` Myr with `simulate_colored_sde`, drops the first 0.5 Myr, and observes the state every 1 kyr with `sample_obs`.
# The solver returns ``X/\bar{X}``, so we multiply by ``\bar{X}`` to get the state.

function synthetic_data(; seed = 1)
    rng = Xoshiro(seed)
    ds  = simulate_colored_sde(LogisticDoubleWell(γ_true, X̄_true), noise;
                               tspan = (-2.5, 0.0), saveat = 1e-3, rng = rng,
                               detect_reversals = true, h0 = 0.5)
    keep = ds.time .>= -2.0 - 1e-12
    t = ds.time[keep]
    X = [v.value for v in ds.value[keep]] .* X̄_true
    y = [sample_obs(obs, x, rng) for x in X]
    reversals = filter(>=(-2.0), ds.reversals)
    return (; t, y, X, reversals)
end

data = synthetic_data()
T    = length(data.t)
println("T = $T observations, $(length(data.reversals)) reversals. Threads: $(Threads.nthreads())")

# ## Filter at the truth
#
# We run the filter at the true parameters with ``N = 1000`` particles and the default burn-in (10% of the record, here 200 kyr).
# `r.X_mean` and `r.X_std` are the filtering mean and standard deviation of the state, and `r.ess` the effective sample size (ESS) at each observation (see [Particle filter](../particle_filter.md)).

N1 = 1000
r  = particle_filter(build_model(γ_true, X̄_true), data.y, data.t; N = N1, rng = Xoshiro(11))
rmse = sqrt(mean(abs2, (r.X_mean .- data.X) ./ c_obs))
@printf("log Ẑ = %.2f, mean ESS/N = %.2f, min ESS = %.1f\n", r.log_Z, mean(r.ess) / N1, minimum(r.ess))
@printf("RMSE of the filtering mean = %.4f (units of X/c; σ_obs = %.2f)\n", rmse, σ_obs)

# Are the collapses of the ESS at reversals?
# We compare the fraction of low-ESS steps within 5 kyr of a reversal with the fraction of all steps within 5 kyr of a reversal.

w    = 5e-3                                  # 5 kyr
near = [any(abs(tk - tr) <= w for tr in data.reversals) for tk in data.t]
low  = r.ess .< 0.05 * N1
k_min = argmin(r.ess)
d_min = minimum(abs.(data.reversals .- data.t[k_min]))
@printf("Steps with ESS < 0.05 N: %d, of which %.0f%% near a reversal; all steps near a reversal: %.0f%%\n",
        count(low), 100 * count(low .& near) / max(count(low), 1), 100 * count(near) / T)
@printf("Minimum ESS at t = %.4f Myr, %.1f kyr from the nearest reversal\n", data.t[k_min], 1e3 * d_min)

# The figure shows the record, the filtering mean and the truth, and the ESS with the reversals, over the full record and in a window of ``\pm 20`` kyr around the minimum of the ESS.

const C_truth, C_obs, C_mean, C_fill, C_ess, C_rev =
    "#2c3e50", "#95a5a6", "#2980b9", "#3498db", "#27ae60", "#d35400"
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
win = abs.(tk .- tk[k_min]) .<= 0.02
p3 = plot(tk[win], data.y[win]; seriestype = :scatter, ms = 2, msw = 0, color = C_obs,
          label = false, xlabel = kyr, ylabel = L"X / c",
          title = L"\pm 20\ \mathrm{kyr\ around\ the\ minimum\ ESS}")
plot!(p3, tk[win], r.X_mean[win] ./ c_obs; ribbon = 2 .* r.X_std[win] ./ c_obs,
      color = C_mean, fillcolor = C_fill, fillalpha = 0.3, label = false)
plot!(p3, tk[win], data.X[win] ./ c_obs; color = C_truth, label = false)
p4 = plot(tk[win], r.ess[win] ./ N1; color = C_ess, label = false, ylims = (0, 1.05),
          xlabel = kyr, ylabel = L"\mathrm{ESS}/N", title = L"\mathrm{ESS\ around\ the\ minimum}")
vline!(p4, filter(tr -> abs(tr - tk[k_min]) <= 0.02, data.reversals); color = C_rev,
       ls = :dash, label = false)
fig_diag = plot(p1, p3, p2, p4; layout = @layout([a{0.65w} b; c d]), size = (1100, 650),
                legendfontsize = 7, guidefontsize = 9, tickfontsize = 7, titlefontsize = 10,
                left_margin = 4Plots.mm, bottom_margin = 4Plots.mm)
mkpath(joinpath(@__DIR__, "figures"))                                                  #src
savefig(fig_diag, joinpath(@__DIR__, "figures", "figure_filter_diagnostics.pdf"))      #src
fig_diag

# ## Monte Carlo spread of the log-likelihood
#
# ``\log \hat{Z}`` is random: it depends on the seed of the filter.
# We run the filter with 20 seeds for each ``N``, one seed per thread.
# The mean of ``\log \hat{Z}`` increases with ``N`` because ``\log \hat{Z}`` is biased low by about half its variance.

R_spread = 20
println("    N    mean log Ẑ    sd log Ẑ")
for N in (250, 500, 1000, 2000)
    lZ = zeros(R_spread)
    Threads.@threads for s in 1:R_spread
        lZ[s] = particle_filter(build_model(γ_true, X̄_true), data.y, data.t; N = N,
                                rng = Xoshiro(1000 + s)).log_Z
    end
    @printf("%5d   %11.2f   %9.3f\n", N, mean(lZ), std(lZ))
end

# ## Likelihood surface
#
# We compute ``\log \hat{Z}`` on a grid of ``\gamma \in [20, 180]\ \mathrm{Myr}^{-1}`` and ``\bar{X} \in [3.0, 7.5] \times 10^{22}\ \mathrm{A\,m^2}``, all other parameters fixed at their true values.
#
# - Every grid point uses the same seed (common random numbers), so the differences of ``\log \hat{Z}`` between grid points have less Monte Carlo noise than the values.
# - The sub-step `dt` is fixed: the default depends on ``\gamma``, and a different number of sub-steps would change the random stream.
#md #
#md # !!! note "Grid of the documentation"
#md #     To keep the build of the documentation short, this page runs a ``15 \times 15`` grid with ``N = 500`` particles.
#md #     The script runs a ``30 \times 30`` grid with ``N = 2000``.

n_grid  = 30                                 # grid points per parameter
N_grid  = 2000                               # number of particles
seed_pf = 2024                               # same seed at every grid point
dt_pf   = 1e-4                               # fixed sub-step (Myr)

loglik(γ, X̄, seed) = particle_filter(build_model(γ, X̄), data.y, data.t; N = N_grid,
                                     dt = dt_pf, rng = Xoshiro(seed)).log_Z

γs = range(20.0, 180.0; length = n_grid)     # Myr⁻¹
X̄s = range(3.0e22, 7.5e22; length = n_grid)  # A m²
L  = fill(NaN, n_grid, n_grid)               # L[iγ, iX̄]
t_grid = @elapsed Threads.@threads :dynamic for I in vec(collect(CartesianIndices(L)))
    L[I] = loglik(γs[I[1]], X̄s[I[2]], seed_pf)
end
mkpath(joinpath(@__DIR__, "data"))                                                     #src
writedlm(joinpath(@__DIR__, "data", "loglik_grid.txt"),                               #src
         [(γ, X̄, L[i, j]) for (i, γ) in enumerate(γs) for (j, X̄) in enumerate(X̄s)])  #src

i_m      = argmax(L)
γ_m, X̄_m = γs[i_m[1]], X̄s[i_m[2]]
ℓ_max    = L[i_m]
ℓ_true   = loglik(γ_true, X̄_true, seed_pf)
@printf("Grid %d×%d (N = %d, %.0f s): maximum at γ = %.1f, X̄/X̄_true = %.3f\n",
        n_grid, n_grid, N_grid, t_grid, γ_m, X̄_m / X̄_true)
@printf("Same seed: 2(ℓ_max - ℓ_true) = %.2f\n", 2 * (ℓ_max - ℓ_true))

# The truth should lie in the asymptotic 95% confidence region, ``2(\ell_{\max} - \ell) \le 5.99`` (``\chi^2`` with 2 degrees of freedom), where ``\ell = \log \hat{Z}``.
# The value of ``2(\ell_{\max} - \ell_{\mathrm{true}})`` with the seed of the grid is not a fair test: the grid maximum is the largest of many noisy estimates, so it is biased upward.
# We compare the grid maximum and the truth again with 10 new seeds, the same seed at both points.

R_pair = 10
Δ = zeros(R_pair)
Threads.@threads for s in 1:R_pair
    Δ[s] = loglik(γ_m, X̄_m, 7000 + s) - loglik(γ_true, X̄_true, 7000 + s)
end
m̂, se = mean(Δ), std(Δ) / sqrt(R_pair)
@printf("Paired, %d seeds: 2(ℓ(grid max) - ℓ(truth)) = %.2f ± %.2f (standard error): truth %s the 95%% region\n",
        R_pair, 2m̂, 2se, 2m̂ <= 5.99 ? "inside" : "outside")

# The heatmap shows ``\log \hat{Z} - \max \log \hat{Z}``, with the grid maximum and the truth.

sc = 1e-22
Lr = L .- ℓ_max
fig_grid = heatmap(γs, X̄s .* sc, Lr'; color = cgrad(["#2c3e50", "#2980b9", "#3498db", "#ecf0f1"]),
                   clims = (max(minimum(Lr), -200), 0),
                   xlabel = L"\gamma\ (\mathrm{Myr}^{-1})",
                   ylabel = L"\bar{X}\ (10^{22}\ \mathrm{A\,m^2})",
                   colorbar_title = L"\log \hat{Z} - \max \log \hat{Z}",
                   title = L"\mathrm{Particle\ filter}\ \log \hat{Z}(\gamma, \bar{X})\ \mathrm{on\ a\ synthetic\ DB21\ record}\ (T = %$T,\ N = %$N_grid)")
scatter!(fig_grid, [γ_m], [X̄_m * sc]; marker = :circle, ms = 6, color = "#2980b9",
         msc = "#ecf0f1", label = L"\mathrm{grid\ maximum}")
scatter!(fig_grid, [γ_true], [X̄_true * sc]; marker = :star5, ms = 9, color = "#c0392b", msw = 0,
         label = L"\mathrm{truth}")
plot!(fig_grid; size = (720, 520), legend = :bottomright, legendfontsize = 8, guidefontsize = 10,
      tickfontsize = 8, titlefontsize = 10, left_margin = 4Plots.mm,
      bottom_margin = 4Plots.mm, right_margin = 6Plots.mm)
savefig(fig_grid, joinpath(@__DIR__, "figures", "figure_likelihood_gamma_xbar.pdf"))   #src
fig_grid

# !!! warning "Burn-in"
#
#     With no burn-in (`burnin = 0`), the particles start at ``\pm \bar{X}`` for each ``\bar{X}`` of the grid.
#     This prior favors some parameters over others, and in this example it moved the truth outside the 95% region.
#     The default burn-in removes this effect.

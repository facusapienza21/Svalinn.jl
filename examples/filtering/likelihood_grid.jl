# ======================================================================================
# Likelihood surface of the particle filter on synthetic DB21 data, for the two free
# parameters (γ, X̄), all other parameters fixed at their true values (see setup.jl).
#
# One grid, with the same random seed at every grid point (common random numbers).
# N is the number of particles of the filter.
# Validation: the truth should lie in the asymptotic 95% region 2(ℓ_max - ℓ) ≤ 5.99
# (χ² with 2 degrees of freedom). The grid maximum of noisy estimates is biased upward,
# so the truth and the grid maximum are also compared with R paired seeds.
# The filter uses its default burn-in (10% of the record, here 200 kyr): with a
# point-mass start at ±X̄ the prior biases the comparison between parameters.
#
# Run from the root of the Svalinn repository, with threads (one grid point per thread):
#
#   julia -t 10 --project=examples/filtering examples/filtering/likelihood_grid.jl
#
# On a fresh clone, instantiate the environment once first:
#   julia --project=examples/filtering -e 'using Pkg; Pkg.develop(path = "."); Pkg.instantiate()'
#
# Run time with 10 threads: about 5 minutes (30 × 30 grid).
# Outputs: examples/filtering/figures/figure_likelihood_gamma_xbar.pdf
#          examples/filtering/data/loglik_grid.txt (γ, X̄, log Ẑ per row)
# ======================================================================================

ENV["GKSwstype"] = "100"                     # headless plotting
include(joinpath(@__DIR__, "setup.jl"))
using Plots, LaTeXStrings, Printf, DelimitedFiles

const figdir  = joinpath(@__DIR__, "figures")
const datadir = joinpath(@__DIR__, "data")
mkpath(figdir); mkpath(datadir)

# Flat UI "defo" palette
const C_truth, C_mle = "#c0392b", "#2980b9"
const cmap = cgrad(["#2c3e50", "#2980b9", "#3498db", "#ecf0f1"])

const N       = 2000                         # number of particles
const seed_pf = 2024                         # same seed at every grid point
const dt_pf   = 1e-4                         # fixed sub-step (Myr) for every grid point,
                                             # so all points use the same random stream
const Δℓ_95   = 5.99 / 2                     # 95% region: ℓ_max - ℓ ≤ 2.995
const R       = 10                           # seeds of the paired comparison
const n_grid  = 30                           # grid points per parameter

data = synthetic_data()
println("Data: T = $(length(data.t)) observations, $(length(data.reversals)) reversals. ",
        "Threads: $(Threads.nthreads())")

loglik(γ, X̄, seed) = particle_filter(build_model(γ, X̄), data.y, data.t; N = N,
                                     dt = dt_pf, rng = Xoshiro(seed)).log_Z

# ---------------------------------------------------------------------------------------
# Grid (threads over grid points)
# ---------------------------------------------------------------------------------------
γs  = range(20.0, 180.0; length = n_grid)          # Myr⁻¹
X̄s  = range(3.0e22, 7.5e22; length = n_grid)       # A m²
L   = fill(NaN, length(γs), length(X̄s))       # L[iγ, iX̄]
t_g = @elapsed Threads.@threads :dynamic for I in vec(collect(CartesianIndices(L)))
    L[I] = loglik(γs[I[1]], X̄s[I[2]], seed_pf)
end
writedlm(joinpath(datadir, "loglik_grid.txt"),
         [(γ, X̄, L[i, j]) for (i, γ) in enumerate(γs) for (j, X̄) in enumerate(X̄s)])

i_m      = argmax(L)
γ_m, X̄_m = γs[i_m[1]], X̄s[i_m[2]]
ℓ_max    = L[i_m]
ℓ_true   = loglik(γ_true, X̄_true, seed_pf)
@printf("Grid %d×%d (N = %d, %.0f s): max at γ = %.1f, X̄/X̄_true = %.3f\n",
        n_grid, n_grid, N, t_g, γ_m, X̄_m / X̄_true)
@printf("Same seed: 2(ℓ_max - ℓ_truth) = %.2f  (95%% threshold 5.99)\n", 2 * (ℓ_max - ℓ_true))

# Paired comparison truth vs grid maximum: R seeds, the same seed at both points
Δ = zeros(R)
Threads.@threads for s in 1:R
    Δ[s] = loglik(γ_m, X̄_m, 7000 + s) - loglik(γ_true, X̄_true, 7000 + s)
end
m̂, se = sum(Δ) / R, sqrt(sum(abs2, Δ .- sum(Δ) / R) / (R - 1) / R)
@printf("Paired, %d seeds: 2(ℓ(grid max) - ℓ(truth)) = %.2f ± %.2f (standard error): truth %s the 95%% region\n",
        R, 2m̂, 2se, 2m̂ <= 5.99 ? "inside" : "OUTSIDE")

# ---------------------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------------------
sc = 1e-22
Lr = L .- ℓ_max
p  = heatmap(γs, X̄s .* sc, Lr'; color = cmap, clims = (max(minimum(Lr), -200), 0),
             xlabel = L"\gamma\ (\mathrm{Myr}^{-1})",
             ylabel = L"\bar{X}\ (10^{22}\ \mathrm{A\,m^2})",
             colorbar_title = L"\log \hat{Z} - \max \log \hat{Z}",
             title = L"\mathrm{Particle\ filter}\ \log \hat{Z}(\gamma, \bar{X})\ \mathrm{on\ a\ synthetic\ DB21\ record}\ (T = %$(length(data.t)),\ N = %$N)")
scatter!(p, [γ_m], [X̄_m * sc]; marker = :circle, ms = 6, color = C_mle,
         msc = "#ecf0f1", label = L"\mathrm{grid\ maximum}")
scatter!(p, [γ_true], [X̄_true * sc]; marker = :star5, ms = 9, color = C_truth, msw = 0,
         label = L"\mathrm{truth}")
plot!(p; size = (720, 520), legend = :bottomright, legendfontsize = 8, guidefontsize = 10,
      tickfontsize = 8, titlefontsize = 10, left_margin = 4Plots.mm,
      bottom_margin = 4Plots.mm, right_margin = 6Plots.mm)
figpath = joinpath(figdir, "figure_likelihood_gamma_xbar.pdf")
savefig(p, figpath)
println("Saved ", figpath)

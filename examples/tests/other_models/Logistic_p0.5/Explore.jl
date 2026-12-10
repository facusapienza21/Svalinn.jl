# Trajectories of MODEL (see ../models.jl) for a few correlation times θ, using the
# calibrated σ(θ) from data/sigma_calibration.txt in this folder (so every row has the
# same mean chron length). Copy of examples/tests/ExploreDavis2021.jl.
#
# One figure per seed (independent realizations), one row per θ, three time scales:
#   left   — 2 Ma of trajectory, with detected reversals (±h0 hysteresis) marked
#   middle — 100 kyr window centred on a reversal near the middle of the record
#   right  — 10 kyr window, same centre
# Shaded bands mark the window shown in the next column.
#
#   julia --project=examples examples/tests/other_models/Logistic_p0.5/Explore.jl

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", "..", ".."))

const MODEL = Symbol("Logistic_p0.5")
include(joinpath(@__DIR__, "..", "models.jl"))

using Svalinn
using Plots
using LaTeXStrings

default(fontfamily = "Computer Modern")

# ---------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------
θ_targets_kyr = [0.0, 0.5, 3.0, 20.0, 100.0]   # nearest calibrated θ is used
span          = 2.0      # Ma shown in the left column
burnin        = 0.5      # Ma discarded before the plotted span
zoom_widths   = [0.100, 0.010]   # Ma (100 kyr, 10 kyr) shown in the middle/right columns
saveat        = 1e-5     # Ma (10 yr) output step, fine enough for the 10 kyr zoom
h0            = 0.5      # hysteresis threshold, same as the calibration and Test 1
seeds         = [42, 7, 2026]    # one figure per seed

# ---------------------------------------------------------------------------------------
# Calibrated (θ, σ) table — converged rows only
# ---------------------------------------------------------------------------------------
calib_file = joinpath(@__DIR__, "data", "sigma_calibration.txt")
isfile(calib_file) || error("Run calibrate_sigma_theta.jl in this folder first ($calib_file not found).")

θ_table = Float64[]
σ_table = Float64[]
for line in Iterators.drop(eachline(calib_file), 1)
    isempty(line) && continue
    c = split(line, '\t')
    c[6] == "true" || continue
    push!(θ_table, parse(Float64, c[2]))
    push!(σ_table, parse(Float64, c[3]))
end

# Nearest calibrated θ (in log scale; θ = 0 matched exactly)
function nearest_row(θ_kyr)
    θ_kyr == 0 && return findfirst(==(0.0), θ_table)
    pos = findall(>(0), θ_table)
    return pos[argmin(abs.(log.(θ_table[pos]) .- log(θ_kyr / 1000)))]
end
rows = unique(nearest_row.(θ_targets_kyr))

# ---------------------------------------------------------------------------------------
# Simulate and plot
# ---------------------------------------------------------------------------------------
θ_label(θ) = θ == 0 ? L"\theta = 0\ \mathrm{(white\ noise)}" :
                      latexstring("\\theta = $(round(1000θ, sigdigits = 3))\\ \\mathrm{kyr}")

kyr_label(w) = "$(round(Int, 1000w)) kyr"

function plot_instance(seed)
    panels = Plots.Plot[]
    for (k, i) in enumerate(rows)
        θ, σ = θ_table[i], σ_table[i]
        ds = simulate_model(; model = MODEL, θ = θ, σ = σ,
                            tspan = (-(span + burnin), 0.0), saveat = saveat, seed = seed,
                            detect_reversals = true, criterion = :Gammaitoni1998, h0 = h0)
        t    = ds.time
        x    = [v.value for v in ds.value]
        rev  = filter(>=(-span), ds.reversals)
        keep = t .>= -span
        t, x = t[keep], x[keep]

        # Zoom windows: centred on the reversal closest to the middle of the record
        t_mid = -span / 2
        t_c   = isempty(rev) ? t_mid : rev[argmin(abs.(rev .- t_mid))]
        t_c   = clamp(t_c, -span + zoom_widths[1] / 2, -zoom_widths[1] / 2)
        is_last = k == length(rows)

        # --- left: full span ---
        step = max(1, length(t) ÷ 20_000)          # thin for plotting only
        pl = plot(t[1:step:end], x[1:step:end]; color = :black, lw = 0.5, label = false,
                  xlims = (-span, 0), ylims = (-2.2, 2.2),
                  ylabel = "dipole (norm.)", title = θ_label(θ), titlefontsize = 10,
                  xlabel = is_last ? "Time (Ma)" : "")
        hline!(pl, [-h0, h0]; color = :gray, ls = :dash, lw = 0.8, label = false)
        vline!(pl, rev; color = :firebrick, lw = 0.6, alpha = 0.6, label = false)
        vspan!(pl, [t_c - zoom_widths[1] / 2, t_c + zoom_widths[1] / 2];
               color = :steelblue, alpha = 0.25, label = false)
        annotate!(pl, -span + 0.02 * span, 1.9,
                  text("$(length(rev)) reversals, σ = $(round(σ, sigdigits = 4))", 8, :left))
        push!(panels, pl)

        # --- zooms (time in kyr relative to the window centre) ---
        for (j, w) in enumerate(zoom_widths)
            in_w = abs.(t .- t_c) .<= w / 2
            tz   = 1000 .* (t[in_w] .- t_c)
            st   = max(1, count(in_w) ÷ 20_000)
            revz = 1000 .* (filter(r -> abs(r - t_c) <= w / 2, rev) .- t_c)
            pz = plot(tz[1:st:end], x[in_w][1:st:end]; color = :steelblue, lw = 0.7,
                      label = false, xlims = (-500w, 500w), ylims = (-2.2, 2.2),
                      title = "$(kyr_label(w)) around t = $(round(t_c, digits = 3)) Ma",
                      titlefontsize = 9, xlabel = is_last ? "Time relative to centre (kyr)" : "")
            hline!(pz, [-h0, h0]; color = :gray, ls = :dash, lw = 0.8, label = false)
            vline!(pz, revz; color = :firebrick, lw = 1, label = false)
            if j < length(zoom_widths)
                wn = zoom_widths[j + 1]
                vspan!(pz, [-500wn, 500wn]; color = :steelblue, alpha = 0.25, label = false)
            end
            push!(panels, pz)
        end
        println("seed $seed, θ = $(round(1000θ, sigdigits = 3)) kyr, σ = $(round(σ, sigdigits = 4)): " *
                "$(length(rev)) reversals in $span Ma, zooms centred at $(round(t_c, digits = 4)) Ma")
    end

    ncol = 1 + length(zoom_widths)
    return plot(panels...; layout = grid(length(rows), ncol; widths = [0.5, 0.25, 0.25]),
                size = (1300, 230 * length(rows)), left_margin = 4Plots.mm,
                bottom_margin = 2Plots.mm,
                plot_title = "$(MODEL), seed $seed", plot_titlefontsize = 11)
end

figure_dir = joinpath(@__DIR__, "figures")
mkpath(figure_dir)
for seed in seeds
    fig  = plot_instance(seed)
    file = joinpath(figure_dir, "$(MODEL)_trajectories_seed$(seed).pdf")
    savefig(fig, file)
    println("Saved to $file")
end

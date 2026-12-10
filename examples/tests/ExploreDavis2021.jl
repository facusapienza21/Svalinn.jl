# Trajectories of the Davis2021 model for a few correlation times θ, using the calibrated
# σ(θ) from examples/tests/data/sigma_calibration.txt (so every row has the same mean
# chron length).
#
# One row per θ:
#   left  — 2 Ma of trajectory, with detected reversals (±h0 hysteresis) marked
#   right — 10 kyr zoom centred on a reversal near the middle of the record
#
#   julia --project=examples examples/tests/ExploreDavis2021.jl

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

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
zoom_width    = 0.010    # Ma (10 kyr) shown in the right column
saveat        = 1e-5     # Ma (10 yr) output step, fine enough for the zoom
h0            = 0.5      # hysteresis threshold, same as the calibration and Test 1
seed          = 42

# ---------------------------------------------------------------------------------------
# Calibrated (θ, σ) table — converged rows only
# ---------------------------------------------------------------------------------------
calib_file = joinpath(@__DIR__, "data", "sigma_calibration.txt")
isfile(calib_file) || error("Run examples/tests/calibrate_sigma_theta.jl first ($calib_file not found).")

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

panels = Plots.Plot[]
for (k, i) in enumerate(rows)
    θ, σ = θ_table[i], σ_table[i]
    ds = simulate(; model = :Davis2021, θ = θ, σ = σ,
                  tspan = (-(span + burnin), 0.0), saveat = saveat, seed = seed,
                  detect_reversals = true, criterion = :Gammaitoni1998, h0 = h0)

    t   = ds.time
    x   = [v.value for v in ds.value]
    rev = filter(>=(-span), ds.reversals)
    keep = t .>= -span
    t, x = t[keep], x[keep]

    # Zoom window: centred on the reversal closest to the middle of the record
    t_mid = -span / 2
    t_c   = isempty(rev) ? t_mid : rev[argmin(abs.(rev .- t_mid))]
    t_c   = clamp(t_c, -span + zoom_width / 2, -zoom_width / 2)
    in_zoom = abs.(t .- t_c) .<= zoom_width / 2

    is_last = k == length(rows)

    # --- left: 2 Ma ---
    step = max(1, length(t) ÷ 20_000)          # thin for plotting only
    pl = plot(t[1:step:end], x[1:step:end]; color = :black, lw = 0.5, label = false,
              xlims = (-span, 0), ylims = (-2.2, 2.2),
              ylabel = L"X / \bar{X}", title = θ_label(θ), titlefontsize = 10,
              xlabel = is_last ? "Time (Ma)" : "")
    hline!(pl, [-h0, h0]; color = :gray, ls = :dash, lw = 0.8, label = false)
    vline!(pl, rev; color = :firebrick, lw = 0.6, alpha = 0.6, label = false)
    vspan!(pl, [t_c - zoom_width / 2, t_c + zoom_width / 2];
           color = :steelblue, alpha = 0.25, label = false)
    annotate!(pl, -span + 0.02 * span, 1.9,
              text("$(length(rev)) reversals, σ = $(round(σ, sigdigits = 4))", 8, :left))

    # --- right: 10 kyr zoom (time in kyr relative to the window centre) ---
    tz  = 1000 .* (t[in_zoom] .- t_c)
    revz = 1000 .* (filter(r -> abs(r - t_c) <= zoom_width / 2, rev) .- t_c)
    pr = plot(tz, x[in_zoom]; color = :steelblue, lw = 0.8, label = false,
              xlims = (-500zoom_width, 500zoom_width), ylims = (-2.2, 2.2),
              title = latexstring("\\mathrm{zoom\\ at}\\ t = $(round(t_c, digits = 3))\\ \\mathrm{Ma}"),
              titlefontsize = 10, xlabel = is_last ? "Time relative to centre (kyr)" : "")
    hline!(pr, [-h0, h0]; color = :gray, ls = :dash, lw = 0.8, label = false)
    vline!(pr, revz; color = :firebrick, lw = 1, label = false)

    push!(panels, pl, pr)
    println("θ = $(round(1000θ, sigdigits = 3)) kyr, σ = $(round(σ, sigdigits = 4)): " *
            "$(length(rev)) reversals in $span Ma, zoom centred at $(round(t_c, digits = 4)) Ma")
end

fig = plot(panels...; layout = grid(length(rows), 2; widths = [0.68, 0.32]),
           size = (1100, 230 * length(rows)), left_margin = 4Plots.mm,
           bottom_margin = 2Plots.mm)

figure_dir = joinpath(@__DIR__, "figures")
mkpath(figure_dir)
savefig(fig, joinpath(figure_dir, "davis2021_trajectories.pdf"))
println("Saved to $(joinpath(figure_dir, "davis2021_trajectories.pdf"))")
display(fig)

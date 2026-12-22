# Quick start: load paleomagnetic data and simulate the four models over the last 2 Ma.
#
# Run from the root of the repository:
#   julia --project=examples/quick_start -e 'using Pkg; Pkg.develop(path = "."); Pkg.instantiate()'
#   julia --project=examples/quick_start examples/quick_start/quick_start.jl
#
# Saves two figures in examples/quick_start/figures/.

ENV["GKSwstype"] = "100"   # headless plotting: no window opens

using Svalinn
using Plots
using LaTeXStrings
using Random

datasets_dir = joinpath(@__DIR__, "..", "datasets")   # input data shared by all examples
figures_dir = joinpath(@__DIR__, "figures")
mkpath(figures_dir)

# Colors (Flat UI palette, dark shades)
const BLUE = colorant"#2980b9"
const RED = colorant"#c0392b"
const GREEN = colorant"#27ae60"
const PURPLE = colorant"#8e44ad"
const ORANGE = colorant"#d35400"
const NAVY = colorant"#2c3e50"

# Paleointensity values of a dataset as a plain vector
vals(ds) = [x.value for x in ds.value]

# ======================================================================================
# 1. Data
# ======================================================================================
# All times are in Ma, with the past at negative times.

# Polarity timescale of Cande & Kent (1995): the file lists the normal chrons (start and
# stop ages, positive), here the last 2 Ma
gpts = read_polarity(joinpath(datasets_dir, "GPTS_CK95.txt"); name = :GPTS_CK95, min_age = 2.0)

# Signed syntheses of the axial dipole moment, 0–2 Ma at 1 kyr (SynthesisDataset). They
# follow the sign of the Gauss coefficient g₁⁰: negative in normal chrons such as Brunhes.
padm2m = read_synthesis(joinpath(datasets_dir, "PADM2Mstar.mat"); name = :PADM2M)
sint2000 = read_synthesis(joinpath(datasets_dir, "Sint2000.mat"); name = :Sint2000)

# Relative paleointensity (RPI) records from sediment cores, irregularly sampled and
# unsigned (RawDataCollection, one RawData per core). We show three cores that cover
# the full 2 Ma.
rpi = read_rpi(joinpath(datasets_dir, "Ziegler2011_RPI.csv"); name = :Ziegler2011, min_age = 2.0)
rpi_cores = [Symbol("ODP 984"), Symbol("ODP 1010"), Symbol("md97-2143")]
rpi_records = [only(filter(r -> r.name == core, rpi.datasets)) for core in rpi_cores]
# Legend labels (GR's LaTeX renders a hyphen as a minus sign, so use an en dash)
rpi_labels = [L"\textrm{ODP\ 984}", L"\textrm{ODP\ 1010}", L"\textrm{MD97–2143}"]

println("Read $(length(gpts.start)) normal chrons, PADM2M ($(length(padm2m.time)) points), " *
        "Sint-2000 ($(length(sint2000.time)) points) and $(length(rpi.datasets)) RPI records")

# Figure 1: (a) polarity, (b) syntheses, (c) RPI records
p_gpts = plot(; title = L"\textrm{(a)\ Polarity\ timescale\ (CK95):\ normal\ chrons\ in\ black}",
              ylims = (0, 1), yticks = false, legend = false)
for (age_start, age_stop) in zip(gpts.start, gpts.stop)
    plot!(p_gpts, Shape([-age_stop, -age_start, -age_start, -age_stop], [0, 0, 1, 1]);
          color = NAVY, linecolor = NAVY, label = false)
end

p_syn = plot(padm2m.time, vals(padm2m); label = L"\textrm{PADM2M}", color = BLUE, lw = 0.8,
             title = L"\textrm{(b)\ Axial\ dipole\ moment\ syntheses}",
             ylabel = L"\textrm{signed\ dipole\ moment\ (normalized)}")
plot!(p_syn, sint2000.time, vals(sint2000); label = L"\textrm{Sint–2000}", color = RED, lw = 0.8)
hline!(p_syn, [0.0]; color = :black, lw = 0.5, ls = :dash, label = false)

p_rpi = plot(; title = L"\textrm{(c)\ Relative\ paleointensity\ records}",
             ylabel = L"\textrm{RPI}", xlabel = L"\textrm{Time\ (Ma)}")
for (record, label, color) in zip(rpi_records, rpi_labels, (GREEN, PURPLE, ORANGE))
    plot!(p_rpi, record.time, vals(record); label = label, color = color, lw = 0.6)
end

fig_data = plot(p_gpts, p_syn, p_rpi;
                layout = grid(3, 1; heights = [0.12, 0.44, 0.44]), size = (900, 750),
                link = :x, xlims = (-2.0, 0.0), titlefont = font(10), legend = :bottomleft,
                left_margin = 8Plots.mm)
savefig(fig_data, joinpath(figures_dir, "figure_quick_start_data.pdf"))

# ======================================================================================
# 2. Models
# ======================================================================================
# `simulate(; model = ...)` returns a SynthesisDataset. With `detect_reversals = true`,
# its `reversals` field holds the times of the polarity reversals.

tspan = (-2.0, 0.0)   # Ma: the last 2 Ma
saveat = 0.001        # Ma: output every 1 kyr

# Seed the global random number generator before each stochastic model, so every run
# gives the same trajectories (G12 is deterministic)
models = [
    (symbol = :Davis2021, seed = 1, ylabel = L"X/\bar{X}",
     title = L"\textrm{DB21:\ colored\ noise\ (Davis\ and\ Buffett,\ 2021)}"),
    (symbol = :DW, seed = 2, ylabel = L"X/\bar{X}",
     title = L"\textrm{DW:\ double\ well,\ white\ noise\ (Morzfeld\ and\ Buffett,\ 2019)}"),
    (symbol = :P09, seed = 3, ylabel = L"R \cos(u + \delta)",
     title = L"\textrm{P09:\ stochastic\ phase\ model\ (P\'{e}tr\'{e}lis\ et\ al.,\ 2009)}"),
    (symbol = :G12, seed = 4, ylabel = L"D/\sqrt{2}",
     title = L"\textrm{G12:\ deterministic\ model\ with\ three\ modes\ (Gissinger,\ 2012)}"),
]

simulations = map(models) do m
    Random.seed!(m.seed)
    ds = simulate(; model = m.symbol, tspan = tspan, saveat = saveat, detect_reversals = true)
    println("$(rpad(m.symbol, 10)) $(length(ds.time)) points, $(length(ds.reversals)) reversals")
    ds
end

# Figure 2: one panel per model
panels = map(enumerate(models)) do (i, m)
    ds = simulations[i]
    p = plot(ds.time, vals(ds); title = m.title, ylabel = m.ylabel, legend = false,
             color = NAVY, lw = 0.5,
             xlabel = (i == length(models) ? L"\textrm{Time\ (Ma)}" : ""))
    hline!(p, [0.0]; color = RED, lw = 0.6, ls = :dash)
    p
end

fig_models = plot(panels...; layout = (length(models), 1), size = (900, 900), link = :x,
                  xlims = tspan, titlefont = font(10), left_margin = 8Plots.mm)
savefig(fig_models, joinpath(figures_dir, "figure_quick_start_models.pdf"))

println("Figures saved in $(abspath(figures_dir))")

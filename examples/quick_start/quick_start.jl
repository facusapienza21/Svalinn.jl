# # Quick start
#
# This tutorial reads the paleomagnetic data used by `Svalinn.jl` and simulates the four models of the package over the last 2 Ma.
#md # It is generated from the script [`examples/quick_start/quick_start.jl`](https://github.com/facusapienza21/Svalinn.jl/blob/main/examples/quick_start/quick_start.jl), which runs the same code.
#
# ## Running the script
#
# The example has its own small environment.
# From the root of the repository, install it once and run the script:
#
# ```bash
# julia --project=examples/quick_start -e 'using Pkg; Pkg.develop(path = "."); Pkg.instantiate()'
# julia --project=examples/quick_start examples/quick_start/quick_start.jl
# ```
#
# The script saves the figures of this page as PDF in `examples/quick_start/figures/`.
#
# ## Setup

ENV["GKSwstype"] = "100"                    # headless plotting: no window opens #src

using Svalinn
using Plots
using LaTeXStrings
using Random

datasets_dir = joinpath(pkgdir(Svalinn), "examples", "datasets")   # input data of all examples
figures_dir = joinpath(@__DIR__, "figures")  #src
mkpath(figures_dir)                          #src

## Colors (Flat UI palette, dark shades)
const BLUE = colorant"#2980b9"
const RED = colorant"#c0392b"
const NAVY = colorant"#2c3e50"

## Paleointensity values of a dataset as a plain vector
vals(ds) = [x.value for x in ds.value]
nothing #hide

# ## Data
#
# ### Single scalar data
#
# First, let's take a look at the different types of data we will be working on in Svalinn.
# Most of the time we will be dealing with single scalar observations or timeseries.
# - Time: All times are in Ma, with the past at negative times. This follows the geological convention.
# - Values: The paleomagnetic data are one of 3 kinds of records, each into its own container (see [Data](../data.md)).
#
# Let's look at the different type of data.
# Rocks can lock the absolute value of the ancient magnetic field of the Earth (e.g., igneous rocks).
# This observations correspond to single absolute values and can be defined using `Svalinn.AbsolutePaleointensity` (see [`AbsolutePaleointensity`](@ref) and [Data](../data.md)).

abs_magnetization = AbsolutePaleointensity(7.6e22)

# The type does not fix the units.
# Here the value is a virtual axial dipole moment (VADM) in A m², close to the present-day dipole moment.
# Sometimes we will like to provide a sign (positive or negative) to the value of absolute
# intensity, for example, when knowing the polarity of the field. In that case, we instead define: 

signed_magnetization = SignedPaleointensity(-7.6e22)

# Finally, when working with re-scaled paleointensities is useful to work instead with `RelativePaleointensity`:

rel_magnetization = RelativePaleointensity(abs_magnetization.value / 5.23e22)

# Relative values have no units: they are normalized by a reference value (see [`RelativePaleointensity`](@ref)).
# Here the reference is the equilibrium dipole moment of DB21, ``\bar{X} = 5.23 \times 10^{22}`` A m², so the value is about 1.45.
#
# ### Time series
#
# `Svalinn.jl` can also read and define time series of the different paleointensity data.
# For example, the function `read_synthesis` returns a `SynthesisDataset` on a regular time axis.
# These can be use to construct a dataset for the PADM2M and Sint-2000 syntheses of the axial dipole moment covering the last 0–2 Ma at 1 kyr.
# PADM2M is the model of [Ziegler_Constable_Johnson_Tauxe_2011](@citet), and Sint-2000 the stack of [Valet_Meynadier_Guyodo_2005](@citet).
#
# The datasets of this tutorial are published data from other authors, redistributed in `examples/datasets/` with their sources and licenses (see the README in that folder).
# If you use them, cite the original references.

padm2m = read_synthesis(joinpath(datasets_dir, "PADM2Mstar.mat"); name = :PADM2M)
sint2000 = read_synthesis(joinpath(datasets_dir, "Sint2000.mat"); name = :Sint2000)
nothing #hide

# We can examine these dataset and confirm they are time series with `SignedPaleointensity`:

@show padm2m.name
@show padm2m.time[begin:5]
@show padm2m.value[begin:5]

# Both syntheses over the last 2 Ma:

fig_syn = plot(padm2m.time, vals(padm2m); label = L"\textrm{PADM2M}", color = BLUE, lw = 0.8,
               title = L"\textrm{Axial\ dipole\ moment\ syntheses}",
               ylabel = L"\textrm{signed\ dipole\ moment\ (normalized)}",
               xlabel = L"\textrm{Time\ (Ma)}", xlims = (-2.0, 0.0), size = (900, 350),
               titlefont = font(10), legend = :bottomleft,
               left_margin = 8Plots.mm, bottom_margin = 2Plots.mm)
plot!(fig_syn, sint2000.time, vals(sint2000); label = L"\textrm{Sint–2000}", color = RED, lw = 0.8)
hline!(fig_syn, [0.0]; color = :black, lw = 0.5, ls = :dash, label = false)
savefig(fig_syn, joinpath(figures_dir, "figure_quick_start_syntheses.pdf"))   #src
fig_syn

# We can also read the geomagnetic polarity timescale.
# The function `read_polarity` returns a `PolarityDataset`: the start and stop ages (positive, in Ma) of the chrons listed in the file.
# The polarity timescale of [Cande_Kent_1995](@citet) lists the normal chrons; we keep the last 2 Ma.

gpts = read_polarity(joinpath(datasets_dir, "GPTS_CK95.txt"); name = :GPTS_CK95, min_age = 2.0)
nothing #hide

# The normal chrons of the last 2 Ma, in black:

fig_gpts = plot(; title = L"\textrm{Polarity\ timescale\ (CK95):\ normal\ chrons\ in\ black}",
                ylims = (0, 1), yticks = false, legend = false,
                xlabel = L"\textrm{Time\ (Ma)}", xlims = (-2.0, 0.0), size = (900, 150),
                titlefont = font(10), left_margin = 8Plots.mm, bottom_margin = 4Plots.mm)
for (age_start, age_stop) in zip(gpts.start, gpts.stop)
    plot!(fig_gpts, Shape([-age_stop, -age_start, -age_start, -age_stop], [0, 0, 1, 1]);
          color = NAVY, linecolor = NAVY, label = false)
end
savefig(fig_gpts, joinpath(figures_dir, "figure_quick_start_polarity.pdf"))   #src
fig_gpts

# We can also read time series of relative paleointensities (RPIs).
# `read_rpi` returns a `RawDataCollection`, with one `RawData` per sediment core.
# The records are those compiled by [Ziegler_Constable_Johnson_Tauxe_2011](@citet) to build PADM2M; each record is the work of its original authors, cited there.
# The relative paleointensity (RPI) records are unsigned, and each has its own irregular time axis.
# We show three cores that cover the full 2 Ma.

rpi = read_rpi(joinpath(datasets_dir, "Ziegler2011_RPI.csv"); name = :Ziegler2011, min_age = 2.0)
rpi_cores = [Symbol("ODP 984"), Symbol("ODP 1010"), Symbol("md97-2143")]
rpi_records = [only(filter(r -> r.name == core, rpi.datasets)) for core in rpi_cores]
rpi_labels = ["ODP 984", "ODP 1010", "MD97-2143"]
nothing #hide

# The RPI records have arbitrary scales, so we standardize each one (zero mean, unit standard deviation) and shift them vertically, as in the figures of our papers:

## Zero mean and unit standard deviation
standardize(v) = (μ = sum(v) / length(v); (v .- μ) ./ sqrt(sum(abs2, v .- μ) / (length(v) - 1)))

offset = 5.0   # vertical spacing between records, in standard deviations
fig_rpi = plot(; title = L"\textrm{Relative\ paleointensity\ records}",
               xlabel = L"\textrm{Time\ (Ma)}", xlims = (-2.0, 0.0), size = (900, 350),
               framestyle = :box, grid = :none, legend = false, titlefont = font(10),
               left_margin = 8Plots.mm, bottom_margin = 2Plots.mm)
for (k, record) in enumerate(rpi_records)
    y0 = (k - 1) * offset
    y = standardize(vals(record)) .+ y0
    hline!(fig_rpi, [y0]; color = :lightgray, lw = 0.6)
    plot!(fig_rpi, record.time, y; color = :gray, lw = 0.8)
    scatter!(fig_rpi, record.time, y; color = :gray, markersize = 2, markerstrokewidth = 0)
end
plot!(fig_rpi; yticks = ((0:(length(rpi_records) - 1)) .* offset, rpi_labels), tickfontsize = 6)
savefig(fig_rpi, joinpath(figures_dir, "figure_quick_start_rpi.pdf"))   #src
fig_rpi

# ## Models
#
# `Svalinn.jl` simulates the axial dipole with four models (see [Models](../models.md)).
# We start with one of them, DB21, and look at what a simulation returns.
#
# ### A first model: DB21
#
# The model of [Davis_Buffett_2021](@citet) describes the axial dipole moment ``X`` as a particle in a double-well potential, driven by colored (Ornstein–Uhlenbeck) noise ``\zeta``:
#
# ```math
# \begin{aligned}
# dX &= \left[-\gamma \frac{X}{\bar{X}}\left(|X| - \bar{X}\right) + \bar{g}\,\zeta\right] dt, \\
# d\zeta &= -\frac{\zeta}{\theta}\, dt + \sqrt{\frac{2\sigma}{\theta}}\, dW.
# \end{aligned}
# ```
#
# The two stable states ``\pm\bar{X}`` are the two polarities.
# The noise ``\zeta`` has stationary variance ``\sigma`` and correlation time ``\theta``.
#
# `simulate(; model = :Davis2021)` runs the model.
# We simulate the last 2 Ma (`tspan`), save the dipole every 1 kyr (`saveat`), and record the polarity reversals (`detect_reversals`).
# The model draws from the global random number generator, so we fix its seed to make the run reproducible.

tspan = (-2.0, 0.0)   # Ma: the last 2 Ma
saveat = 0.001        # Ma: output every 1 kyr

Random.seed!(1)
db21 = simulate(; model = :Davis2021, tspan = tspan, saveat = saveat, detect_reversals = true)

# The result is a `SynthesisDataset`, the same container as the PADM2M and Sint-2000 syntheses above:

@show db21.name
@show db21.time[begin:5]
@show db21.value[begin:5]

# The values are ``X/\bar{X}``, so the two stable states sit at ``\pm 1``.
# The `reversals` field holds the times (Ma) of the polarity reversals, detected with a hysteresis threshold `h0 = 0.5` (see [`reversal_callback`](@ref)):

db21.reversals

# The trajectory, with the reversals as vertical lines:

fig_db21 = plot(db21.time, vals(db21); color = NAVY, lw = 0.5, label = false,
                title = L"\textrm{DB21:\ one\ trajectory\ and\ its\ reversals}",
                ylabel = L"X/\bar{X}", xlabel = L"\textrm{Time\ (Ma)}", xlims = tspan,
                size = (900, 300), titlefont = font(10),
                left_margin = 8Plots.mm, bottom_margin = 2Plots.mm)
hline!(fig_db21, [0.0]; color = RED, lw = 0.6, ls = :dash, label = false)
vline!(fig_db21, db21.reversals; color = :gray, lw = 0.6, alpha = 0.7, label = false)
savefig(fig_db21, joinpath(figures_dir, "figure_quick_start_db21.pdf"))   #src
fig_db21

# ### Model parameters
#
# Keyword arguments of `simulate` set the parameters of the model (see [`Svalinn.simulate_Davis2021`](@ref) for the full list).
# Their defaults are the values of DB21:
#
# | Keyword | Meaning | Default |
# |:-- |:-- |:-- |
# | `γ` | relaxation rate (Myr⁻¹) | `100.0` |
# | `X̄` | equilibrium dipole moment (A m²) | `5.23e22` |
# | `ḡ` | coupling of the noise to the dipole | `√6.8e46` |
# | `θ` | correlation time of the noise (Myr) | `0.5e-3` (0.5 kyr) |
# | `σ` | stationary variance of the noise | `1/(2θ)` |
#
# Times are in Myr, so `θ = 10e-3` is a correlation time of 10 kyr.
# With the default `σ = 1/(2θ)`, the product ``\theta\sigma`` stays fixed when ``\theta`` changes:

Random.seed!(1)
db21_10kyr = simulate(; model = :Davis2021, θ = 10e-3, tspan = tspan, saveat = saveat,
                      detect_reversals = true)
println("θ = 0.5 kyr: $(length(db21.reversals)) reversals; θ = 10 kyr: $(length(db21_10kyr.reversals)) reversals")

# The number of reversals depends on ``\theta``.
# In [sapienza2026memory](@citet), ``\sigma`` is calibrated for each ``\theta`` so that the mean chron length matches the one of DB21.
#
# ### All four models
#
# The same call runs each model of the package; only `model` changes.
#
# | `model` | Model | Returned dipole |
# |:-- |:-- |:-- |
# | `:Davis2021` | DB21, colored noise [Davis_Buffett_2021](@cite) | ``X/\bar{X}`` |
# | `:DW` | Double well with white noise [Morzfeld_Buffett_2019](@cite), the ``\theta = 0`` limit of DB21 | ``X/\bar{X}`` |
# | `:P09` | Stochastic phase model [Petrelis_Fauve_Dormy_Valet_2009](@cite) | ``R\cos(u + \delta)`` |
# | `:G12` | Deterministic model with three modes [Gissinger_2012](@cite) | ``D/\sqrt{2}`` |
#
# P09 and G12 return their own dimensionless dipole.
# The stochastic models get one seed each; G12 is deterministic.
# DB21 uses seed 1 again, so its trajectory is the one above.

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
nothing #hide

# One trajectory of each model:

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
savefig(fig_models, joinpath(figures_dir, "figure_quick_start_models.pdf"))   #src
println("Figures saved in $(abspath(figures_dir))")                           #src
fig_models

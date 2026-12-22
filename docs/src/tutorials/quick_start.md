# Quick start

This tutorial reads the paleomagnetic data used by `Svalinn.jl` and simulates the four models of the package over the last 2 Ma.
The full script is [`examples/quick_start/quick_start.jl`](https://github.com/facusapienza21/Svalinn.jl/blob/main/examples/quick_start/quick_start.jl).

## Running the script

The example has its own small environment.
From the root of the repository, install it once and run the script:

```bash
julia --project=examples/quick_start -e 'using Pkg; Pkg.develop(path = "."); Pkg.instantiate()'
julia --project=examples/quick_start examples/quick_start/quick_start.jl
```

It saves two figures in `examples/quick_start/figures/`.

## Data

All times are in Ma, with the past at negative times.
`Svalinn.jl` reads three kinds of records, each into its own container (see [Data](../data.md)):

```julia
using Svalinn

datasets_dir = joinpath("examples", "datasets")

# Polarity timescale (CK95): start and stop ages of the normal chrons of the last 2 Ma
gpts = read_polarity(joinpath(datasets_dir, "GPTS_CK95.txt"); name = :GPTS_CK95, min_age = 2.0)

# Signed syntheses of the axial dipole moment, 0–2 Ma at 1 kyr
padm2m = read_synthesis(joinpath(datasets_dir, "PADM2Mstar.mat"); name = :PADM2M)
sint2000 = read_synthesis(joinpath(datasets_dir, "Sint2000.mat"); name = :Sint2000)

# Relative paleointensity (RPI) records of sediment cores, irregularly sampled
rpi = read_rpi(joinpath(datasets_dir, "Ziegler2011_RPI.csv"); name = :Ziegler2011, min_age = 2.0)
```

- `read_polarity` returns a `PolarityDataset`: the start and stop ages (positive, in Ma) of the chrons listed in the file, here the normal ones.
- `read_synthesis` returns a `SynthesisDataset` on a regular time axis.
  The PADM2M and Sint-2000 files follow the sign of the Gauss coefficient ``g_1^0``: they are negative during normal chrons such as Brunhes.
- `read_rpi` returns a `RawDataCollection`, with one `RawData` per core.
  The records are unsigned and each has its own time axis.

The values of a dataset are typed paleointensities; `[x.value for x in ds.value]` gives a plain vector, as in

```julia
using Plots

vals(ds) = [x.value for x in ds.value]
core = only(filter(r -> r.name == Symbol("ODP 984"), rpi.datasets))
plot(core.time, vals(core))
```

The script plots the polarity timescale, the two syntheses and three RPI records (ODP 984, ODP 1010 and MD97-2143) in `figure_quick_start_data.pdf`.

## Models

`simulate(; model = ...)` returns a `SynthesisDataset` of the simulated dipole (see [Models](../models.md)).
With `detect_reversals = true`, its `reversals` field holds the times of the polarity reversals:

```julia
using Random

for model in (:Davis2021, :DW, :P09, :G12)
    Random.seed!(1)   # reproducible trajectories
    ds = simulate(; model = model, tspan = (-2.0, 0.0), saveat = 0.001, detect_reversals = true)
    println(model, ": ", length(ds.reversals), " reversals")
end
```

- `tspan = (-2.0, 0.0)` simulates the last 2 Ma, and `saveat = 0.001` returns the dipole every 1 kyr.
- `:Davis2021` and `:DW` return ``X/\bar{X}``, so the stable states sit at ``\pm 1``; `:P09` and `:G12` return their own dimensionless dipole (``R\cos(u + \delta)`` and ``D/\sqrt{2}``).
- The stochastic models draw from the global random number generator, so `Random.seed!` makes the runs reproducible.
  G12 is deterministic.

The script plots one trajectory of each model in `figure_quick_start_models.pdf`.

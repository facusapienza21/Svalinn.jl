# Quick start

`quick_start.jl` shows the basic use of Svalinn: it reads the paleomagnetic data and simulates the four models of the package over the last 2 Ma.

The script is also the tutorial "Quick start" of the documentation: `docs/make.jl` turns it into a page with [Literate.jl](https://github.com/fredrikekre/Literate.jl) and runs its code.
Text lines start with `# `; lines that end with `#src` (saving the figures) run only in the script.

It saves two figures in `figures/`:

| Figure | Content |
|---|---|
| `figure_quick_start_data.pdf` | (a) CK95 polarity timescale, (b) PADM2M and Sint-2000 axial dipole moment syntheses, (c) three relative paleointensity (RPI) records |
| `figure_quick_start_models.pdf` | One simulated trajectory of each model: DB21 (`:Davis2021`), DW, P09 and G12 |

## Running

From the root of the repository, install the environment once and run the script:

```bash
julia --project=examples/quick_start -e 'using Pkg; Pkg.develop(path = "."); Pkg.instantiate()'
julia --project=examples/quick_start examples/quick_start/quick_start.jl
```

The first command adds this checkout of Svalinn to the environment.
The script runs in about 30 seconds, after a few minutes of precompilation the first time.
Every stochastic model is seeded, so the figures are the same at every run.

## Data

The script reads the files in [`examples/datasets/`](../datasets), which are published data from other authors under their own licenses.
Please cite the original sources when you use them (see the README in that folder).

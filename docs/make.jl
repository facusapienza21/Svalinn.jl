using Pkg

# Run from the `docs` directory, whatever the caller's working directory
cd(@__DIR__)
Pkg.activate(".")

# Package to document: this repo by default, or another checkout (e.g. a working tree on
# another branch) given by `SVALINN_PATH`
svalinn_path = get(ENV, "SVALINN_PATH", joinpath(@__DIR__, ".."))
@info "Documenting Svalinn from $(abspath(svalinn_path))"
Pkg.develop(PackageSpec(path = svalinn_path))
Pkg.instantiate()

# Headless plotting (no GKS windows)
ENV["GKSwstype"] = "100"

using Documenter
using DocumenterCitations
using Literate
using Svalinn

# Tutorials: generated from the example scripts by Literate.jl. The code runs when the
# documentation is built (Documenter `@example` blocks), so the pages show its output.
# Build with threads (`julia -t auto docs/make.jl`): the filtering tutorial runs in parallel.
examples_dir  = joinpath(svalinn_path, "examples")
tutorials_dir = joinpath(@__DIR__, "src", "tutorials")

# Smaller likelihood grid in the documentation than in the script, for a short build
function docs_grid(s)
    for (a, b) in ("n_grid  = 30 " => "n_grid  = 15 ", "N_grid  = 2000 " => "N_grid  = 500  ")
        occursin(a, s) || error("docs_grid: `$a` not found in the filtering tutorial")
        s = replace(s, a => b)
    end
    return s
end

Literate.markdown(joinpath(examples_dir, "quick_start", "quick_start.jl"), tutorials_dir;
                  documenter = true, credit = false)
Literate.markdown(joinpath(examples_dir, "filtering", "particle_filter.jl"), tutorials_dir;
                  documenter = true, credit = false, preprocess = docs_grid)

DocMeta.setdocmeta!(Svalinn, :DocTestSetup, :(using Svalinn); recursive = true)

# Bibliography for `[key](@cite)` citations, listed in references.md
bib = CitationBibliography(joinpath(@__DIR__, "src", "refs.bib"); style = :authoryear)

makedocs(
    modules = [Svalinn],
    plugins = [bib],
    authors = "Facundo Sapienza <fsapienza@dm.uba.ar>",
    repo = Remotes.GitHub("facusapienza21", "Svalinn.jl"),
    sitename = "Svalinn.jl",
    format = Documenter.HTML(
        prettyurls = get(ENV, "CI", nothing) == "true",
        ansicolor = true,
        collapselevel = 3,
        assets = ["assets/custom.css"]
    ),
    pages = [
        "Home" => "index.md",
        "Tutorials" => [
            "Quick start" => "tutorials/quick_start.md",
            "Particle filter on synthetic data" => "tutorials/particle_filter.md"
        ],
        "How to use Svalinn" => [
            "Data" => "data.md",
            "Models" => "models.md",
            "Noise models" => "noise.md",
            "SDE solver" => "solver.md",
            "Reversals and chrons" => "reversals.md",
            "Statistics" => "statistics.md",
            "Observation models" => "observation_models.md",
            "Particle filter" => "particle_filter.md",
            "API" => "api.md"
        ],
        "References" => "references.md"
    ],
    checkdocs = :none,
    # Local reading: report broken references and docstring problems as warnings
    warnonly = true
)

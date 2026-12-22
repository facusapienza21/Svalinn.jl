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
using Svalinn

DocMeta.setdocmeta!(Svalinn, :DocTestSetup, :(using Svalinn); recursive = true)

makedocs(
    modules = [Svalinn],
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
        "How to use Svalinn" => [
            "Data" => "data.md",
            "Models" => "models.md",
            "SDE solver" => "solver.md",
            "Reversals and chrons" => "reversals.md",
            "Statistics" => "statistics.md",
            "API" => "api.md"
        ]
    ],
    checkdocs = :none,
    # Local reading: report broken references and docstring problems as warnings
    warnonly = true
)

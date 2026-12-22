# Instructions to build the documentation locally

To generate the documentation, from the repo root run:
```
julia docs/make.jl
```

The HTML goes to `docs/build/`.
Open `docs/build/index.html` in a browser, or serve it with LiveServer from the `docs` environment:
```julia
shell> cd docs/
pkg> activate .
julia> using LiveServer
julia> serve(dir = "build")
```

This prints a localhost link to open in a browser.

To render the docstrings of another checkout of Svalinn (e.g. a working tree on another branch), point `SVALINN_PATH` to it:
```
SVALINN_PATH=~/.julia/dev/Svalinn julia docs/make.jl
```

The topic pages list docstrings by source file.
Docstrings in files that a page does not list still appear on the API page.

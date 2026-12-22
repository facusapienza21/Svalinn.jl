# Data

Paleomagnetic records and simulated trajectories share the same containers.
Each paleointensity value carries its type (absolute, relative or signed), and datasets are parametrized by it.

A `SynthesisDataset` holds a time series on a single time axis, `RawData` and `RawDataCollection` hold irregularly sampled records, and a `PolarityDataset` holds a sequence of chrons.

## Types

```@autodocs
Modules = [Svalinn]
Pages = ["src/types.jl", "src/show.jl"]
```

## Readers and conversions

```@autodocs
Modules = [Svalinn]
Pages = ["src/utils.jl"]
```

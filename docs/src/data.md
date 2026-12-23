# Data

Paleomagnetic records and simulated trajectories share the same containers.
Each paleointensity value carries its type (absolute, relative or signed), and datasets are parametrized by it.
All times are in Ma, with the past at negative times.

## Paleointensity values

A paleointensity value is wrapped in a type that says what kind of measurement it is.
The type is a parameter of the datasets below, so a function can require, for example, a signed record.

```@docs
AbstractPaleointensity
AbsolutePaleointensity
RelativePaleointensity
SignedPaleointensity
```

## Datasets

All datasets are subtypes of `AbstractData`.

```@docs
AbstractData
```

### Synthetic time series

A `SynthesisDataset` holds a time series on a single time axis.
Common uses for this data structure include a synthesis of the axial dipole moment (PADM2M, Sint-2000) or a simulated trajectory using one of the models (see [Models](models.md)).

```@docs
SynthesisDataset
```

### Irregular records

`RawData` holds one irregularly sampled record, such as a sediment core, and `RawDataCollection` a named set of them.
This is used to handle relative paleointensity (RPIs) records observations.

```@docs
RawData
RawDataCollection
```

### Polarity timescales

A `PolarityDataset` holds a sequence of chrons.

```@docs
PolarityDataset
```

## Reading data

Each reader returns one of the datasets above.

### Polarity timescales

```@docs
read_polarity
```

### Syntheses of the axial dipole moment

```@docs
read_synthesis
```

### Relative paleointensity records

```@docs
read_rpi
```

## Working with datasets

### Signed and absolute records

```@docs
to_absolute
to_signed
```

### Resampling irregular records

`resample` interpolates a `RawData` onto a regular grid and returns a `SynthesisDataset`.

```@docs
resample
```

### Synthetic observation noise

```@docs
add_noise
```

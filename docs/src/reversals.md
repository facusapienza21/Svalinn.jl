# Reversals and chrons

Reversals are detected during the integration, by a zero crossing of the dipole or by a hysteresis criterion with threshold `h0`.
The reversal times recorded on a `SynthesisDataset` are then turned into a `PolarityDataset` of chrons.

```@autodocs
Modules = [Svalinn]
Pages = ["src/reversals.jl"]
```

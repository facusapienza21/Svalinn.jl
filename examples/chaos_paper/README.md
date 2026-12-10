# Figure 6 of "Noise Effects on Ordinal Pattern Statistics via Majorization"

This folder generates Figure 6 of

> Facundo Sapienza. **Noise Effects on Ordinal Pattern Statistics via Majorization.**
> arXiv preprint [arXiv:2608.22463](https://arxiv.org/abs/2608.22463) (2026).

Figure 6 compares four stochastic models of the geomagnetic dipole (G12, P09, DW and
Davis 2021), simulated with Svalinn, and two paleointensity syntheses (PADM2M and
Sint-2000) against the individual relative paleointensity records, using the ordinal
pattern majorization test. Figures 2–5 of the paper are generated in
[NoisyCE.jl](https://github.com/facusapienza21/NoisyCE.jl).

The same test is developed further in [`../tests/3_ordinal_pattern`](../tests/3_ordinal_pattern);
this folder keeps the version used for the paper, with its own pinned environment.

## Contents

```
figure6.jl                    script that generates the figure
Project.toml, Manifest.toml   pinned Julia environment
LocalPreferences.toml         precompilation setting, see below
figures/                      output: figure6.png (and figure6.pdf, rpi_fraction_tau.*)
```

The input data are read from [`../datasets`](../datasets), shared with the other
examples; see its README for the sources.

## Reproducing the figure

The figure was generated with **Julia 1.10.6**. Use that exact version: random number
streams can change between Julia releases. With [juliaup](https://github.com/JuliaLang/juliaup):

```bash
juliaup add 1.10.6
git clone https://github.com/facusapienza21/Svalinn.jl
cd Svalinn.jl
julia +1.10.6 --project=examples/chaos_paper -e 'using Pkg; Pkg.instantiate()'
julia +1.10.6 --project=examples/chaos_paper examples/chaos_paper/figure6.jl
```

By default the script skips the sweep over the embedding delay (the last panel, "Test
sensitivity to τ"), which takes far longer than the rest of the figure. That panel then
shows a placeholder. To reproduce the full Figure 6 of the paper, set
`run_tau_sweep = true` at the top of the script; this also writes the standalone
`rpi_fraction_tau.*` figure. For a quick check of the layout, set `template_mode = true`.

## Dependencies

`Manifest.toml` fixes the exact version of every package. Svalinn itself is used from
this repository (`path = "../.."`). Two dependencies are installed from GitHub at fixed
versions:

- [NoisyCE.jl](https://github.com/facusapienza21/NoisyCE.jl), the companion package of
  the paper, at tag `v1.0.0`.
- [StatsOrdinalPatterns.jl](https://github.com/facusapienza21/StatsOrdinalPatterns.jl):
  the majorization test `test_op_majorization` is proposed in the open pull request
  [JuliaDynamics/StatsOrdinalPatterns.jl#11](https://github.com/JuliaDynamics/StatsOrdinalPatterns.jl/pull/11).
  Until it is merged and released, the environment uses the author's fork at tag
  `chaos-paper-v1` (commit `b99dd0e`).

The Lorenz curve used by the script is defined locally, with the same definition as in
the open pull request
[JuliaDynamics/ComplexityMeasures.jl#465](https://github.com/JuliaDynamics/ComplexityMeasures.jl/pull/465).
Once these pull requests are released, a later version of this folder may switch to the
official packages; the figure in the paper corresponds to the version of this folder in
Svalinn release `v0.1.0`.

`LocalPreferences.toml` disables a precompilation workload of `OrdinaryDiffEqBDF` that
fails with the SciMLBase version this environment resolves to (it references
`SciMLBase.AutoDespecialize`). This only affects precompilation, not the results.

## Citation

```bibtex
@article{sapienza2026noise,
  title={Noise Effects on Ordinal Pattern Statistics via Majorization},
  author={Sapienza, Facundo},
  journal={arXiv preprint arXiv:2608.22463},
  year={2026}
}
```

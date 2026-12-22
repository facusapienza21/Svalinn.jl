# Particle filter

The particle filter computes the marginal likelihood of a record under a stochastic model of the dipole.
It is the building block for parameter inference: the likelihood is evaluated at each parameter value by an outer loop (a grid, or a gradient-free optimizer).
The tutorial [Particle filter on synthetic data](tutorials/particle_filter.md) shows a full example.

## State-space model

A `StateSpaceModel` puts together the three parts of the model:

- a drift ``v`` (`AbstractDrift{D}`, see [Models](models.md));
- a noise model (`AbstractNoise{D}`, see [Noise models](noise.md));
- an observation model ``g(y \mid x)`` (`AbstractObservationModel{D,P}`, see [Observation models](observation_models.md)).

The hidden state ``X_t`` solves ``dX_t = v(X_t)\, dt + (\text{noise})`` and is observed at times ``t_1 < \dots < t_T`` as ``y_k \sim g(\cdot \mid X_{t_k})``.
The three parts must have the same state dimension ``D``.

A `StateSpaceModel` has no free parameters: it is fully specified.
The caller decides which parameters are free, with a function that builds the model:

```julia
using Svalinn
using Distributions: Normal
using Random

θ     = 0.5e-3
noise = OUNoise(sqrt(6.8e46), 1 / (2θ), θ)                      # fixed g, σ², θ
obs   = AdditiveObservation{1}(x -> x / 5.23e22, Normal(0.0, 0.05))

# Free parameters (γ, X̄) of the drift
build_model(γ, X̄) = StateSpaceModel(LogisticDoubleWell(γ, X̄), noise, obs)

result = particle_filter(build_model(100.0, 5.23e22), y, t; N = 1000, rng = Xoshiro(1))
result.log_Z
```

Here `y` and `t` are the observations and their times (strictly increasing), in Myr.

## Algorithm

`particle_filter` is a bootstrap particle filter with ``N`` particles.
Each particle carries the state ``X`` and the internal noise state ``\zeta`` (see [Noise models](noise.md)).

1. **Burn-in.**
   The particles start at ``X_0`` (by default ``\pm x^*``, the equilibrium of the drift, with a random sign) and ``\zeta`` from its stationary law.
   They are then propagated for a time `burnin` before the first observation, so that the prior at ``t_1`` is close to the stationary law of the model and does not depend on ``X_0``.
   The default burn-in is 10% of the length of the record, ``0.1\,(t_T - t_1)``.
   In a parameter scan the prior at ``t_1`` is a systematic term of ``\log \hat{Z}``, so a point-mass start (`burnin = 0`) biases the comparison between parameters.
2. **Propagation.**
   From ``t_{k-1}`` to ``t_k``, each particle follows `sde_step`, the step of the solver (see [SDE solver](solver.md)), over equal sub-steps no longer than `dt`.
   The default `dt` is 1% of the relaxation time of the drift.
3. **Weighting.**
   Each particle gets the weight ``g(y_k \mid X^i_{t_k})``.
   The filter adds ``\log \sum_i \bar{W}^{k-1}_i\, g(y_k \mid X^i_{t_k})`` to ``\log \hat{Z}``, where ``\bar{W}^{k-1}`` are the normalized weights carried from the previous step (``1/N`` after resampling).
   The sum is computed with the log-sum-exp trick.
4. **Resampling.**
   The filter resamples when the effective sample size (ESS) ``1/\sum_i W_i^2`` drops below `ess_threshold`.
   The default `ess_threshold = Inf` resamples at every step (the standard bootstrap filter); ``N/2`` is a common adaptive choice.
   Resampling is systematic (default) or multinomial (`resample = :multinomial`).

All random draws come from `rng`, so the same `rng` seed gives the same ``\log \hat{Z}``.

## Properties of the estimate

- ``\hat{Z}`` is an unbiased estimate of the marginal likelihood ``p(y_{1:T})``.
  Its logarithm, `log_Z`, is biased low, by about half its variance.
  The variance decreases with ``N``; the [tutorial](tutorials/particle_filter.md) shows it for a DB21 record.
- With a fixed seed, ``\log \hat{Z}`` is **not a continuous function of the parameters**: a small change of a parameter can change which particles are resampled, and ``\log \hat{Z}`` jumps.
  Comparisons between parameter values should use the same seed (common random numbers), and gradient-based optimizers may fail on ``\log \hat{Z}``.
  This is a known limitation of the current filter.
- The model propagated by the filter is the discrete chain of `sde_step`, not the continuous SDE.
  The time step `dt` must be the same at all parameter values compared, so that they use the same random stream.

## Validation

The tests compare ``\log \hat{Z}`` with the exact log-likelihood from a Kalman filter.
With a linear drift ``v(x) = -\gamma x`` and `OUNoise`, every operation of `sde_step` is linear in ``(X, \zeta)`` and in the Gaussian draws.
The discrete chain is then exactly linear-Gaussian, and the Kalman filter targets the same discrete model, with no discretization error.
The tests check the default filter, the filter with no burn-in, adaptive resampling, and multinomial resampling.

## State-space model and filter

```@autodocs
Modules = [Svalinn]
Pages = ["src/filtering/model.jl", "src/filtering/particle_filter.jl"]
```

## Resampling

```@autodocs
Modules = [Svalinn]
Pages = ["src/filtering/resampling.jl"]
```

# Tests for the observation models (src/stats/observation_model.jl) and the particle
# filter (src/filtering/).
#
# The main test compares the particle-filter estimate of log p(y_{1:T}) with the exact
# value from a Kalman filter. With a linear drift v(x) = -γx and OU noise, every operation
# of `sde_step` is linear in (X, ζ) and in the Gaussian draws, so the discretized chain the
# particle filter propagates is exactly linear-Gaussian: the Kalman filter below targets
# the same discrete model, with no discretization error.

using Distributions: Normal, MvNormal, logpdf
using LinearAlgebra: I, norm

# ---------------------------------------------------------------------------------------
# Linear drift (test only) and the exact Kalman filter of the discretized chain
# ---------------------------------------------------------------------------------------
struct _LinearDrift <: Svalinn.AbstractDrift{1}
    γ :: Float64
end
Svalinn.drift(d::_LinearDrift, x)        = -d.γ * x
Svalinn.equilibrium(::_LinearDrift)      = 1.0
Svalinn.relaxation_time(d::_LinearDrift) = 1 / d.γ
Svalinn.drift_flow(d::_LinearDrift, x, h) = x * exp(-d.γ * h)

"""
One sub-step of `sde_step` for the linear drift and OU noise, as s' = F s + B n with
s = (X, ζ) and n = (n₁, n₂) the standard normals of `_exact_ou_step` (same Cholesky
factor, so Q = B Bᵀ is exactly the covariance the particle filter samples from).
"""
function _linear_ou_substep(γ, n::OUNoise, h)
    g, σ², θ = n.g, n.σ², n.θ
    α   = exp(-h / θ)
    c   = 2σ² / θ
    Σ11 = (c * θ / 2) * (1 - α^2)
    Σ12 = (c * θ^2 / 2) * (1 - α)^2
    Σ22 = c * θ^3 * Svalinn._ou_bracket(h / θ)
    L11 = sqrt(Σ11)
    L21 = Σ12 / L11
    L22 = sqrt(max(Σ22 - L21^2, 0.0))
    a   = exp(-γ * h / 2)                       # X' = a (a X + g I)
    F = [a^2  a * g * θ * (1 - α); 0.0  α]
    B = [a * g * L21  a * g * L22; L11  0.0]
    return F, B * B'
end

"""
Exact log p(y_{1:T}) of the discretized chain, for X₀ = x0 and ζ₀ ~ N(0, σ²) propagated
for a time `burnin` before t₁ (a point-mass start stays Gaussian through the burn-in).
"""
function _kalman_loglik(γ, n::OUNoise, c, σ_obs, y, t, dt, x0, burnin)
    μ = [x0, 0.0]
    P = [0.0 0.0; 0.0 n.σ²]
    H = [1 / c 0.0]
    function predict(Δ)
        m = ceil(Int, Δ / dt)
        F, Q = _linear_ou_substep(γ, n, Δ / m)
        for _ in 1:m
            μ = F * μ
            P = F * P * F' + Q
        end
    end
    burnin > 0 && predict(burnin)
    ll = 0.0
    for k in eachindex(y)
        k > 1 && predict(t[k] - t[k - 1])
        S  = (H * P * H')[1] + σ_obs^2
        v  = y[k] - (H * μ)[1]
        ll += -0.5 * (log(2π * S) + v^2 / S)
        K  = P * H' / S
        μ  = μ + vec(K) * v
        P  = (I - K * H) * P
    end
    return ll
end

function test_filtering()

    @testset "Observation model: dimensions, log-density, sampling" begin
        obs = AdditiveObservation{1}(x -> x / 2.0, Normal(0.0, 0.3))
        @test obs isa AbstractObservationModel{1, 1}
        @test logpdf_obs(obs, 1.0, 0.7) == logpdf(Normal(0.5, 0.3), 0.7)
        @test sample_obs(obs, 1.0, Xoshiro(1)) == sample_obs(obs, 1.0, Xoshiro(1))
        ys = [sample_obs(obs, 1.0, Xoshiro(i)) for i in 1:20_000]
        @test abs(sum(ys) / length(ys) - 0.5) < 5 * 0.3 / sqrt(length(ys))

        @test AdditiveObservation{3}(x -> norm(x), Normal(0.0, 1.0)) isa
              AbstractObservationModel{3, 1}
        @test AdditiveObservation{3}(x -> x, MvNormal(zeros(3), I)) isa
              AbstractObservationModel{3, 3}
        @test_throws ArgumentError AdditiveObservation{3, 2}(x -> x, MvNormal(zeros(3), I))
    end

    @testset "Resampling" begin
        N = 50
        w = rand(Xoshiro(1), N); w ./= sum(w)
        counts(idx) = [count(==(i), idx) for i in 1:N]

        # systematic: each index gets ⌊Nwᵢ⌋ or ⌈Nwᵢ⌉ copies
        for s in 1:20
            c = counts(resample_systematic(w, N, Xoshiro(s)))
            @test sum(c) == N
            @test all(floor.(Int, N .* w) .<= c .<= ceil.(Int, N .* w))
        end

        # multinomial: mean counts N wᵢ
        R = 4000
        c̄ = sum(counts(resample_multinomial(w, N, Xoshiro(s))) for s in 1:R) ./ R
        @test all(abs.(c̄ .- N .* w) .< 5 .* sqrt.(N .* w .* (1 .- w) ./ R))
    end

    # Linear-Gaussian setting in normalized units
    γ, x0, c, σ_obs, dt = 1.0, 0.5, 1.0, 0.3, 0.1
    noise = OUNoise(; σ = 1.0, θ = 0.3, g = 1.0)
    obs   = AdditiveObservation{1}(x -> x / c, Normal(0.0, σ_obs))
    model = StateSpaceModel(_LinearDrift(γ), noise, obs)
    t     = collect(0.0:0.5:49.5)                       # T = 100
    rng   = Xoshiro(1)
    X, ζ  = x0, Svalinn.initial_noise_state(noise, rng)
    y     = zeros(length(t))
    for k in eachindex(t)
        if k > 1
            for _ in 1:5
                X, ζ = Svalinn.sde_step(model.drift, noise, X, ζ, 0.1, rng)
            end
        end
        y[k] = sample_obs(obs, X, rng)
    end

    @testset "Particle filter: reproducibility, storage, input checks" begin
        Random.seed!(10); a = particle_filter(model, y, t; N = 200, rng = Xoshiro(5), X0 = x0, dt = dt)
        Random.seed!(20); b = particle_filter(model, y, t; N = 200, rng = Xoshiro(5), X0 = x0, dt = dt)
        @test a.log_Z == b.log_Z
        @test size(a.X_traj) == (0, 0)

        r = particle_filter(model, y, t; N = 200, rng = Xoshiro(5), X0 = x0, dt = dt,
                            store_particles = true)
        @test r.log_Z == a.log_Z
        @test size(r.X_traj) == (200, length(t))
        @test all(sum(r.W_traj; dims = 1) .≈ 1)

        @test_throws ArgumentError particle_filter(model, y[1:end-1], t)
        @test_throws ArgumentError particle_filter(model, y, reverse(t))
        @test_throws ArgumentError particle_filter(model, y, t; resample = :foo)
        @test_throws ArgumentError particle_filter(model, y, t; burnin = -1.0)

        # default burn-in is 10% of the record; burnin = 0 starts at X0 itself
        a0 = particle_filter(model, y, t; N = 200, rng = Xoshiro(5), X0 = x0, dt = dt, burnin = 0.0)
        ad = particle_filter(model, y, t; N = 200, rng = Xoshiro(5), X0 = x0, dt = dt,
                             burnin = 0.1 * (t[end] - t[1]))
        @test ad.log_Z == a.log_Z
        @test a0.log_Z != a.log_Z
    end

    @testset "Particle filter log-likelihood matches the exact Kalman value" begin
        R = 20
        b_default = 0.1 * (t[end] - t[1])
        for (label, burnin, kw) in (("always resample, default burn-in", b_default, (;)),
                                    ("always resample, no burn-in", 0.0, (burnin = 0.0,)),
                                    ("adaptive, ESS < N/2", b_default, (ess_threshold = 1000,)),
                                    ("multinomial", b_default, (resample = :multinomial,)))
            ll_exact = _kalman_loglik(γ, noise, c, σ_obs, y, t, dt, x0, burnin)
            lZ = [particle_filter(model, y, t; N = 2000, rng = Xoshiro(100 + r), X0 = x0,
                                  dt = dt, kw...).log_Z for r in 1:R]
            m̂, v̂ = sum(lZ) / R, sum(abs2, lZ .- sum(lZ) / R) / (R - 1)
            # E[log Ẑ] ≈ log Z - Var(log Ẑ)/2 (Ẑ is unbiased, log Ẑ is not)
            @testset "$label" begin
                @test abs(m̂ + v̂ / 2 - ll_exact) < 4 * sqrt(v̂ / R)
            end
        end
    end
end

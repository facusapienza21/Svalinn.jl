# Tests for the shared integration step (src/sde/step.jl) and the two methods of
# `simulate_colored_sde` (src/sde/solver.jl).

_same(a, b) = a.time == b.time && a.value == b.value && a.reversals == b.reversals

function test_solver()

    d = LogisticDoubleWell(100.0, 5.23e22)
    ḡ, σ, θ = sqrt(680 * 1e44), 1 / (2 * 0.5e-3), 0.5e-3
    kw = (tspan = (-1.0, 0.0), detect_reversals = true, h0 = 0.5)

    @testset "sde_step is the Strang splitting with the noise kick" begin
        n = OUNoise(ḡ, σ, θ)
        X, ζ, Δt = 3.1e22, 0.4, 1e-4
        X1, ζ1 = Svalinn.sde_step(d, n, X, ζ, Δt, Xoshiro(1))
        ζ2, kick = Svalinn.noise_step(n, ζ, Δt, Xoshiro(1))
        X2 = Svalinn.drift_flow(d, Svalinn.drift_flow(d, X, Δt / 2) + kick, Δt / 2)
        @test (X1, ζ1) == (X2, ζ2)
    end

    @testset "Keyword method (ḡ, θ, σ) equals the noise-type method" begin
        a = simulate_colored_sde(d; ḡ = ḡ, θ = θ, σ = σ, seed = 1, kw...)
        b = simulate_colored_sde(d, OUNoise(ḡ, σ, θ); seed = 1, kw...)
        @test _same(a, b)

        a = simulate_colored_sde(d; ḡ = ḡ, θ = 0.0, σ = 0.5, seed = 2, kw...)
        b = simulate_colored_sde(d, WhiteNoise(ḡ, 0.5); seed = 2, kw...)
        @test _same(a, b)
    end

    @testset "Explicit rng: reproducible and independent of the global stream" begin
        n = OUNoise(; σ = sqrt(σ), θ = θ, g = ḡ)
        Random.seed!(10); a = simulate_colored_sde(d, n; rng = Xoshiro(7), kw...)
        Random.seed!(20); b = simulate_colored_sde(d, n; rng = Xoshiro(7), kw...)
        @test _same(a, b)

        # `seed` reseeds the given rng, whatever its state
        a = simulate_colored_sde(d, n; rng = Xoshiro(0), seed = 3, kw...)
        b = simulate_colored_sde(d, n; rng = Xoshiro(99), seed = 3, kw...)
        @test _same(a, b)
    end
end

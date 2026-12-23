# Tests for the noise models (src/dynamics/noise.jl) and their increments
# (`noise_step`, src/sde/noise_kernels.jl).

function test_noise()

    @testset "Constructors: σ → σ², positional takes the variance, input checks" begin
        n = OUNoise(; σ = 3.0, θ = 0.5, g = 2.0)
        @test (n.g, n.σ², n.θ) == (2.0, 9.0, 0.5)
        @test OUNoise(2.0, 9.0, 0.5).σ² == 9.0
        @test OUNoise(; σ = 3.0, θ = 0.5).g == 1.0
        @test_throws ArgumentError OUNoise(; σ = 1.0, θ = 0.0)
        @test_throws ArgumentError OUNoise(1.0, 0.0, 0.5)

        w = WhiteNoise(; D = 0.5, g = 2.0)
        @test (w.g, w.D) == (2.0, 0.5)
        @test WhiteNoise(; D = 0.5).g == 1.0
        @test_throws ArgumentError WhiteNoise(; D = 0.0)

        @test OUNoise(; σ = 1.0, θ = 1.0) isa AbstractNoise{1}
        @test WhiteNoise(; D = 1.0) isa AbstractNoise{1}
    end

    @testset "noise_step matches the kernels with the same rng" begin
        g, σ², θ, Δt, ζ = 2.0, 9.0, 0.5, 0.1, 0.7
        ζ1, kick = Svalinn.noise_step(OUNoise(g, σ², θ), ζ, Δt, Xoshiro(1))
        ζ2, ΔI   = Svalinn._exact_ou_step(ζ, Δt, θ, 2σ² / θ, Xoshiro(1))
        @test ζ1 == ζ2
        @test kick == g * ΔI

        D = 0.3
        ζw, kickw = Svalinn.noise_step(WhiteNoise(g, D), 0.0, Δt, Xoshiro(2))
        @test ζw == 0.0
        @test kickw == g * Svalinn._white_noise_step(Δt, D, Xoshiro(2))
    end

    @testset "Explicit rng: reproducible, independent of the global stream" begin
        n = OUNoise(; σ = 1.0, θ = 0.2)
        draw(rng) = [Svalinn.noise_step(n, 0.1, 0.05, rng) for _ in 1:5]
        Random.seed!(10); a = draw(Xoshiro(3))
        Random.seed!(20); b = draw(Xoshiro(3))
        @test a == b
        @test Svalinn.initial_noise_state(n, Xoshiro(4)) == randn(Xoshiro(4))
        @test Svalinn.initial_noise_state(WhiteNoise(; D = 1.0), Xoshiro(4)) == 0.0
    end

    @testset "Default rng of the kernels is the global stream" begin
        Random.seed!(5); a = Svalinn._exact_ou_step(0.3, 0.1, 0.5, 2.0)
        Random.seed!(5); b = Svalinn._exact_ou_step(0.3, 0.1, 0.5, 2.0, Random.default_rng())
        @test a == b
    end
end

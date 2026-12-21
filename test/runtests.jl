using Svalinn
using Test
using Random

const data_dir = joinpath(@__DIR__, "data")

include("test_types.jl")
include("test_Davis2021.jl")
include("test_noise.jl")
include("test_solver.jl")
include("test_filtering.jl")

@testset verbose=true "Svalinn.jl" begin

    @testset verbose=true "Data processing" begin
        @testset verbose=true "Read synthesis" begin test_read_synthesis(data_dir) end
        @testset verbose=true "Read polarity"  begin test_read_polarity(data_dir)  end
    end

    @testset verbose=true "Noise models" begin test_noise() end

    @testset verbose=true "SDE step and solver" begin test_solver() end

    @testset verbose=true "Observation models and particle filter" begin test_filtering() end

    @testset verbose=true "Davis2021 model" begin test_Davis2021() end

end

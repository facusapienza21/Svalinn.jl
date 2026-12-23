# ======================================================================================
# Resampling schemes for the particle filter. Ported unchanged from the original
# filter (src/filtering.jl, commit d61f610). `weights` are normalized (sum to 1).
# ======================================================================================

"""
    resample_multinomial(weights, N, rng) -> Vector{Int}

Draw N ancestor indices by multinomial resampling: each index is drawn
independently from the categorical distribution defined by `weights`.
Higher variance than systematic resampling but statistically unbiased.
"""
function resample_multinomial(weights::AbstractVector{<:Real}, N::Int, rng::AbstractRNG)
    return sample(rng, 1:N, Weights(weights), N)
end

"""
    resample_systematic(weights, N, rng) -> Vector{Int}

Draw N ancestor indices by systematic resampling: a single uniform draw
u ~ U(0, 1/N) is made, then N evenly-spaced points u, u+1/N, ..., u+(N-1)/N
are mapped through the CDF of `weights`. Lower variance than multinomial
resampling while remaining unbiased.
"""
function resample_systematic(weights::AbstractVector{<:Real}, N::Int, rng::AbstractRNG)
    cw  = cumsum(weights)
    u   = (rand(rng) .+ (0:N-1)) ./ N
    idx = Vector{Int}(undef, N)
    j   = 1
    for i in 1:N
        while j < N && cw[j] < u[i]
            j += 1
        end
        idx[i] = j
    end
    return idx
end

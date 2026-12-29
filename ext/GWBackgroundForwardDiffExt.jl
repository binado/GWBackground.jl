module GWBackgroundForwardDiffExt

using ForwardDiff: ForwardDiff
using GWBackground: GWBackground

function GWBackground._weighted_intensity_sum(
    A::AbstractMatrix{<:Real},
    weights::AbstractVector{<:ForwardDiff.Dual{Tag, V, N}},
) where {Tag, V, N}
    nfreq, nsamples = size(A)
    length(weights) == nsamples ||
        throw(DimensionMismatch("weight length must match intensity sample dimension"))
    weight_block = Matrix{V}(undef, nsamples, N + 1)
    @inbounds for i in 1:nsamples
        w = weights[i]
        weight_block[i, 1] = ForwardDiff.value(w)
        p = ForwardDiff.partials(w)
        for j in 1:N
            weight_block[i, j + 1] = p[j]
        end
    end
    sums = A * weight_block
    out = Vector{ForwardDiff.Dual{Tag, V, N}}(undef, nfreq)
    @inbounds for i in 1:nfreq
        partials = ntuple(j -> sums[i, j + 1], Val(N))
        out[i] = ForwardDiff.Dual{Tag, V, N}(sums[i, 1], ForwardDiff.Partials(partials))
    end
    return out
end

end

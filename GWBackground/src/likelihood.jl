_pair_mask(::Nothing, npair, nfreq) = trues(npair, nfreq)
function _pair_mask(mask::AbstractVector{Bool}, npair, nfreq)
    length(mask) == nfreq ||
        throw(DimensionMismatch("a mask vector must have one entry per frequency"))
    return trues(npair, nfreq) .& transpose(mask)
end
function _pair_mask(mask::AbstractMatrix{Bool}, npair, nfreq)
    size(mask) == (npair, nfreq) ||
        throw(DimensionMismatch("a mask matrix must be (npair, nfreq) = ($npair, $nfreq)"))
    return BitMatrix(mask)
end

"""Preparation strategies for catalog shot noise in a [`GWBackground.CrossCorrelationModel`](@ref)."""
module ShotNoise

    """Ignore catalog shot noise; include detector noise only."""
    struct None end

    """Evaluate the full population-dependent shot covariance at every proposal."""
    struct Full end

    """
        Fixed(Λ₀::NamedTuple)

    Evaluate and factorize the detector-plus-shot covariance at `Λ₀`.
    The mean continues to vary with the population.
    """
    struct Fixed{P <: NamedTuple}
        fiducials::P
    end

    """
        Projected(Λ₀::NamedTuple; rank = 40)

    Project the population-dependent covariance onto the leading `rank` modes of
    the detector-whitened shot covariance at `Λ₀`. Requires a uniformly weighted
    `CompactBinaryBackground` and `1 <= rank <= N`.
    """
    struct Projected{P <: NamedTuple}
        fiducials::P
        rank::Int
    end

    function Projected(fiducials::NamedTuple; rank = 40)
        rank isa Integer || throw(ArgumentError("projection rank must be an integer"))
        return Projected(fiducials, Int(rank))
    end

end

"""`w · observed` for one flattened realization."""
function amplitude_estimate(weights::AbstractVector{<:Real}, observed::AbstractVector{<:Real})
    return dot(weights, observed)
end

"""`wᵀ Σ w`."""
function amplitude_variance(weights::AbstractVector{<:Real}, covariance::AbstractMatrix{<:Real})
    return dot(weights, covariance * weights)
end

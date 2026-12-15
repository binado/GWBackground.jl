"""
    CrossCorrelationEstimator(network, frequencies; num_segments, segment_duration)

Shared observing setup for the per-pair cross-correlation statistic: a detector
[`Network`](@ref) with at least two detectors, a frequency grid in Hz, and a segmentation
of `num_segments` segments of `segment_duration` seconds each.

The estimator borrows `network` and `frequencies` (ranges are kept as ranges) and does no
PSD or waveform work at construction. Its derived field `observation_time` is the total
exposure `num_segments * segment_duration` in Julian years; there is no independent time
override. Rows of every pair-indexed quantity follow [`detector_pairs`](@ref)`(network)`.
"""
struct CrossCorrelationEstimator{F <: AbstractVector{<:Real}}
    network::Network
    frequencies::F
    num_segments::Int
    segment_duration::Float64
    observation_time::Float64
    function CrossCorrelationEstimator(
            network::Network, frequencies::F;
            num_segments::Integer, segment_duration::Real
        ) where {F <: AbstractVector{<:Real}}
        length(network.names) >= 2 || throw(ArgumentError("at least two detectors required"))
        num_segments > 0 || throw(ArgumentError("num_segments must be positive"))
        seconds = Float64(segment_duration)
        isfinite(seconds) && seconds > 0 || throw(ArgumentError("invalid segment duration"))
        return new{F}(
            network, frequencies, num_segments, seconds,
            second_to_year(num_segments * seconds)
        )
    end
end

"""
    cross_correlation_standard_deviation(estimator::CrossCorrelationEstimator) -> Matrix{Float64}

Detector-only per-pair noise standard deviations over the estimator's grid, with shape
`(npair, nfreq)` in [`detector_pairs`](@ref) order, at the estimator's derived
`observation_time` in Julian years.
"""
function cross_correlation_standard_deviation(e::CrossCorrelationEstimator)
    return cross_correlation_standard_deviation(
        e.network, e.frequencies; observation_time = e.observation_time
    )
end

# Isotropic overlap reduction functions Γₐᵦ(f) as an `(npair, nfreq)` matrix, rows in
# `detector_pairs(network)` order and columns over `frequencies` in Hz.
function _pair_overlap_matrix(network::Network, frequencies::AbstractVector{<:Real})
    pair_list = detector_pairs(network)
    overlap = Matrix{Float64}(undef, length(pair_list), length(frequencies))
    for (index, (first, second)) in enumerate(pair_list)
        overlap[index, :] = overlap_reduction_function(
            network[first].detector, network[second].detector, frequencies
        )
    end
    return overlap
end

_pair_overlap_matrix(e::CrossCorrelationEstimator) = _pair_overlap_matrix(e.network, e.frequencies)

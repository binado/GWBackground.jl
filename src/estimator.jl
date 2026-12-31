# A uniform, ascending band of at least two bin centers in Hz, stored as a range.
const _Band = StepRangeLen{
    Float64,
    Base.TwicePrecision{Float64},
    Base.TwicePrecision{Float64},
    Int,
}

# Relative tolerance for treating a vector as uniformly spaced.
const _BAND_RTOL = 1.0e-6

function _make_band(start::Real, increment::Real, count::Integer)
    return range(Float64(start); step = Float64(increment), length = Int(count))
end

function _check_band_shape(count::Integer, start::Real, increment::Real)
    count >= 2 || throw(ArgumentError("a frequency band needs at least two centers"))
    isfinite(start) && isfinite(increment) && increment > 0 ||
        throw(ArgumentError("a frequency band must be finite and strictly ascending"))
    return nothing
end

function _uniform_band(band::AbstractRange{<:Real})
    _check_band_shape(length(band), first(band), step(band))
    return _make_band(first(band), step(band), length(band))
end

function _uniform_band(centers::AbstractVector{<:Real})
    count = length(centers)
    count >= 2 || throw(ArgumentError("a frequency band needs at least two centers"))
    start = Float64(first(centers))
    increment = (Float64(last(centers)) - start) / (count - 1)
    _check_band_shape(count, start, increment)
    for k in 2:count
        isapprox(
            Float64(centers[k]) - Float64(centers[k - 1]),
            increment;
            rtol = _BAND_RTOL,
        ) ||
            throw(ArgumentError("a frequency band must be uniformly spaced"))
    end
    return _make_band(start, increment, count)
end

_band_edges(band::AbstractRange) = (
    first(band) - step(band) / 2,
    last(band) + step(band) / 2,
)

# Adjacent bands may touch or leave a gap, but must not overlap beyond roundoff.
function _check_band_order(bands::Tuple)
    for k in 2:length(bands)
        upper = _band_edges(bands[k - 1])[2]
        lower = _band_edges(bands[k])[1]
        upper <= lower + 1.0e-9 * max(abs(upper), abs(lower), 1.0) ||
            throw(ArgumentError(
                "frequency bands must not overlap: band $(k - 1) ends at $upper Hz but band $k starts at $lower Hz",
            ))
    end
    return nothing
end

function _normalize_bands(bands::Tuple)
    isempty(bands) && throw(ArgumentError("at least one frequency band is required"))
    normalized = map(_uniform_band, bands)
    _check_band_order(normalized)
    return normalized
end

_flatten_bands(bands::Tuple) = Float64[f for band in bands for f in band]

"""
    CrossCorrelationEstimator(
        network,
        frequencies;
        num_segments,
        segment_duration,
        start_time = 0.0,
        window = TophatWindow(),
        overlap = 0.0,
        spectral_index = 0.0,
    )

Shared observing setup for the per-pair cross-correlation statistic: a detector
[`Network`](@ref) with at least two detectors, one or more uniform frequency bands in Hz,
and a segmentation of `num_segments` segments of `segment_duration` each, a plain
number of seconds or a DynamicQuantities quantity such as `2048u"s"`. Segments follow each other
from `start_time`, the GPS time at which the first one begins. It sets the
orientation of the Earth, so it matters for sources at fixed sky positions; for uniformly
distributed right ascensions it does not change the statistics of a measurement.

`frequencies` is a uniform ascending vector or range of at least two bin centers and
becomes the single band. Estimators over the same network and segmentation compose with
`vcat(low, high)`; bands keep argument order, may leave gaps and must not overlap. Use
[`frequencies`](@ref)`(estimator)` for the flat vector of centers in band order.

Every segment is multiplied by `window`, an `AbstractWaveforms.AbstractWindow` such as
`HannWindow()`, and shares the fraction `overlap` of its duration with the next one. The default
is contiguous rectangular segments. Unless the squared windows of overlapping segments add up to
a constant, some instants count more than others, which raises the detector-noise variance and
changes the shot covariance. For `HannWindow()` with `overlap = 0.5` the noise variance rises by
1/18; for `SineWindow()` it does not. The effect of the ends of the observation and the leakage
between bins are neglected, so bins must be much wider than `1 / segment_duration`.

The data in a bin are the average over its Fourier modes, with the weight ``(f/f_c)^{-\\alpha}`` at
``f`` in the bin with center ``f_c``, where ``\\alpha`` is `spectral_index`. This makes the average of
a spectrum ``\\propto f^\\alpha`` its value at the center, where the model is evaluated; for inspirals,
``\\alpha = -7/3``. The weights also enter the detector-noise variance. The default is a plain average.

The estimator borrows `network` and does no PSD or waveform work at construction. Its
derived field `observation_time` is the long-run exposure
`num_segments * segment_duration * (1 - overlap)` in seconds. The elapsed span also includes the final
`overlap * segment_duration` seconds. Rows of every pair-indexed quantity follow [`detector_pairs`](@ref)`(network)`.
"""
struct CrossCorrelationEstimator{B <: Tuple, W <: AbstractWindow}
    network::Network
    bands::B
    num_segments::Int
    segment_duration::Float64
    observation_time::Float64
    start_time::Float64
    window::W
    overlap::Float64
    spectral_index::Float64
    function CrossCorrelationEstimator(
        network::Network,
        bands::Tuple;
        num_segments::Integer,
        segment_duration::_RealOrQuantity,
        start_time::_RealOrQuantity = 0.0,
        window::AbstractWindow = TophatWindow(),
        overlap::Real = 0.0,
        spectral_index::Real = 0.0,
    )
        length(network.names) >= 2 ||
            throw(ArgumentError("at least two detectors required"))
        num_segments > 0 || throw(ArgumentError("num_segments must be positive"))
        seconds = Float64(_seconds(segment_duration))
        isfinite(seconds) && seconds > 0 || throw(ArgumentError("invalid segment duration"))
        start = Float64(_seconds(start_time))
        isfinite(start) && start >= 0 ||
            throw(ArgumentError("start_time must be a finite, nonnegative GPS time"))
        overlap = Float64(overlap)
        0 <= overlap < 1 || throw(ArgumentError("overlap must be in [0, 1)"))
        num_segments == 1 &&
            !iszero(overlap) &&
            throw(ArgumentError("overlap requires at least two segments"))
        isfinite(spectral_index) || throw(ArgumentError("spectral_index must be finite"))
        checked = _normalize_bands(bands)
        return new{typeof(checked), typeof(window)}(
            network,
            checked,
            num_segments,
            seconds,
            num_segments * seconds * (1 - overlap),
            start,
            window,
            overlap,
            spectral_index,
        )
    end
end

function CrossCorrelationEstimator(
    network::Network,
    frequencies::AbstractVector{<:Real};
    num_segments::Integer,
    segment_duration::_RealOrQuantity,
    start_time::_RealOrQuantity = 0.0,
    window::AbstractWindow = TophatWindow(),
    overlap::Real = 0.0,
    spectral_index::Real = 0.0,
)
    return CrossCorrelationEstimator(
        network,
        (_uniform_band(frequencies),);
        num_segments,
        segment_duration,
        start_time,
        window,
        overlap,
        spectral_index,
    )
end

function _same_curve(a, b)
    return a === b ||
        (
            a.frequencies == b.frequencies &&
                a.values == b.values &&
                a.interpolation == b.interpolation
        )
end

function _check_composable(a::CrossCorrelationEstimator, b::CrossCorrelationEstimator)
    a.network.names == b.network.names ||
        throw(ArgumentError("estimators must share the same ordered detector names"))
    a.network.detectors == b.network.detectors ||
        throw(ArgumentError("estimators must share the same detector geometry"))
    all(_same_curve.(a.network.psds, b.network.psds)) ||
        throw(ArgumentError("estimators must share the same detector noise curves"))
    a.num_segments == b.num_segments &&
        a.segment_duration == b.segment_duration &&
        a.start_time == b.start_time &&
        a.window == b.window &&
        a.overlap == b.overlap ||
        throw(ArgumentError("estimators must share the same segmentation"))
    a.spectral_index == b.spectral_index ||
        throw(ArgumentError("estimators must share the same spectral index"))
    return nothing
end

"""
    vcat(a::CrossCorrelationEstimator, rest::CrossCorrelationEstimator...)

Compose estimators into one over the concatenated bands, in argument order. The estimators
must share ordered detector names, geometry, noise curves, segmentation and spectral index, and each band
must end at or below the next band's lower edge (gaps are allowed). A single estimator
composes to itself, so `reduce(vcat, estimators)` and `foldl(vcat, estimators)` work for any
number of estimators.
"""
function Base.vcat(a::CrossCorrelationEstimator, rest::CrossCorrelationEstimator...)
    isempty(rest) && return a
    estimators = (a, rest...)
    for next in Base.tail(estimators)
        _check_composable(a, next)
    end
    bands = reduce((x, y) -> (x..., y...), map(e -> e.bands, estimators))
    return CrossCorrelationEstimator(
        a.network,
        bands;
        num_segments = a.num_segments,
        segment_duration = a.segment_duration,
        start_time = a.start_time,
        window = a.window,
        overlap = a.overlap,
        spectral_index = a.spectral_index,
    )
end

"""
    frequencies(estimator)
    frequencies(measurement)

Flat `Vector{Float64}` of bin centers in Hz, in band order.
"""
frequencies(e::CrossCorrelationEstimator) = _flatten_bands(e.bands)

_overlap_weight(e::CrossCorrelationEstimator) = _overlap_weight(e.window, 1 - e.overlap)

# Observing time of evenly weighted data with the same detector-noise variance, in seconds.
_noise_time(e::CrossCorrelationEstimator, weight) = isnothing(weight) ?
    e.observation_time :
    e.observation_time / weight.noise_factor
_contiguous(window, overlap) = window isa TophatWindow && iszero(overlap)

"""
    pair_correlation_uncertainty(estimator::CrossCorrelationEstimator) -> Matrix{Float64}

Detector-only per-pair noise standard deviations over the estimator's bands, with shape
`(npair, nfreq)` in [`detector_pairs`](@ref) order, for the estimator's `observation_time`,
window, overlap and `spectral_index`. The noise is averaged over each bin.
"""
pair_correlation_uncertainty(e::CrossCorrelationEstimator) = _pair_uncertainty(
    e,
    _noise_time(e, _overlap_weight(e)),
)

function _pair_uncertainty(e, observation_time)
    return reduce(
        hcat,
        map(
            band -> pair_correlation_uncertainty(
                e.network,
                band;
                observation_time,
                e.spectral_index,
            ),
            e.bands,
        ),
    )
end

"""
    spectrum_uncertainty(estimator::CrossCorrelationEstimator) -> Vector{Float64}

Noise standard deviation of the network estimate of ``S_h`` in every bin of
[`frequencies`](@ref)`(estimator)`, for the estimator's `observation_time`, window and overlap.
It combines the pairs with their [`pair_correlation_uncertainty`](@ref), so the noise is averaged
over each bin.
"""
function spectrum_uncertainty(e::CrossCorrelationEstimator)
    overlap = _pair_overlap_matrix(e.network, frequencies(e))
    weights = abs2.(overlap ./ pair_correlation_uncertainty(e))
    return inv.(sqrt.(vec(sum(weights; dims = 1))))
end

# Isotropic overlap reduction functions Γₐᵦ(f) as an `(npair, nfreq)` matrix, rows in
# `detector_pairs(network)` order and columns over `frequencies` in Hz.
function _pair_overlap_matrix(network::Network, frequencies::AbstractVector{<:Real})
    pair_list = detector_pairs(network)
    overlap = Matrix{Float64}(undef, length(pair_list), length(frequencies))
    for (index, (first, second)) in enumerate(pair_list)
        overlap[index, :] = orf(
            network[first].detector,
            network[second].detector,
            frequencies,
        )
    end
    return overlap
end

_pair_overlap_matrix(e::CrossCorrelationEstimator) = _pair_overlap_matrix(
    e.network,
    frequencies(e),
)

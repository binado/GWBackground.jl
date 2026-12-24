# Labelled `GWSeries.FrequencySeries` views of results on an estimator's bands.

_channel_name((a, b)::Tuple{Symbol, Symbol}) = Symbol(a, :_, b)

function _band_columns(bands::Tuple)
    stops = cumsum(map(length, bands))
    return map((band, stop) -> (stop - length(band) + 1):stop, bands, stops)
end

function _pair_series(bands::Tuple, pairs, X::AbstractMatrix{<:Real})
    size(X) == (length(pairs), sum(length, bands)) ||
        throw(DimensionMismatch("expected a matrix of shape (npair, nfreq)"))
    names = Tuple(_channel_name.(pairs))
    return map(bands, _band_columns(bands)) do band, columns
        FrequencySeries(permutedims(X[:, columns]), band, names)
    end
end

"""
    frequency_series(measurement) -> Tuple
    frequency_series(estimator, X::AbstractMatrix) -> Tuple
    frequency_series(estimator, S::AbstractVector; channel = :background) -> Tuple

One `GWSeries.FrequencySeries` per frequency band, in band order. A series has a uniform
grid, so bands separated by a gap cannot share one.

A measurement, or an `(npair, nfreq)` matrix on the bands of `estimator` such as
[`σ`](@ref)`(estimator)`, has one channel per detector pair, named like `:H1_L1`. A vector
over [`frequencies`](@ref)`(estimator)`, such as a predicted spectrum, has the single channel
`channel`. The data are copied.

```julia
series = only(frequency_series(measurement))
using GWSeries: At, var".."

series[Var = At(:H1_L1)]     # one pair
series[𝑓 = 20 .. 100]        # a frequency range
```
"""
frequency_series(m::CrossCorrelationMeasurement) = _pair_series(m.bands, m.pairs, m.X)
frequency_series(e::CrossCorrelationEstimator, X::AbstractMatrix{<:Real}) = _pair_series(
    e.bands,
    detector_pairs(e.network),
    X,
)
function frequency_series(
    e::CrossCorrelationEstimator,
    S::AbstractVector{<:Real};
    channel::Symbol = :background,
)
    length(S) == sum(length, e.bands) ||
        throw(DimensionMismatch("expected one value per frequency"))
    return map(e.bands, _band_columns(e.bands)) do band, columns
        FrequencySeries(S[columns], band, channel)
    end
end

module GWBackgroundTimeseriesToolsExt

using GWBackground:
    BackgroundSpectrum,
    CBCBackground,
    CrossCorrelationEstimator,
    CrossCorrelationMeasurement,
    GWBackground,
    detector_pairs
import TimeseriesTools: Spectrum, Timeseries
using TimeseriesTools: Var

# A single band stays a range, which gives a `RegularSpectrum`.
frequency_axis(bands::Tuple) = length(bands) == 1 ?
    only(bands) :
    GWBackground._flatten_bands(bands)

# `GWBackground` stores pairs as rows; a spectrum has frequency first.
pair_spectrum(bands, pairs, X) = Spectrum(frequency_axis(bands), Var(pairs), permutedims(X))

"""
    Spectrum(background::CBCBackground, frequencies, Λ)

Mean strain spectral density in Hz⁻¹ of `background` at `Λ`, on `frequencies` in Hz. To
evaluate many `Λ`, prepare a [`BackgroundSpectrum`](@ref) once and wrap its results with
`Spectrum(frequencies, S_h(Λ))`.
"""
Spectrum(background::CBCBackground, f::AbstractVector, Λ::NamedTuple) = Spectrum(
    f,
    BackgroundSpectrum(background, f)(Λ),
)

"""
    Spectrum(estimator::CrossCorrelationEstimator, values::AbstractVector)
    Spectrum(estimator::CrossCorrelationEstimator, values::AbstractMatrix)

Label `values` with the [`frequencies`](@ref) of `estimator`. A vector holds one value per
bin. A matrix has shape `(npair, nfreq)`, as [`pair_correlation_uncertainty`](@ref) returns,
and gives a spectrum over frequency and detector pair.
"""
Spectrum(e::CrossCorrelationEstimator, values::AbstractVector) = Spectrum(
    frequency_axis(e.bands),
    values,
)
Spectrum(e::CrossCorrelationEstimator, values::AbstractMatrix) = pair_spectrum(
    e.bands,
    detector_pairs(e.network),
    values,
)

"""
    Spectrum(measurement::CrossCorrelationMeasurement)

The measured cross-correlation over frequency and detector pair.
"""
Spectrum(m::CrossCorrelationMeasurement) = pair_spectrum(m.bands, detector_pairs(m), m.X)

"""
    Timeseries(estimator::CrossCorrelationEstimator, values::AbstractVector)

Label `values`, one per segment, with the GPS times in seconds of the segment centers.
"""
Timeseries(e::CrossCorrelationEstimator, values::AbstractVector) = Timeseries(
    values,
    GWBackground._segment_centers(e),
)

"""
    Timeseries(estimator::CrossCorrelationEstimator, measurement::CrossCorrelationMeasurement)

Number of events in every segment of `measurement`.
"""
Timeseries(e::CrossCorrelationEstimator, m::CrossCorrelationMeasurement) = Timeseries(
    e,
    m.segment_counts,
)

end

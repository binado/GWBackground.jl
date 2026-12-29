using TestItems

@testsnippet SyntheticMeasurements begin
    using Random: Random
    using GWBackground:
        GWBackground,
        CrossCorrelationMeasurement,
        pair_correlation_uncertainty

    struct SyntheticMeasurement{E, V}
        estimator::E
        spectrum::V
        detector_noise::Bool
    end

    SyntheticMeasurement(e, spectrum; detector_noise = false) = SyntheticMeasurement(
        e,
        spectrum,
        detector_noise,
    )

    function Random.rand(rng::Random.AbstractRNG, sample::SyntheticMeasurement)
        e = sample.estimator
        X = GWBackground._pair_overlap_matrix(e) .* permutedims(sample.spectrum)
        if sample.detector_noise
            X .+= pair_correlation_uncertainty(e) .* randn(rng, size(X))
        end
        return CrossCorrelationMeasurement(e, X, zeros(Int, e.num_segments))
    end

    Random.rand(sample::SyntheticMeasurement) = rand(Random.default_rng(), sample)
end

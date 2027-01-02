using TestItems

@testitem "time and frequency series" setup = [BackgroundModels] begin
    using GWBackground:
        BackgroundSpectrum,
        CrossCorrelationEstimator,
        CrossCorrelationMeasurement,
        Network,
        detector_pairs,
        frequencies,
        pair_correlation_uncertainty
    using TimeseriesTools:
        At,
        RegularSpectrum,
        RegularTimeseries,
        Spectrum,
        Timeseries,
        UnivariateSpectrum,
        freqs,
        times

    network = Network([:H1, :L1, :V1])
    band = 20.0:5.0:40.0
    estimator = CrossCorrelationEstimator(
        network,
        band;
        num_segments = 3,
        segment_duration = 4.0,
        start_time = 100.0,
    )
    X = reshape(collect(1.0:15.0), 3, 5)
    measurement = CrossCorrelationMeasurement(estimator, X, [2, 0, 1])

    @testset "background spectrum" begin
        background = _projection_catalog()
        Λ = (; H₀ = 67.66, Ωₘ = 0.3, R₀ = 30.0, γ = 2.0)
        S = Spectrum(background, band, Λ)
        @test S isa UnivariateSpectrum
        @test S isa RegularSpectrum
        @test freqs(S) == band
        @test parent(S) == BackgroundSpectrum(background, band)(Λ)
    end

    @testset "spectra on the estimator grid" begin
        values = collect(1.0:5.0)
        @test freqs(Spectrum(estimator, values)) == frequencies(estimator)
        @test parent(Spectrum(estimator, values)) == values
        @test_throws DimensionMismatch Spectrum(estimator, values[1:4])

        σ = pair_correlation_uncertainty(estimator)
        noise = Spectrum(estimator, σ)
        @test size(noise) == (5, 3)
        @test parent(noise) == permutedims(σ)

        data = Spectrum(measurement)
        @test freqs(data) == band
        for (row, pair) in enumerate(detector_pairs(network))
            @test data[Var = At(pair)] == X[row, :]
        end
    end

    @testset "composed bands" begin
        high = CrossCorrelationEstimator(
            network,
            100.0:10.0:120.0;
            num_segments = 3,
            segment_duration = 4.0,
            start_time = 100.0,
        )
        joint = vcat(estimator, high)
        values = collect(1.0:8.0)
        @test freqs(Spectrum(joint, values)) == frequencies(joint)
    end

    @testset "per-segment series" begin
        counts = Timeseries(estimator, measurement)
        @test counts isa RegularTimeseries
        @test times(counts) == [102.0, 106.0, 110.0]
        @test parent(counts) == [2, 0, 1]
        @test_throws DimensionMismatch Timeseries(estimator, [1, 2])
    end
end

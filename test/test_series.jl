using GWBackground:
    CrossCorrelationEstimator,
    CrossCorrelationMeasurement,
    GWBackground,
    Network,
    frequencies,
    frequency_series,
    σ
using GWSeries: var"..", At, FrequencySeries, GWSeries, channels
using Test

@testset "frequency series carry bands and pair labels" begin
    network = Network([:V1, :H1, :L1])
    kwargs = (; num_segments = 3, segment_duration = 10.0)
    estimator = vcat(
        CrossCorrelationEstimator(network, 10.0:10.0:50.0; kwargs...),
        CrossCorrelationEstimator(network, 80.0:20.0:120.0; kwargs...),
    )
    X = [100.0 * pair + bin for pair in 1:3, bin in 1:8]
    measurement = CrossCorrelationMeasurement(estimator, X, [2, 0, 5])

    low, high = frequency_series(measurement)
    @test low isa FrequencySeries && high isa FrequencySeries
    @test channels(low) == channels(high) == (:H1_L1, :H1_V1, :L1_V1)
    @test frequencies(low) == 10.0:10.0:50.0
    @test frequencies(high) == 80.0:20.0:120.0
    @test parent(low) == permutedims(X[:, 1:5])
    @test parent(high) == permutedims(X[:, 6:8])
    @test parent(high[Var = At(:H1_V1)]) == X[2, 6:8]
    @test frequencies(low[𝑓 = 20 .. 40]) == 20.0:10.0:40.0

    # Series own their data.
    parent(low) .= 0
    @test measurement.X == X

    errors = frequency_series(estimator, σ(estimator))
    @test reduce(vcat, parent.(errors)) == permutedims(σ(estimator))
    spectrum = collect(1.0:8.0)
    parts = frequency_series(estimator, spectrum; channel = :Sₕ)
    @test reduce(vcat, parent.(parts)) == spectrum
    @test channels(first(parts)) == (:Sₕ,)

    @test_throws DimensionMismatch frequency_series(estimator, X[:, 1:7])
    @test_throws DimensionMismatch frequency_series(estimator, X[1:2, :])
    @test_throws DimensionMismatch frequency_series(estimator, spectrum[1:7])
end

@testset "frequencies is the GWSeries function" begin
    @test GWBackground.frequencies === GWSeries.frequencies
end

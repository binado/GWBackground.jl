using TestItems

@testsnippet PlotsSetup begin
    using GWBackground:
        CrossCorrelationEstimator,
        CrossCorrelationMeasurement,
        Network,
        frequencies,
        measurementplot,
        orf,
        orfplot,
        spectrumplot,
        spectrumplot!,
        Ωgw,
        pair_correlation_uncertainty
    using Makie: Makie

    _xy(plot) = (first.(plot[1][]), last.(plot[1][]))
end

@testitem "plots" setup = [PlotsSetup] begin
    @testset "spectrumplot" begin
        f = 10.0:10.0:40.0
        S = [4.0e-48, 2.0e-48, 1.0e-48, 0.0]
        _, axis, plot = spectrumplot(f, S)
        x, y = _xy(plot)
        @test x == f
        @test y[1:3] == S[1:3]
        # Bins without power are gaps, so logarithmic axes accept them.
        @test isnan(y[4])
        @test axis.xscale[] === axis.yscale[] === log10

        _, _, Ω = spectrumplot(f, S; H₀ = 67.66)
        @test last(_xy(Ω))[1:3] ≈ Ωgw(S, f, 67.66)[1:3]
        spectrumplot!(axis, f, 2 .* S; color = :red)
        @test length(axis.scene.plots) == 2

        # Axis settings can be overridden, and a grid position places the plot in a figure.
        parent = Makie.Figure()
        ax, _ = spectrumplot(parent[1, 2], f, S; axis = (; title = "background"))
        @test ax.title[] == "background"
    end

    @testset "orfplot" begin
        network = Network([:H1, :L1, :V1])
        f = 10.0:10.0:100.0
        _, axis, _ = orfplot(network, f)
        @test [p.label[] for p in axis.scene.plots] == ["H1–L1", "H1–V1", "L1–V1"]
        @test last(_xy(first(axis.scene.plots))) ≈
            orf(network[:H1].detector, network[:L1].detector, f)
        @test_throws ArgumentError orfplot(Network([:H1]), f)
    end

    @testset "measurementplot" begin
        network = Network([:H1, :L1])
        kwargs = (; num_segments = 2, segment_duration = 4.0)
        # The lowest bins lie outside the noise curves and have no finite error bar.
        estimator = CrossCorrelationEstimator(network, 1.0:1.0:30.0; kwargs...)
        X = reshape(collect(1.0:30.0), 1, :) .* 1.0e-48
        measurement = CrossCorrelationMeasurement(estimator, X, [1, 1])
        kept = isfinite.(vec(pair_correlation_uncertainty(estimator)))
        @test any(kept) && !all(kept)
        _, axis, plot = measurementplot(measurement, estimator)
        x, y = _xy(plot)
        @test x == frequencies(estimator)[kept]
        @test y == X[1, kept]
        @test length(axis.scene.plots) == 2

        _, _, standardized = measurementplot(measurement, estimator; standardized = true)
        @test last(_xy(standardized)) ≈
            X[1, kept] ./ vec(pair_correlation_uncertainty(estimator))[kept]

        other_band = CrossCorrelationEstimator(network, 2.0:1.0:31.0; kwargs...)
        @test_throws ArgumentError measurementplot(measurement, other_band)
        other_pair = CrossCorrelationEstimator(Network([:H1, :V1]), 1.0:1.0:30.0; kwargs...)
        @test_throws ArgumentError measurementplot(measurement, other_pair)
    end
end

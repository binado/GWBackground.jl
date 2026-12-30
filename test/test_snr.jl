using TestItems

@testitem "signal-to-noise ratio" begin
    using GWDistributions: JULIAN_YEAR_SEC

    @testset "snr from noise standard deviations" begin
        s = [1.0, 2.0, 3.0]
        σ = [0.5, 1.0, 0.25]
        @test snr(s, σ) ≈ sqrt(sum(s.^2 ./ σ.^2))
        # A bin without sensitivity adds nothing, and one without noise is infinitely loud.
        @test snr(s, [0.5, 1.0, Inf]) ≈ snr(s[1:2], σ[1:2])
        @test isinf(snr(s, [0.5, 0.0, 1.0]))
        @test_throws DimensionMismatch snr(s, [1.0, 2.0])
        @test_throws DimensionMismatch snr(s, [1.0])
    end

    @testset "snr of an estimator" begin
        network = Network([:H1, :L1, :V1])
        segments = (; num_segments = 1, segment_duration = JULIAN_YEAR_SEC)
        low = CrossCorrelationEstimator(network, 20.0:2.0:60.0; segments...)
        high = CrossCorrelationEstimator(network, 65.0:5.0:200.0; segments...)
        spectrum(e) = 1.0e-48 .* (frequencies(e) ./ 25.0).^(-7 / 3)

        # SNR² = 2 T Δf Σ S_h² / S_eff²
        f = frequencies(low)
        @test snr(spectrum(low), low) ≈
            sqrt(
                2 *
                    JULIAN_YEAR_SEC *
                    2.0 *
                    sum((spectrum(low) ./ effective_psd(network, f)).^2),
            )
        # Each band keeps its own bin width, so the SNRs add in quadrature.
        both = vcat(low, high)
        @test spectrum_uncertainty(both) ≈
            [spectrum_uncertainty(low); spectrum_uncertainty(high)]
        @test snr(spectrum(both), both) ≈
            hypot(snr(spectrum(low), low), snr(spectrum(high), high))
        # The SNR grows as the square root of the exposure.
        longer = CrossCorrelationEstimator(
            network,
            f;
            num_segments = 4,
            segment_duration = JULIAN_YEAR_SEC,
        )
        @test snr(spectrum(low), longer) ≈ 2 * snr(spectrum(low), low)
        @test_throws DimensionMismatch snr([1.0e-48], low)
    end
end

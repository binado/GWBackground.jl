using TestItems

@testsnippet SNRSetup begin
    using GWBackground: snr, snr²
    using GWDistributions: JULIAN_YEAR_SEC
end

@testitem "signal-to-noise ratio" setup = [SNRSetup] begin
    @testset "snr / snr²" begin
        s = [1.0, 2.0, 3.0]
        σ = [0.5, 1.0, 0.25]
        f = [10.0, 20.0, 30.0]
        T = JULIAN_YEAR_SEC
        # Same σ as the old `sgwb_scale` path: σ = effective_psd / sqrt(2 T df), df = 10 Hz
        df_bins = f[2] - f[1]
        eff = @. σ * sqrt(2.0 * T * df_bins)
        expected_sq = sum(s.^2 ./ σ.^2)
        @test snr²(s, eff, T, df_bins) ≈ expected_sq
        @test snr(s, eff, T, df_bins) ≈ sqrt(expected_sq)
        @test snr(s, eff, T, df_bins) ≈ sqrt(snr²(s, eff, T, df_bins))

        df0 = 0.5
        @test snr²([2.0], [4.0], T, df0) == 0.25 * T
        @test snr([2.0], [4.0], T, df0) == 0.5 * sqrt(T)

        @test_throws DimensionMismatch snr²([1.0, 2.0], [1.0, 2.0, 3.0], T, 1.0)
        @test isfinite(snr²([1.0, 2.0], [1.0, 2.0], T, df_bins))
        @test isinf(snr²([1.0, 2.0], [0.0, 1.0], T, df_bins))
        r = snr²([1.0, 2.0], [-1.0, 1.0], T, df_bins)
        @test r isa Real && isfinite(r)
    end
end

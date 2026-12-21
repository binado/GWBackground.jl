using GWBackground: spectral_snr, spectral_snr_squared
using GWDistributions: year_to_second
using Test

@testset "spectral_snr / spectral_snr_squared" begin
    s = [1.0, 2.0, 3.0]
    σ = [0.5, 1.0, 0.25]
    f = [10.0, 20.0, 30.0]
    T_yr = 1.0
    T_sec = year_to_second(T_yr)
    # Same σ as the old `sgwb_scale` path: σ = effective_psd / sqrt(2 T df), df = 10 Hz
    df_bins = f[2] - f[1]
    eff = @. σ * sqrt(2.0 * T_sec * df_bins)
    expected_sq = sum(s.^2 ./ σ.^2)
    @test spectral_snr_squared(s, eff, T_yr, df_bins) ≈ expected_sq
    @test spectral_snr(s, eff, T_yr, df_bins) ≈ sqrt(expected_sq)
    @test spectral_snr(s, eff, T_yr, df_bins) ≈
        sqrt(spectral_snr_squared(s, eff, T_yr, df_bins))

    T1_yr = 1.0
    T1_sec = year_to_second(T1_yr)
    df0 = 0.5
    @test spectral_snr_squared([2.0], [4.0], T1_yr, df0) == 0.25 * T1_sec
    @test spectral_snr([2.0], [4.0], T1_yr, df0) == 0.5 * sqrt(T1_sec)

    @test_throws DimensionMismatch spectral_snr_squared(
        [1.0, 2.0],
        [1.0, 2.0, 3.0],
        T1_yr,
        1.0,
    )
    @test isfinite(spectral_snr_squared([1.0, 2.0], [1.0, 2.0], T1_yr, df_bins))
    @test isinf(spectral_snr_squared([1.0, 2.0], [0.0, 1.0], T1_yr, df_bins))
    r = spectral_snr_squared([1.0, 2.0], [-1.0, 1.0], T1_yr, df_bins)
    @test r isa Real && isfinite(r)
end

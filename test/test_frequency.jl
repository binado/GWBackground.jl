using TestItems

@testsnippet FrequenciesSetup begin
    using GWDistributions: JULIAN_YEAR_SEC
end

@testitem "constants and frequency grids" setup = [FrequenciesSetup] begin
    @testset "LAL constants" begin
        @test SPEED_OF_LIGHT == 299792458.0
        @test JULIAN_YEAR_SEC == 31557600.0
        @test INCLINATION_MEAN == 2 / 5
        @test INCLINATION_RAW_SECOND_MOMENT == 71 / 315
        @test ISCO_ALPHA ≈ 1 / (π * 6^1.5)
        @test MEGAPARSEC == 1.0e6 * PARSEC
        @test SOLAR_MASS_IN_SECONDS > 0
    end

    @testset "frequency grids" begin
        linear = frequency_grid(10.0, 50.0, 5)
        @test linear == frequency_grid(LinearSpacing(), 10.0, 50.0, 5)
        @test linear[1] == 10.0
        @test linear[end] == 50.0
        @test length(linear) == 5
        @test all(diff(linear) .≈ 10.0)

        @test_throws ArgumentError frequency_grid(10.0, 10.0, 4)
        @test_throws ArgumentError frequency_grid(LinearSpacing(), 1.0, 2.0, 1)
        @test_throws MethodError frequency_grid(10.0, 50.0, 5, LinearSpacing())
    end

    @testset "bin widths" begin
        uniform = frequency_grid(LinearSpacing(), 20.0, 80.0, 4)
        widths = bin_widths(uniform)
        @test length(widths) == length(uniform)
        @test all(widths .≈ 20.0)
        @test frequency_bin_width(uniform) ≈ 20.0

        uneven = [10.0, 12.0, 16.0, 30.0]
        w = bin_widths(uneven)
        @test w ≈ [2.0, 3.0, 9.0, 14.0]
        @test_throws ArgumentError frequency_bin_width(uneven)
        @test_throws ArgumentError bin_widths([1.0])
        @test_throws ArgumentError bin_widths([2.0, 1.0])
    end

    @testset "spectral conversions and per-bin SNR" begin
        H₀ = 67.0
        f = [20.0, 40.0, 60.0]
        S = [1.0e-49, 2.0e-49, 4.0e-49]
        Ω = Ωgw(S, f, H₀)
        h0 = H₀ * 1000 / GWBackground.MEGAPARSEC
        @test S ≈ @. Ω * 3 * h0^2 / (4 * π^2 * f^3)

        @test characteristic_strain(S, f).^2 ≈ @. 2 * f * S
        T = 3600.0
        noise = [1.0e-48, 1.0e-48, 2.0e-48]
        hn = characteristic_noise(noise, f, T)
        @test hn ≈ @. sqrt(2 * f * noise) / (2 * T * f)^0.25

        Δf = 20.0
        per_bin = snr²_per_bin(S, noise, T, Δf)
        @test sum(per_bin) ≈ snr²(S, noise, T, Δf)
        @test snr²_per_bin(S, noise, T, bin_widths(f)) ≈ per_bin
    end
end

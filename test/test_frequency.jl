using TestItems

@testsnippet FrequenciesSetup begin
    using GWDistributions: JULIAN_YEAR_SEC
end

@testitem "constants and frequency grids" setup = [FrequenciesSetup] begin
    using GWBackground: ISOTROPIC_DETECTOR_RESPONSE, inclination_moments

    @testset "LAL constants" begin
        @test SPEED_OF_LIGHT == 299792458.0
        @test JULIAN_YEAR_SEC == 31557600.0
        @test ISCO_ALPHA ≈ 1 / (π * 6^1.5)
        @test MEGAPARSEC == 1.0e6 * PARSEC
        @test SOLAR_MASS_IN_SECONDS > 0
    end

    @testset "isotropic averages" begin
        # With x = cosι and a uniform polarization angle: I = (1 + 6x² + x⁴)/8, V = x(1 + x²)/2
        # and Q² + U² = ((1 - x²)²/8)², split evenly between Q and U.
        # Polynomials in x², averaged with E[x²ᵏ] = 1/(2k+1).
        average(a, b) = sum(
            a[i] * b[j] / (2 * (i + j - 2) + 1)
            for i in eachindex(a), j in eachindex(b)
        )
        intensity = (1, 6, 1) ./ 8
        linear = (1, -2, 1) ./ 8
        moments = inclination_moments(QuadrupolarInclination())
        mean_square = average(intensity, intensity)
        @test moments.mean ≈ average(intensity, (1,))
        @test moments.mean_square ≈ mean_square
        @test moments.linear_weight ≈ average(linear, linear) / 2 / mean_square
        # V² = x²(1 + x²)²/4
        @test moments.circular_weight ≈ average((0, 1, 2, 1) ./ 4, (1,)) / mean_square
        @test NORMALIZED_ORF_SCALE * ISOTROPIC_DETECTOR_RESPONSE ≈ 1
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

        for invalid in (
                [20.0, 20.0],
                [20.0, 19.0],
                [20.0, NaN],
                [20.0, 20.000001, 20.0000025],
            )
            @test_throws ArgumentError frequency_bin_width(invalid)
        end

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

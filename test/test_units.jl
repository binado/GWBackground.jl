using TestItems

@testsnippet UnitsSetup begin
    using DynamicQuantities: @u_str, @us_str, DimensionError, RealQuantity
    using ForwardDiff
    using Hubble: FlatLCDM
    using Random: Xoshiro
end

@testitem "constants and quantities" setup = [BackgroundModels, UnitsSetup] begin
    @testset "constants match the LAL literals" begin
        @test GRAVITATIONAL_CONSTANT == 6.6743e-11
        @test SOLAR_MASS_IN_SECONDS ≈ 4.925490947641267e-6 rtol = 1.0e-15
        @test PARSEC ≈ 3.085677581491367e16 rtol = 1.0e-15
    end

    @testset "observation times accept quantities" begin
        f = [20.0, 40.0, 60.0]
        S = [1.0e-49, 2.0e-49, 4.0e-49]
        noise = [1.0e-48, 1.0e-48, 2.0e-48]
        network = Network([:H1, :L1])
        year = 365.25 * 86400
        for T in (1u"yr", 1us"yr", RealQuantity(1u"yr"), 365.25u"day")
            @test snr(S, noise, T, 20.0) ≈ snr(S, noise, year, 20.0)
            @test snr²_per_bin(S, noise, T, 20.0) ≈ snr²_per_bin(S, noise, year, 20.0)
            @test characteristic_noise(noise, f, T) ≈ characteristic_noise(noise, f, year)
            @test pair_correlation_uncertainty(network, f; observation_time = T) ≈
                pair_correlation_uncertainty(network, f; observation_time = year)
            @test spectrum_uncertainty(noise, f; observation_time = T) ≈
                spectrum_uncertainty(noise, f; observation_time = year)
            e = CrossCorrelationEstimator(
                network,
                f;
                num_segments = 2,
                segment_duration = T,
            )
            @test e.segment_duration isa Float64
            @test e.observation_time ≈ 2 * year
        end
        @test_throws DimensionError snr(S, noise, 1u"m", 20.0)
        @test_throws DimensionError CrossCorrelationEstimator(
            network,
            f;
            num_segments = 1,
            segment_duration = 1u"Hz",
        )
        @test draw_num_events_per_segment(Xoshiro(1), 1u"minute", 0.5, 4u"s") ==
            draw_num_events_per_segment(Xoshiro(1), 60.0, 0.5, 4.0)
    end

    @testset "quantity-valued H₀ gives plain results" begin
        f = [20.0, 40.0, 60.0]
        S = [1.0e-49, 2.0e-49, 4.0e-49]
        H₀ = 67.0us"km/s/Constants.Mpc"
        @test Ωgw(S, f, H₀) ≈ Ωgw(S, f, 67.0)
        @test Ωgw(S, f, 67.0u"km/s/Constants.Mpc") ≈ Ωgw(S, f, 67.0)
        @test_throws DimensionError Ωgw(S, f, 67.0u"km/s")

        kernel(h) = phinney_kernel([0.1, 1.0], [1.0, 2.0], ones(2), FlatLCDM(h, 0.3), 1.0)
        @test kernel(H₀) isa Vector{Float64}
        @test kernel(H₀) ≈ kernel(67.0)

        rate(z, Λ) = Λ.R₀
        Λ = (; H₀ = 67.0, Ωₘ = 0.3, R₀ = 30.0)
        inspiral = _inspiral_background(
            rate;
            minimum_redshift = 0.0,
            maximum_redshift = 2.0,
            minimum_component_mass = 1.0,
            maximum_component_mass = 2.5,
            num_redshift_nodes = 8,
        )
        spectrum = _spectrum_solver(inspiral, f)
        @test spectrum(merge(Λ, (; H₀))) isa Vector{Float64}
        @test spectrum(merge(Λ, (; H₀))) ≈ spectrum(Λ)

        # Stripping units keeps the likelihood path inferable and differentiable.
        @test (@inferred spectrum(Λ)) isa Vector{Float64}
        gradient = ForwardDiff.derivative(h -> sum(spectrum(merge(Λ, (; H₀ = h)))), 67.0)
        @test gradient ≈ -sum(spectrum(Λ)) / 67.0
    end
end

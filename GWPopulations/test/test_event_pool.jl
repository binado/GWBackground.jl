using Test
using GWPopulations
using Distributions: cdf, logpdf, quantile
using GWDistributions: madau_dickinson_redshift_distribution, total_merger_rate, gw_luminosity_distance
import QuasiMonteCarlo
using Random: Xoshiro
using Statistics: mean

@testset "COBA event pool" begin
    pop = coba(OrderedUniformSourceMassPair(; low = 1.0, high = 2.5))
    params = (;
        H0 = 67.66, Ωₘ = 0.3096, γ = 1.42, κ = 4.62, z_peak = 1.84,
        local_merger_rate = 240.0, xi_0 = 1.2, xi_n = 2.0,
    )
    dist = madau_dickinson_redshift_distribution(;
        params, minimum_redshift = 0.35, maximum_redshift = 10.0
    )
    n = 4096
    result = draw_event_pool(Xoshiro(42), pop, dist, n)
    sources = result.sources
    @test result == draw_event_pool(Xoshiro(42), pop, dist, n)
    @test result.observer_rate_hz == total_merger_rate(dist) > 0
    @test keys(sources) == (
        colnames(pop)..., :redshift, :right_ascension, :declination,
        :polarization_angle, :coa_phase, :luminosity_distance,
    )
    @test all(column -> length(column) == n, sources)

    @test all(isfinite, logpdf(merge(pop, extrinsic(dist)), sources))
    @test all(0.35 .<= sources.redshift .<= 10.0)
    probabilities = cdf.(Ref(dist), sources.redshift)
    @test mean(probabilities) ≈ 0.5 atol = 0.02
    @test mean(abs2, probabilities) ≈ 1 / 3 atol = 0.02
    @test sources.luminosity_distance == gw_luminosity_distance.(Ref(dist), sources.redshift)

    @test all(0 .<= sources.right_ascension .< 2π)
    @test all(-π / 2 .<= sources.declination .<= π / 2)
    @test mean(sin, sources.declination) ≈ 0 atol = 0.025
    @test mean(abs2, sin.(sources.declination)) ≈ 1 / 3 atol = 0.02
    @test all(0 .<= sources.polarization_angle .< π)
    @test all(0 .<= sources.coa_phase .< 2π)

    # A quasi-Monte Carlo sampler gives a pool with the same columns.
    sobol = QuasiMonteCarlo.SobolSample()
    @test keys(draw_event_pool(sobol, pop, dist, 64).sources) == keys(sources)

    @test all(isempty, draw_event_pool(Xoshiro(42), pop, dist, 0).sources)
    @test_throws ArgumentError draw_event_pool(Xoshiro(42), pop, dist, -1)
    zero_rate = madau_dickinson_redshift_distribution(;
        params = (; params..., local_merger_rate = 0.0)
    )
    @test_throws ArgumentError draw_event_pool(Xoshiro(42), pop, zero_rate, n)
end

@testset "isotropic declination" begin
    d = IsotropicDeclination()
    @test cdf(d, 0.0) ≈ 0.5
    @test quantile(d, cdf(d, 0.3)) ≈ 0.3
    @test logpdf(d, 0.0) ≈ -log(2)
    @test logpdf(d, 2.0) == -Inf
    @test cdf(d, -2.0) == 0.0 && cdf(d, 2.0) == 1.0
end

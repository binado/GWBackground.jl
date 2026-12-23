using Test
using GWPopulations
using Distributions: Uniform, cdf, logpdf, quantile
using GWDistributions: madau_dickinson_redshift_distribution
using Hubble: cosmology, luminosity_distance
import QuasiMonteCarlo
using Random: Random, Xoshiro
using Statistics: mean

const _event_params = (;
    H₀ = 67.66,
    Ωₘ = 0.3096,
    γ = 1.42,
    κ = 4.62,
    z_peak = 1.84,
    local_merger_rate = 240.0,
    xi_0 = 1.2,
    xi_n = 2.0,
)
_reference_distance(z) = luminosity_distance(cosmology(_event_params), z) *
    (_event_params.xi_0 + (1 - _event_params.xi_0) / (1 + z)^_event_params.xi_n)

const _event_redshifts = madau_dickinson_redshift_distribution(;
    params = _event_params,
    minimum_redshift = 0.35,
    maximum_redshift = 10.0,
)
const _event_population = merge(
    coba(OrderedUniformSourceMassPair(; low = 1.0, high = 2.5)),
    extrinsic(_event_redshifts),
)

@testset "scalar population draws" begin
    pop = _event_population
    row = rand(Xoshiro(7), pop)
    batch = rand(Xoshiro(7), pop, 1)
    @test keys(row) == colnames(pop)
    @test all(x -> x isa Float64, row)
    @test row == map(only, batch)
    # The joint mass pair is flattened into ordered scalar columns.
    @test haskey(row, :source_frame_mass_1) && haskey(row, :source_frame_mass_2)
    @test row.source_frame_mass_1 == only(batch.source_frame_mass_1) &&
        row.source_frame_mass_2 == only(batch.source_frame_mass_2)
    @test 1.0 <= row.source_frame_mass_2 <= row.source_frame_mass_1 <= 2.5
    @test rand(Xoshiro(7), pop) == row
    @test rand(Xoshiro(8), pop) != row
    @test isfinite(only(logpdf(pop, map(x -> [x], row))))

    # The default-RNG overload follows the task-local stream.
    Random.seed!(11)
    default_row = rand(pop)
    Random.seed!(11)
    @test default_row == map(only, rand(pop, 1))
    @test keys(default_row) == colnames(pop)
end

@testset "luminosity distance" begin
    pop = _event_population

    row = with_luminosity_distance(rand(Xoshiro(3), pop), pop)
    @test keys(row) == (colnames(pop)..., :luminosity_distance)
    @test row.luminosity_distance isa Float64
    @test with_luminosity_distance((; redshift = 1.0), pop).luminosity_distance /
        luminosity_distance(cosmology(_event_params), 1.0) ≈
        1.15
    @test row.luminosity_distance ≈ _reference_distance(row.redshift)

    n = 4096
    draws = rand(Xoshiro(42), pop, n)
    events = with_luminosity_distance(draws, pop)
    @test keys(events) == (colnames(pop)..., :luminosity_distance)
    @test all(name -> events[name] === draws[name], keys(draws))
    @test events.luminosity_distance ≈ _reference_distance.(draws.redshift)
    @test all(>(0), events.luminosity_distance)
    @test issorted(events.luminosity_distance[sortperm(events.redshift)])
    # Mpc: at z = 0.35 the distance is about 2 Gpc, above the Hubble-law estimate c z / H₀.
    nearby = with_luminosity_distance((; redshift = 0.35), pop)
    @test 0.35 * 299_792.458 / 67.66 < nearby.luminosity_distance < 3000

    empty_events = with_luminosity_distance(rand(Xoshiro(42), pop, 0), pop)
    @test keys(empty_events) == keys(events)
    @test isempty(empty_events.luminosity_distance)
    @test eltype(empty_events.luminosity_distance) == Float64

    sobol = QuasiMonteCarlo.sample(64, pop, QuasiMonteCarlo.SobolSample())
    sobol_events = with_luminosity_distance(sobol, pop)
    @test keys(sobol_events) == keys(events)
    @test all(name -> sobol_events[name] === sobol[name], keys(sobol))
    @test sobol_events.luminosity_distance ≈ _reference_distance.(sobol.redshift)
end

@testset "propagation parameters agree with the redshift law" begin
    base = Base.structdiff(_event_params, (; xi_0 = nothing, xi_n = nothing))
    function population(params)
        z = madau_dickinson_redshift_distribution(;
            params,
            minimum_redshift = 0.35,
            maximum_redshift = 10.0,
        )
        return extrinsic(z)
    end
    event = (; redshift = 1.0)
    d = luminosity_distance(cosmology(base), 1.0)
    @test with_luminosity_distance(event, population(base)).luminosity_distance ≈ d
    @test with_luminosity_distance(
        event,
        population((; base..., xi_0 = 1.0, xi_n = 2.0)),
    ).luminosity_distance ≈
        d
    @test_throws ArgumentError with_luminosity_distance(
        event,
        population((; base..., Ξ₀ = 1.2, Ξₙ = 2.0)),
    )
    @test_throws ArgumentError with_luminosity_distance(
        event,
        population((; base..., xi_0 = 1.2)),
    )
end

@testset "extrinsic event population" begin
    pop = _event_population
    n = 4096
    sources = rand(Xoshiro(42), pop, n)
    @test all(isfinite, logpdf(pop, sources))
    @test all(0.35 .<= sources.redshift .<= 10.0)
    probabilities = cdf.(Ref(_event_redshifts), sources.redshift)
    @test mean(probabilities) ≈ 0.5 atol = 0.02
    @test mean(abs2, probabilities) ≈ 1 / 3 atol = 0.02

    @test all(0 .<= sources.right_ascension .< 2π)
    @test all(-π / 2 .<= sources.declination .<= π / 2)
    @test mean(sin, sources.declination) ≈ 0 atol = 0.025
    @test mean(abs2, sin.(sources.declination)) ≈ 1 / 3 atol = 0.02
    @test all(0 .<= sources.polarization_angle .< π)
    @test all(0 .<= sources.coa_phase .< 2π)
end

@testset "isotropic declination" begin
    d = IsotropicDeclination()
    @test cdf(d, 0.0) ≈ 0.5
    @test quantile(d, cdf(d, 0.3)) ≈ 0.3
    @test logpdf(d, 0.0) ≈ -log(2)
    @test logpdf(d, 2.0) == -Inf
    @test cdf(d, -2.0) == 0.0 && cdf(d, 2.0) == 1.0
end

@testset "event pool helpers are removed" begin
    @test !isdefined(GWPopulations, :draw_event_pool)
end

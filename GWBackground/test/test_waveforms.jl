using AbstractWaveforms:
    AbstractWaveformGenerator,
    TimeDomain,
    mode_angles,
    polarizations,
    supports_tides
using FrequencyDomainWaveforms: IMRPhenomD, IMRPhenomXAS, IMRPhenomXAS_NRTidalv3, TaylorF2
using Hubble: FlatLCDM, luminosity_distance
using GWBackground: ReferenceIntensityCatalog, intensity, waveform_parameters
using GWDistributions:
    OrderedUniformSourceMassPair,
    Population,
    UniformAlignedSpin,
    UniformCosine,
    UniformTidal
using Test

const _FREQUENCIES = range(20.0; step = 4.0, length = 16)

function _source(; distance = 100.0, lambda_1 = 0.0, lambda_2 = 0.0, theta_jn = 0.0)
    return (;
        mass_1 = 36.0,
        mass_2 = 29.0,
        luminosity_distance = distance,
        theta_jn,
        phase = 0.2,
        a_1 = 0.1,
        a_2 = 0.0,
        tilt_1 = 0.0,
        tilt_2 = 0.0,
        lambda_1,
        lambda_2,
    )
end

@testset "face-on intensity from native IMR waveforms" begin
    for generator in (TaylorF2(), IMRPhenomD(), IMRPhenomXAS())
        @test !supports_tides(generator)
        stokes_i = intensity(_FREQUENCIES, (_source(),), generator)
        @test size(stokes_i) == (length(_FREQUENCIES), 1)
        @test all(isfinite, stokes_i)
        @test any(stokes_i .> 0)
        near = intensity(_FREQUENCIES, (_source(; distance = 100.0),), generator)
        far = intensity(_FREQUENCIES, (_source(; distance = 200.0),), generator)
        positive = near[:, 1] .> 0
        @test far[positive, 1] ≈ near[positive, 1] ./ 4 rtol = 1.0e-8
        @test_throws ArgumentError intensity(
            _FREQUENCIES,
            (_source(; lambda_1 = 400.0),),
            generator,
        )
    end
end

@testset "zero tides are omitted and face-on is the default" begin
    generator = TaylorF2()
    bare = (; mass_1 = 36.0, mass_2 = 29.0, luminosity_distance = 100.0)
    with_zeros = merge(bare, (; lambda_1 = 0.0, lambda_2 = 0.0))
    bare_prepared = waveform_parameters(bare, generator)
    @test polarizations(_FREQUENCIES, bare_prepared, generator) ==
        polarizations(_FREQUENCIES, waveform_parameters(with_zeros, generator), generator)
    @test first(mode_angles(bare_prepared, generator)) == 0.0
    @test waveform_parameters(generator, bare_prepared) === bare_prepared
    face = intensity(_FREQUENCIES, (bare,), generator)
    edge = intensity(_FREQUENCIES, ((; bare..., theta_jn = π / 2),), generator)
    @test sum(face) > sum(edge)
end

@testset "canonical binary parameters reach the tidal generator" begin
    generator = IMRPhenomXAS_NRTidalv3()
    frequencies = range(20.0; step = 20.0, length = 40)
    source = (;
        source_frame_mass_1 = 1.5,
        source_frame_mass_2 = 1.2,
        redshift = 0.3,
        luminosity_distance = 100.0,
        inclination = 0.7,
        coa_phase = 0.4,
        spin_1z = -0.08,
        spin_2z = 0.05,
        lambda_1 = 250.0,
        lambda_2 = 650.0,
    )
    expected = (;
        mass_1 = 1.3 * 1.5,
        mass_2 = 1.3 * 1.2,
        luminosity_distance = 100.0,
        theta_jn = 0.7,
        phase = 0.4,
        a_1 = 0.08,
        tilt_1 = Float64(π),
        a_2 = 0.05,
        tilt_2 = 0.0,
        lambda_1 = 250.0,
        lambda_2 = 650.0,
    )
    @test supports_tides(generator)
    prepared = waveform_parameters(source, generator)
    @test polarizations(frequencies, prepared, generator) ≈
        polarizations(frequencies, expected, generator)
    @test waveform_parameters(generator, prepared) === prepared
    detector_frame = (;
        detector_frame_mass_1 = expected.mass_1,
        detector_frame_mass_2 = expected.mass_2,
        source.luminosity_distance,
        source.inclination,
        source.coa_phase,
        source.spin_1z,
        source.spin_2z,
        source.lambda_1,
        source.lambda_2,
    )
    @test polarizations(
        frequencies,
        waveform_parameters(detector_frame, generator),
        generator,
    ) ≈
        polarizations(frequencies, expected, generator)
    tidal = polarizations(frequencies, waveform_parameters(source, generator), generator)
    untidal = polarizations(
        frequencies,
        waveform_parameters(merge(source, (; lambda_1 = 0.0, lambda_2 = 0.0)), generator),
        generator,
    )
    @test all(isfinite, tidal)
    @test tidal ≉ untidal
    @test intensity(frequencies, (source,), generator) ≈ sum(abs2, tidal; dims = 2)
end

@testset "signed spin aliases and physical model validation" begin
    generator = TaylorF2()
    base = (;
        mass_1 = 36.0,
        mass_2 = 29.0,
        luminosity_distance = 100.0,
        theta_jn = 0.4,
        phase = 0.2,
    )
    signed = (; base..., chi_1 = -0.08, chi_2 = 0.05)
    catalog = (; base..., spin_1z = -0.08, spin_2z = 0.05)
    expected = polarizations(_FREQUENCIES, signed, generator)
    @test polarizations(_FREQUENCIES, waveform_parameters(signed, generator), generator) ≈
        expected
    @test polarizations(_FREQUENCIES, waveform_parameters(catalog, generator), generator) ≈
        expected
    @test_throws ArgumentError waveform_parameters(
        (; catalog..., eccentricity = 0.1),
        generator,
    )
    @test_throws ArgumentError waveform_parameters((; base..., chi_1 = 1.1), generator)
end

@testset "face-on reference catalog keeps source-frame draws" begin
    generator = IMRPhenomXAS_NRTidalv3()
    reference_redshift = 0.2
    samples = (;
        source_frame_mass_1 = [1.5],
        source_frame_mass_2 = [1.2],
        spin_1z = [-0.08],
        spin_2z = [0.05],
        lambda_1 = [250.0],
        lambda_2 = [650.0],
        inclination = [1.0],
    )
    spin = UniformAlignedSpin(; a_max = 0.1)
    tide = UniformTidal(; Λ_max = 1000.0)
    proposal = Population(;
        source_frame_mass = OrderedUniformSourceMassPair(; low = 1.0, high = 2.0),
        spin_1z = spin,
        spin_2z = spin,
        lambda_1 = tide,
        lambda_2 = tide,
        inclination = UniformCosine(),
    )
    catalog = ReferenceIntensityCatalog(
        _FREQUENCIES,
        generator,
        samples;
        proposal,
        reference_redshift,
        cosmology = FlatLCDM(67.66, 0.3),
    )
    source = (;
        mass_1 = 1.2 * 1.5,
        mass_2 = 1.2 * 1.2,
        luminosity_distance = catalog.reference_distance,
        theta_jn = 0.0,
        a_1 = 0.08,
        tilt_1 = Float64(π),
        a_2 = 0.05,
        tilt_2 = 0.0,
        lambda_1 = 250.0,
        lambda_2 = 650.0,
    )
    @test catalog.intensity ≈ intensity(_FREQUENCIES, (source,), generator)
    @test catalog.intrinsic == samples
    @test catalog.proposal === proposal
    c = FlatLCDM(67.66, 0.3)
    modified = ReferenceIntensityCatalog(
        _FREQUENCIES,
        generator,
        samples;
        proposal,
        reference_redshift = 1.0,
        cosmology = c,
        xi_0 = 1.2,
        xi_n = 2.0,
    )
    @test modified.reference_distance ≈ 1.15 * luminosity_distance(c, 1.0)
    @test_throws ArgumentError ReferenceIntensityCatalog(
        _FREQUENCIES,
        generator,
        samples;
        proposal,
        reference_redshift = 1.0,
        cosmology = c,
        xi_0 = 1.2,
    )
end

struct _TimeDomainGenerator <: AbstractWaveformGenerator{TimeDomain} end

@testset "time-domain generators are rejected on frequency grids" begin
    # Without sources no waveform is evaluated, so only the signature can reject the generator.
    @test_throws MethodError intensity(_FREQUENCIES, (), _TimeDomainGenerator())
    @test size(intensity(_FREQUENCIES, (), TaylorF2())) == (length(_FREQUENCIES), 0)
end

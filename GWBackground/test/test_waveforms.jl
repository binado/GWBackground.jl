using AbstractWaveforms: AbstractWaveformGenerator, TimeDomain, polarizations
using FrequencyDomainWaveforms: IMRPhenomD, IMRPhenomXAS, IMRPhenomXAS_NRTidalv3, TaylorF2
using BackgroundCosmology: FlatLCDM
using GWBackground:
    ReferenceIntensityCatalog,
    intensity,
    supports_tidal_parameters,
    waveform_parameters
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
        @test !supports_tidal_parameters(generator)
        stokes_i = intensity(_FREQUENCIES, (_source(),), generator)
        @test size(stokes_i) == (length(_FREQUENCIES), 1)
        @test all(isfinite, stokes_i)
        @test any(stokes_i .> 0)
        near = intensity(_FREQUENCIES, (_source(; distance = 100.0),), generator)
        far = intensity(_FREQUENCIES, (_source(; distance = 200.0),), generator)
        positive = near[:, 1] .> 0
        @test far[positive, 1] ≈ near[positive, 1] ./ 4 rtol = 1.0e-8
        sources = [_source(; distance = 100.0), _source(; distance = 200.0)]
        @test reinterpret(UInt64, intensity(_FREQUENCIES, sources, generator)) ==
            reinterpret(UInt64, hcat(near, far))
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
    @test waveform_parameters(bare, generator) == waveform_parameters(with_zeros, generator)
    @test waveform_parameters(bare, generator).theta_jn == 0.0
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
    @test supports_tidal_parameters(generator)
    @test waveform_parameters(source, generator) == expected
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
    @test waveform_parameters(detector_frame, generator) == expected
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
        redshift = [0.8],
    )
    proposal_log_prob = [-1.0]
    catalog = ReferenceIntensityCatalog(
        _FREQUENCIES,
        generator,
        samples;
        proposal_log_prob,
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
    @test catalog.proposal_log_prob == proposal_log_prob
end

@testset "reference catalog intensities are bitwise identical when threaded" begin
    generator = IMRPhenomXAS_NRTidalv3()
    frequencies = range(20.0; step = 20.0, length = 120)
    samples = (;
        source_frame_mass_1 = [1.6 + 0.001 * i for i in 1:32],
        source_frame_mass_2 = fill(1.2, 32),
        lambda_1 = fill(250.0, 32),
        lambda_2 = [400.0 + i for i in 1:32],
    )
    options = (;
        proposal_log_prob = zeros(32),
        reference_redshift = 0.2,
        cosmology = FlatLCDM(67.66, 0.3),
    )
    serial = ReferenceIntensityCatalog(
        frequencies,
        generator,
        samples;
        options...,
        threaded = false,
    )
    threaded = ReferenceIntensityCatalog(frequencies, generator, samples; options...)
    @test any(>(0), serial.intensity)
    @test serial.intensity[:, 1] != serial.intensity[:, end]
    @test reinterpret(UInt64, threaded.intensity) == reinterpret(UInt64, serial.intensity)

    # Length-known non-vector iterables still use the serial path and keep column order.
    sources = [_source(; distance = 150.0 + i) for i in 1:8]
    iterable = (source for source in sources)
    @test intensity(_FREQUENCIES, iterable, IMRPhenomXAS(); threaded = true) ==
        intensity(_FREQUENCIES, sources, IMRPhenomXAS(); threaded = false)
    @test size(intensity(_FREQUENCIES, empty(sources), IMRPhenomXAS())) ==
        (length(_FREQUENCIES), 0)
end

struct _TimeDomainGenerator <: AbstractWaveformGenerator{TimeDomain} end

@testset "time-domain generators are rejected on frequency grids" begin
    # Without sources no waveform is evaluated, so only the signature can reject the generator.
    @test_throws MethodError intensity(_FREQUENCIES, (), _TimeDomainGenerator())
    @test size(intensity(_FREQUENCIES, (), TaylorF2())) == (length(_FREQUENCIES), 0)
end

using Distributions: Poisson, Uniform
using AbstractWaveforms: AbstractWaveformGenerator, mode_angles, polarizations
import AbstractWaveforms
using FrequencyDomainWaveforms: FrequencyDomain, IMRPhenomXAS_NRTidalv3, TaylorF2
using GWBackground:
    CrossCorrelationEstimator,
    CrossCorrelationMeasurement,
    Detector,
    FixedSpectrumInjection,
    GWBackground,
    NORMALIZED_ORF_SCALE,
    Network,
    cross_correlation_standard_deviation,
    detector_pairs,
    draw_num_events_per_segment,
    frequencies,
    overlap_reduction_function,
    project_background,
    psd,
    select_network,
    simulate_cbc_background_data,
    simulation,
    split_events_into_segments,
    total_merger_rate,
    waveform_parameters,
    with_luminosity_distance
using GWDistributions:
    MadauDickinson,
    OrderedUniformSourceMassPair,
    Population,
    RedshiftDistribution,
    UniformCosine,
    extrinsic,
    second_to_year,
    year_to_second
using Hubble: FlatLCDM, luminosity_distance
using JLD2: JLD2
using Random: Xoshiro
using Statistics: mean, std
using StructArrays: StructArray, StructArrays
using Test

const _FREQUENCIES = range(30.0; step = 10.0, length = 4)

function _event(; kwargs...)
    defaults = (;
        mass_1 = 36.0,
        mass_2 = 29.0,
        luminosity_distance = 400.0,
        right_ascension = 0.4,
        declination = -0.2,
        polarization_angle = 0.3,
        a_1 = 0.0,
        a_2 = 0.0,
        tilt_1 = 0.0,
        tilt_2 = 0.0,
        arrival_time = 0.0,
    )
    return merge(defaults, NamedTuple(kwargs))
end

# One segment holding the given events.
_segment(events::NamedTuple...) = [events...]
_segment() = typeof(_event())[]

# Population with an observer rate of about 0.47 Hz, so that 4 s segments hold about two
# events. Detector-frame masses come from the source-frame pair and the redshift; no tides,
# so TaylorF2 applies.
function _cbc_population(; R₀ = 4.0e7, propagation = (; xi_0 = 1.2, xi_n = 1.91))
    params = (;
        H₀ = 67.66,
        Ωₘ = 0.3096,
        γ = 2.35,
        κ = 4.4,
        z_peak = 2.14,
        R₀,
        propagation...,
    )
    redshifts = RedshiftDistribution(
        MadauDickinson();
        params,
        minimum_redshift = 0.01,
        maximum_redshift = 0.1,
    )
    intrinsic = Population(;
        source_frame_mass = OrderedUniformSourceMassPair(; low = 20.0, high = 40.0),
        inclination = UniformCosine(),
    )
    return merge(intrinsic, extrinsic(redshifts))
end

# GW luminosity distances of `_cbc_population`'s cosmology and propagation, computed here
# independently of the package.
function _with_distances(events)
    cosmology = FlatLCDM(67.66, 0.3096)
    distance = [
        luminosity_distance(cosmology, z) * (1.2 + (1 - 1.2) / (1 + z)^1.91)
        for z in events.redshift
    ]
    return StructArray((;
        StructArrays.components(events)...,
        luminosity_distance = distance,
    ))
end

# Independent serial detector strains of one event: plus and cross polarizations through
# the antenna patterns at GMST zero, delayed from the geocenter, shifted to `arrival_time`.
function _reference_strains(event, network, grid)
    strain = polarizations(grid, waveform_parameters(event, TaylorF2()), TaylorF2())
    strains = Matrix{ComplexF64}(undef, length(grid), length(network))
    for (d, detector) in enumerate(network.detectors)
        plus, cross = GWBackground.antenna_pattern(
            event.right_ascension,
            event.declination,
            event.polarization_angle,
            0.0,
            detector,
        )
        delay = GWBackground.time_delay_from_geocenter(
            event.right_ascension,
            event.declination,
            0.0,
            detector,
        )
        for (i, f) in enumerate(grid)
            strains[i, d] = (plus * strain[i, 1] + cross * strain[i, 2]) *
                cis(-2π * f * (delay + event.arrival_time))
        end
    end
    return strains
end

struct _AllocatingTaylorF2 <: AbstractWaveformGenerator{FrequencyDomain} end
AbstractWaveforms.waveform_parameters(
    ::_AllocatingTaylorF2,
    source,
) = AbstractWaveforms.waveform_parameters(TaylorF2(), source)
AbstractWaveforms.polarizations(
    grid::AbstractRange{Float64},
    params,
    ::_AllocatingTaylorF2,
) = polarizations(grid, params, TaylorF2())

_pair_power(strain, a, b) = real.(conj.(strain[:, a]) .* strain[:, b])

# Exception raised inside a projection worker, unwrapped from Julia's threaded exception
# handling.
function _worker_exception(f)
    try
        f()
    catch err
        return err isa CompositeException ? only(err.exceptions).task.exception : err
    end
    return nothing
end

const _ONE_YEAR = (; num_segments = 1, segment_duration = year_to_second(1.0))

@testset "noise-free fixed simulation sits on the overlap times the spectrum" begin
    detectors = Network([:H1, :L1, :V1])
    frequencies = range(25.0; step = 25.0, length = 3)
    spectrum = [1.0e-48, 4.0e-49, 1.0e-49]
    estimator = CrossCorrelationEstimator(detectors, frequencies; _ONE_YEAR...)
    experiment = simulation(estimator, FixedSpectrumInjection(spectrum))
    @test !experiment.detector_noise
    quiet = rand(Xoshiro(1), experiment)
    other = rand(Xoshiro(2), experiment)
    @test quiet isa CrossCorrelationMeasurement
    @test GWBackground.frequencies(quiet) == collect(frequencies)
    @test quiet.cross_correlation_estimator == other.cross_correlation_estimator
    for (index, (first, second)) in enumerate(((:H1, :L1), (:H1, :V1), (:L1, :V1)))
        overlap = overlap_reduction_function(
            detectors[first].detector,
            detectors[second].detector,
            frequencies,
        )
        @test all(!=(1.0), overlap)
        @test quiet.cross_correlation_estimator[index, :] ≈ overlap .* spectrum
    end
    default_rng_draw = rand(experiment)
    @test default_rng_draw.cross_correlation_estimator ≈ quiet.cross_correlation_estimator
    noisy_experiment = simulation(
        estimator,
        FixedSpectrumInjection(spectrum);
        detector_noise = true,
    )
    noisy = rand(Xoshiro(1), noisy_experiment)
    again = rand(Xoshiro(1), noisy_experiment)
    @test noisy.cross_correlation_estimator == again.cross_correlation_estimator
    @test noisy.segment_counts == again.segment_counts
    @test noisy.cross_correlation_estimator != quiet.cross_correlation_estimator
    @test rand(Xoshiro(2), noisy_experiment).cross_correlation_estimator !=
        noisy.cross_correlation_estimator
end

@testset "fixed simulation noise follows the estimator standard deviation" begin
    network = Network([:H1, :L1])
    frequencies = range(30.0; step = 10.0, length = 4)
    spectrum = fill(1.0e-47, length(frequencies))
    estimator = CrossCorrelationEstimator(
        network,
        frequencies;
        num_segments = 50,
        segment_duration = 100.0,
    )
    experiment = simulation(
        estimator,
        FixedSpectrumInjection(spectrum);
        detector_noise = true,
    )
    rng = Xoshiro(11)
    trials = reduce(
        vcat,
        [rand(rng, experiment).cross_correlation_estimator for _ in 1:2000],
    )
    sigma = cross_correlation_standard_deviation(estimator)
    @test std(trials; dims = 1) ≈ sigma rtol = 0.1 atol = 0
    @test sigma ≈
        cross_correlation_standard_deviation(
            network,
            frequencies;
            observation_time = second_to_year(5000.0),
        )
end

@testset "fixed counts are metadata following the estimator segmentation" begin
    network = Network([:H1, :L1])
    frequencies = range(30.0; step = 10.0, length = 4)
    spectrum = fill(1.0e-47, length(frequencies))
    few = CrossCorrelationEstimator(
        network,
        frequencies;
        num_segments = 2,
        segment_duration = 50.0,
    )
    many = CrossCorrelationEstimator(
        network,
        frequencies;
        num_segments = 400,
        segment_duration = 50.0,
    )
    sparse = rand(Xoshiro(3), simulation(few, FixedSpectrumInjection(spectrum)))
    dense = rand(
        Xoshiro(3),
        simulation(many, FixedSpectrumInjection(spectrum); expected_count = 7.0),
    )
    @test length(sparse.segment_counts) == 2
    @test length(dense.segment_counts) == 400
    @test mean(dense.segment_counts) ≈ 7.0 rtol = 0.1
    @test dense.cross_correlation_estimator == sparse.cross_correlation_estimator
    none = rand(
        Xoshiro(3),
        simulation(many, FixedSpectrumInjection(spectrum); expected_count = 0),
    )
    @test iszero(none.segment_counts)
    @test none.cross_correlation_estimator == sparse.cross_correlation_estimator
end

@testset "fixed simulation binding and borrowed spectrum" begin
    network = Network([:H1, :L1])
    frequencies = [20.0, 30.0, 40.0]
    estimator = CrossCorrelationEstimator(
        network,
        frequencies;
        num_segments = 1,
        segment_duration = 4.0,
    )
    spectrum = [1.0e-48, 4.0e-49, 1.0e-49]
    @test_throws DimensionMismatch simulation(
        estimator,
        FixedSpectrumInjection(spectrum[1:2]),
    )
    @test_throws ArgumentError simulation(
        estimator,
        FixedSpectrumInjection(spectrum);
        expected_count = -1.0,
    )
    # Fixed spectra accept any grid; Fourier-mode constraints are CBC-only.
    @test rand(simulation(estimator, FixedSpectrumInjection(spectrum))) isa
        CrossCorrelationMeasurement
    experiment = simulation(estimator, FixedSpectrumInjection(spectrum))
    first = rand(Xoshiro(1), experiment)
    spectrum .*= 2
    second = rand(Xoshiro(1), experiment)
    @test second.cross_correlation_estimator ≈ 2 .* first.cross_correlation_estimator
    @test first.cross_correlation_estimator !== second.cross_correlation_estimator
    @test first.segment_counts !== second.segment_counts
    first.cross_correlation_estimator .= 0
    first.segment_counts .= -1
    third = rand(Xoshiro(1), experiment)
    @test third.cross_correlation_estimator == second.cross_correlation_estimator
    @test third.segment_counts == second.segment_counts
end

@testset "zero-overlap bin preservation in CrossCorrelationMeasurement" begin
    psd_curve = Network([:H1])[:H1].psd
    d1 = Detector(;
        latitude = 0.6,
        longitude = 1.1,
        elevation = 20.0,
        xarm_azimuth = 0.2,
        yarm_azimuth = 0.2 + π / 2,
        arm_lengths = (4000.0, 4000.0),
    )
    d2 = Detector(;
        latitude = 0.6,
        longitude = 1.1,
        elevation = 20.0,
        xarm_azimuth = 0.2 + π / 4,
        yarm_azimuth = 0.2 + 3π / 4,
        arm_lengths = (4000.0, 4000.0),
    )
    orthogonal = Network([:A, :B], [d1, d2], [psd_curve, psd_curve])
    frequencies = range(25.0; step = 25.0, length = 3)
    spectrum = [1.0e-48, 4.0e-49, 1.0e-49]
    estimator = CrossCorrelationEstimator(orthogonal, frequencies; _ONE_YEAR...)
    quiet = rand(Xoshiro(1), simulation(estimator, FixedSpectrumInjection(spectrum)))
    @test all(isfinite, quiet.cross_correlation_estimator)
    @test isapprox(quiet.cross_correlation_estimator, zeros(1, 3); atol = 1.0e-60)
    noisy = rand(
        Xoshiro(1),
        simulation(estimator, FixedSpectrumInjection(spectrum); detector_noise = true),
    )
    @test all(isfinite, noisy.cross_correlation_estimator)
    @test all(!iszero, noisy.cross_correlation_estimator)
end

@testset "missing source columns are errors, not defaults" begin
    using GWBackground: waveform_parameters
    source = (mass_1 = 30.0, mass_2 = 25.0, luminosity_distance = 500.0)
    generator = TaylorF2()
    @test first(mode_angles(waveform_parameters(source, generator), generator)) == 0.0
    @test first(mode_angles(
        waveform_parameters(merge(source, (inclination = 0.7,)), generator),
        generator,
    )) ==
        0.7
    @test_throws ArgumentError GWBackground._event_sky(source)
end

@testset "Poisson counts per segment" begin
    T = 4.0
    observation_time = second_to_year(5 * T)
    counts = draw_num_events_per_segment(Xoshiro(1), observation_time, 0.5, T)
    @test counts isa Vector{Int}
    @test counts == rand(Xoshiro(1), Poisson(0.5 * T), 5)
    @test draw_num_events_per_segment(Xoshiro(1), observation_time, 0.5, T) == counts
    @test draw_num_events_per_segment(Xoshiro(2), observation_time, 0.5, T) != counts

    many = draw_num_events_per_segment(Xoshiro(3), second_to_year(20_000 * T), 0.75, T)
    @test length(many) == 20_000
    @test mean(many) ≈ 0.75 * T rtol = 0.02
    @test std(many) ≈ sqrt(0.75 * T) rtol = 0.02

    # A zero rate keeps every segment, each empty, and draws no other value.
    @test draw_num_events_per_segment(Xoshiro(1), observation_time, 0.0, T) == zeros(Int, 5)
    @test draw_num_events_per_segment(Xoshiro(1), observation_time, 0, T) == zeros(Int, 5)

    # Year conversions round off; the segment count is still exact.
    year_scale = draw_num_events_per_segment(
        Xoshiro(1),
        second_to_year(15_409 * 2048),
        1.0e-3,
        2048,
    )
    @test length(year_scale) == 15_409
    estimator = CrossCorrelationEstimator(
        Network([:H1, :L1]),
        _FREQUENCIES;
        num_segments = 777,
        segment_duration = 4.0,
    )
    @test length(draw_num_events_per_segment(
        Xoshiro(1),
        estimator.observation_time,
        0.5,
        4.0,
    )) ==
        777
    # One Julian year is not a whole number of 2048 s segments.
    @test_throws ArgumentError draw_num_events_per_segment(Xoshiro(1), 1.0, 1.0e-3, 2048)
    @test_throws ArgumentError draw_num_events_per_segment(
        Xoshiro(1),
        second_to_year(10.5 * T),
        0.5,
        T,
    )
    @test_throws ArgumentError draw_num_events_per_segment(
        Xoshiro(1),
        second_to_year(T / 2),
        0.5,
        T,
    )

    for bad in (0.0, -1.0, Inf, NaN)
        @test_throws ArgumentError draw_num_events_per_segment(Xoshiro(1), bad, 0.5, T)
        @test_throws ArgumentError draw_num_events_per_segment(
            Xoshiro(1),
            observation_time,
            0.5,
            bad,
        )
    end
    for bad in (-1.0, Inf, NaN)
        @test_throws ArgumentError draw_num_events_per_segment(
            Xoshiro(1),
            observation_time,
            bad,
            T,
        )
    end
end

@testset "splitting events into segment views" begin
    events = StructArray((; x = collect(1.0:5.0), label = collect(11:15)))
    segments = split_events_into_segments(events, [2, 0, 3])
    for counts in (UInt64[2, 0, 3], Int128[2, 0, 3], BigInt[2, 0, 3])
        @test split_events_into_segments(events, counts) == segments
    end
    @test length(segments) == 3
    @test all(segment -> propertynames(segment) == (:x, :label), segments)
    @test segments[1].x == [1.0, 2.0] && segments[1].label == [11, 12]
    @test isempty(segments[2])
    @test segments[3].x == [3.0, 4.0, 5.0] && segments[3].label == [13, 14, 15]
    # Views alias the flat events: nothing is copied.
    @test all(segment -> parent(segment.x) === events.x, segments)
    @test parentindices(segments[3].x) == (3:5,)
    events.x[4] = -4.0
    @test segments[3].x[2] == -4.0
    segments[1].label[1] = 0
    @test events.label[1] == 0

    whole = split_events_into_segments(events, Int[0, 5, 0])
    @test whole[2] == events && isempty(whole[1]) && isempty(whole[3])
    empty = split_events_into_segments(events[1:0], [0, 0])
    @test length(empty) == 2 && all(isempty, empty)
    @test isempty(split_events_into_segments(events[1:0], Int[]))

    # A plain vector of events splits the same way.
    rows = collect(events)
    @test split_events_into_segments(rows, [2, 0, 3]) ==
        split_events_into_segments(events, [2, 0, 3])

    @test_throws ArgumentError split_events_into_segments(events, [3, -1, 3])
    @test_throws DimensionMismatch split_events_into_segments(events, [2, 2])
    @test_throws DimensionMismatch split_events_into_segments(events, [2, 4])
    @test_throws DimensionMismatch split_events_into_segments(events[1:0], [1])
end

@testset "one event per segment: normalization against a serial calculation" begin
    network = Network([:H1, :L1, :V1])
    T = 4.0
    estimator = CrossCorrelationEstimator(
        network,
        _FREQUENCIES;
        num_segments = 3,
        segment_duration = T,
    )
    event = _event(; arrival_time = 1.3)
    segments = [_segment(event), _segment(), _segment()]
    measurement = project_background(Xoshiro(1), estimator, segments, TaylorF2())
    @test measurement isa CrossCorrelationMeasurement
    @test measurement.segment_counts == [1, 0, 0]
    @test frequencies(measurement) == collect(_FREQUENCIES)
    @test detector_pairs(measurement) == detector_pairs(network)

    # A lone event's arrival phase cancels from each pair power: incoherent = coherent.
    strains = _reference_strains(event, network, _FREQUENCIES)
    index = Dict(name => i for (i, name) in enumerate(network.names))
    for (row, (a, b)) in enumerate(detector_pairs(network))
        expected = 2 *
            NORMALIZED_ORF_SCALE .*
            _pair_power(strains, index[a], index[b]) ./
            (3 * T)
        @test measurement.cross_correlation_estimator[row, :] ≈ expected rtol = 1.0e-12
    end
    @test all(!iszero, measurement.cross_correlation_estimator)
    at_center = project_background(
        Xoshiro(1),
        estimator,
        [_segment(_event()), _segment(), _segment()],
        TaylorF2(),
    )
    @test at_center.cross_correlation_estimator ≈
        measurement.cross_correlation_estimator rtol = 1.0e-12

    # Doubling every distance quarters the power; segment order does not matter.
    far = [
        _segment(),
        _segment(_event(; luminosity_distance = 800.0, arrival_time = 1.3)),
        _segment(),
    ]
    @test project_background(
        Xoshiro(1),
        estimator,
        far,
        TaylorF2(),
    ).cross_correlation_estimator ≈
        measurement.cross_correlation_estimator ./ 4 rtol = 1.0e-12
end

@testset "two events interfere within a segment" begin
    network = Network([:H1, :L1])
    T = 4.0
    estimator = CrossCorrelationEstimator(
        network,
        _FREQUENCIES;
        num_segments = 2,
        segment_duration = T,
    )
    first_event = _event(; arrival_time = -0.7)
    second_event = _event(;
        mass_1 = 30.0,
        mass_2 = 22.0,
        luminosity_distance = 550.0,
        right_ascension = 2.1,
        declination = 0.5,
        polarization_angle = 1.1,
        arrival_time = 1.25,
    )
    segments = [_segment(first_event, second_event), _segment()]
    measurement = project_background(Xoshiro(1), estimator, segments, TaylorF2())
    @test measurement.segment_counts == [2, 0]
    allocating = project_background(Xoshiro(1), estimator, segments, _AllocatingTaylorF2())
    @test allocating.cross_correlation_estimator == measurement.cross_correlation_estimator

    first_strain = _reference_strains(first_event, network, _FREQUENCIES)
    second_strain = _reference_strains(second_event, network, _FREQUENCIES)
    incoherent = _pair_power(first_strain, 1, 2) .+ _pair_power(second_strain, 1, 2)
    coherent = _pair_power(first_strain .+ second_strain, 1, 2)
    r = 1 / sqrt(T * step(_FREQUENCIES))
    expected = 2 *
        NORMALIZED_ORF_SCALE .*
        ((1 - r) .* incoherent .+ r .* coherent) ./
        (2 * T)
    @test vec(measurement.cross_correlation_estimator) ≈ expected rtol = 1.0e-10
    # The cross term is material, and separate segments do not interfere.
    @test maximum(abs, coherent .- incoherent) > 1.0e-2 * maximum(abs, incoherent)
    apart = project_background(
        Xoshiro(1),
        estimator,
        [_segment(first_event), _segment(second_event)],
        TaylorF2(),
    )
    @test vec(apart.cross_correlation_estimator) ≈
        2 * NORMALIZED_ORF_SCALE .* incoherent ./ (2 * T) rtol = 1.0e-10
end

@testset "tidal projection replaces reused polarizations" begin
    network = Network([:H1, :L1, :V1])
    grid = 20.0:10.0:200.0
    generator = IMRPhenomXAS_NRTidalv3(; minimum_frequency = 30.0)
    buffer = fill(complex(NaN, NaN), length(grid), 2)
    strain = Matrix{ComplexF64}(undef, length(grid), length(network))
    for distance in (400.0, 650.0)
        event = _event(;
            mass_1 = 1.5,
            mass_2 = 1.2,
            luminosity_distance = distance,
            lambda_1 = 250.0,
            lambda_2 = 650.0,
        )
        GWBackground._project_event!(strain, buffer, event, generator, network, grid)
        @test buffer ==
            polarizations(grid, waveform_parameters(event, generator), generator)
    end
end

@testset "projection owns its output and keeps quiet RNGs untouched" begin
    network = Network([:H1, :L1])
    estimator = CrossCorrelationEstimator(
        network,
        _FREQUENCIES;
        num_segments = 3,
        segment_duration = 4.0,
    )
    events = StructArray(_segment(
        _event(),
        _event(; arrival_time = 0.5),
        _event(; arrival_time = -1.0),
    ))
    segments = split_events_into_segments(events, [1, 0, 2])
    rng = Xoshiro(9)
    before = copy(rng)
    quiet = project_background(rng, estimator, segments, TaylorF2())
    @test rng == before
    @test quiet.segment_counts == [1, 0, 2]
    again = project_background(Xoshiro(10), estimator, segments, TaylorF2())
    @test again.cross_correlation_estimator == quiet.cross_correlation_estimator
    @test again.cross_correlation_estimator !== quiet.cross_correlation_estimator
    @test again.segment_counts !== quiet.segment_counts
    quiet.cross_correlation_estimator .= 0
    quiet.segment_counts .= -1
    @test project_background(
        rng,
        estimator,
        segments,
        TaylorF2(),
    ).cross_correlation_estimator ==
        again.cross_correlation_estimator

    # Noisy projection draws one seed per segment and replays from an equal state.
    noisy = project_background(rng, estimator, segments, TaylorF2(); detector_noise = true)
    replay = project_background(
        copy(before),
        estimator,
        segments,
        TaylorF2();
        detector_noise = true,
    )
    @test noisy.cross_correlation_estimator == replay.cross_correlation_estimator
    @test noisy.cross_correlation_estimator != again.cross_correlation_estimator
    advanced = copy(before)
    foreach(_ -> rand(advanced, UInt64), 1:3)
    @test rng == advanced

    # Segments are borrowed views: changing the flat events changes the next projection.
    events.luminosity_distance .*= 2
    @test project_background(
        rng,
        estimator,
        segments,
        TaylorF2(),
    ).cross_correlation_estimator ≈
        again.cross_correlation_estimator ./ 4 rtol = 1.0e-12
end

@testset "projection input validation" begin
    network = Network([:L1, :H1])
    estimator = CrossCorrelationEstimator(
        network,
        _FREQUENCIES;
        num_segments = 2,
        segment_duration = 4.0,
    )
    segments = [_segment(_event()), _segment()]
    project(e, s; kwargs...) = project_background(Xoshiro(1), e, s, TaylorF2(); kwargs...)
    @test project(estimator, segments) isa CrossCorrelationMeasurement
    @test project(estimator, [_segment(), _segment()]).segment_counts == [0, 0]
    @test_throws DimensionMismatch project(estimator, segments[1:1])
    @test_throws DimensionMismatch project(estimator, [segments; segments])
    @test project(estimator, StructArray.(segments)).cross_correlation_estimator ==
        project(estimator, segments).cross_correlation_estimator
    @test_throws ArgumentError project(estimator, segments; outside = :inf)
    # Sky fields are required; other missing fields use Julia's normal lookup errors.
    # Worker failures propagate through threaded exception handling.
    without(key) = [Base.structdiff(_event(), NamedTuple{(key,)}((nothing,)))]
    unsky = without(:declination)
    @test _worker_exception(() -> project(estimator, [unsky, empty(unsky)])) isa
        ArgumentError
    untimed = without(:arrival_time)
    @test _worker_exception(() -> project(estimator, [untimed, empty(untimed)])) isa
        FieldError

    # Every band needs a positive whole number of segment Fourier modes.
    fractional = CrossCorrelationEstimator(
        network,
        _FREQUENCIES;
        num_segments = 2,
        segment_duration = 0.15,
    )
    @test_throws ArgumentError project(fractional, segments)
    vector_grid = CrossCorrelationEstimator(
        network,
        collect(_FREQUENCIES);
        num_segments = 2,
        segment_duration = 4.0,
    )
    @test project(vector_grid, segments).cross_correlation_estimator ≈
        project(estimator, segments).cross_correlation_estimator rtol = 1.0e-12
    ragged = vcat(
        estimator,
        CrossCorrelationEstimator(
            network,
            80.0:0.15:81.0;
            num_segments = 2,
            segment_duration = 4.0,
        ),
    )
    @test_throws ArgumentError project(ragged, segments)
end

@testset "empty segments contribute the expected detector noise" begin
    network = Network([:H1, :L1])
    num_segments, segment_duration = 20, 4.0
    estimator = CrossCorrelationEstimator(
        network,
        _FREQUENCIES;
        num_segments,
        segment_duration,
    )
    segments = split_events_into_segments(_segment(), zeros(Int, num_segments))
    rng = Xoshiro(195)
    quiet = project_background(rng, estimator, segments, TaylorF2())
    @test quiet.segment_counts == zeros(Int, num_segments)
    @test iszero(quiet.cross_correlation_estimator)

    trials = reduce(
        vcat,
        [
            project_background(
                rng,
                estimator,
                segments,
                TaylorF2();
                detector_noise = true,
            ).cross_correlation_estimator
            for _ in 1:1000
        ],
    )
    expected = cross_correlation_standard_deviation(estimator)
    @test all(abs.(mean(trials; dims = 1)) .< 0.12 .* expected)
    @test std(trials; dims = 1) ≈ expected rtol = 0.1 atol = 0
end

@testset "detector noise outside PSD coverage" begin
    network = Network([:H1, :L1])
    grid = range(1.0; step = 1.0, length = 12)
    estimator = CrossCorrelationEstimator(
        network,
        grid;
        num_segments = 2,
        segment_duration = 4.0,
    )
    segments = [_segment(), _segment()]
    # Quiet projection evaluates no PSD.
    @test iszero(
        project_background(
            Xoshiro(7),
            estimator,
            segments,
            TaylorF2(),
        ).cross_correlation_estimator,
    )
    rng = Xoshiro(7)
    @test_throws DomainError project_background(
        rng,
        estimator,
        segments,
        TaylorF2();
        detector_noise = true,
    )
    # Coverage is checked before any seed is drawn.
    @test rng == Xoshiro(7)
    spectrum = project_background(
        rng,
        estimator,
        segments,
        TaylorF2();
        detector_noise = true,
        outside = :zero,
    ).cross_correlation_estimator
    covered = [
        all(curve -> isfinite(psd(f, curve; outside = :inf)), network.psds)
        for f in grid
    ]
    @test any(covered) && !all(covered)
    @test all(iszero, spectrum[:, .!covered])
    @test all(!iszero, spectrum[:, covered])
end

@testset "bands and networks share one event realization" begin
    network = Network([:H1, :L1, :V1])
    kwargs = (; num_segments = 4, segment_duration = 4.0)
    pop = _cbc_population()
    counts = draw_num_events_per_segment(
        Xoshiro(5),
        second_to_year(16.0),
        total_merger_rate(pop[:redshift]),
        4.0,
    )
    timed = merge(pop, Population(; arrival_time = Uniform(-2.0, 2.0)))
    events = _with_distances(rand(Xoshiro(6), timed, sum(counts)))
    segments = split_events_into_segments(events, counts)
    @test sum(counts) > 0
    project(e; options...) = project_background(
        Xoshiro(7),
        e,
        segments,
        TaylorF2();
        options...,
    )

    whole = CrossCorrelationEstimator(network, 30.0:10.0:70.0; kwargs...)
    split = vcat(
        CrossCorrelationEstimator(network, 30.0:10.0:50.0; kwargs...),
        CrossCorrelationEstimator(network, 60.0:10.0:70.0; kwargs...),
    )
    a, b = project(whole), project(split)
    @test a.segment_counts == b.segment_counts == counts
    @test b.cross_correlation_estimator ≈ a.cross_correlation_estimator rtol = 1.0e-12
    @test frequencies(b) == frequencies(a)

    # Unequal widths: every band keeps the shared events and gets its own mode count.
    unequal = vcat(
        CrossCorrelationEstimator(network, 30.0:10.0:50.0; kwargs...),
        CrossCorrelationEstimator(network, 80.0:20.0:120.0; kwargs...),
    )
    c = project(unequal)
    d = project(CrossCorrelationEstimator(network, 80.0:20.0:120.0; kwargs...))
    @test size(c.cross_correlation_estimator) == (3, 6)
    @test c.cross_correlation_estimator[:, 1:3] ≈
        a.cross_correlation_estimator[:, 1:3] rtol = 1.0e-12
    @test c.cross_correlation_estimator[:, 4:6] ≈
        d.cross_correlation_estimator rtol = 1.0e-12

    # Quiet sub-networks equal separate projections of the same events.
    sub = Network([:H1, :V1])
    sub_estimator = vcat(
        CrossCorrelationEstimator(sub, 30.0:10.0:50.0; kwargs...),
        CrossCorrelationEstimator(sub, 80.0:20.0:120.0; kwargs...),
    )
    selected = select_network(c, sub)
    separate = project(sub_estimator)
    @test selected.cross_correlation_estimator ≈
        separate.cross_correlation_estimator rtol = 1.0e-12
    @test selected.segment_counts == separate.segment_counts
    @test selected.bands == separate.bands

    # A noisy union draw keeps its realized noise under selection, and the same events
    # are projected with detector noise on or off.
    noisy = project(unequal; detector_noise = true)
    @test noisy.segment_counts == c.segment_counts
    @test noisy.cross_correlation_estimator != c.cross_correlation_estimator
    noisy_selected = select_network(noisy, sub)
    @test noisy_selected.cross_correlation_estimator ==
        noisy.cross_correlation_estimator[[2], :]
    @test noisy_selected.cross_correlation_estimator != selected.cross_correlation_estimator
end

@testset "simulate_cbc_background_data matches the staged calls" begin
    network = Network([:H1, :L1])
    T = 4.0
    estimator = CrossCorrelationEstimator(
        network,
        _FREQUENCIES;
        num_segments = 6,
        segment_duration = T,
    )
    pop = _cbc_population()
    rate = total_merger_rate(pop[:redshift])
    @test 0.3 < rate < 0.7

    function staged(rng, timed; options...)
        counts = draw_num_events_per_segment(rng, estimator.observation_time, rate, T)
        events = _with_distances(rand(rng, timed, sum(counts)))
        segments = split_events_into_segments(events, counts)
        return project_background(rng, estimator, segments, TaylorF2(); options...), events
    end

    # Default arrival law: uniform over the segment, added after the population's entries.
    uniform = merge(pop, Population(; arrival_time = Uniform(-T / 2, T / 2)))
    for options in (
            (;),
            (; detector_noise = true),
            (; detector_noise = true, outside = :zero),
        )
        direct_rng, staged_rng = Xoshiro(21), Xoshiro(21)
        direct = simulate_cbc_background_data(
            direct_rng,
            estimator,
            pop,
            TaylorF2();
            options...,
        )
        expected, events = staged(staged_rng, uniform; options...)
        @test direct isa CrossCorrelationMeasurement
        @test direct.segment_counts == expected.segment_counts
        @test direct.cross_correlation_estimator == expected.cross_correlation_estimator
        @test direct_rng == staged_rng
        @test sum(direct.segment_counts) == length(events.arrival_time) > 0
        @test all(t -> -T / 2 <= t <= T / 2, events.arrival_time)
    end
    quiet = simulate_cbc_background_data(Xoshiro(21), estimator, pop, TaylorF2())
    noisy = simulate_cbc_background_data(
        Xoshiro(21),
        estimator,
        pop,
        TaylorF2();
        detector_noise = true,
    )
    @test noisy.segment_counts == quiet.segment_counts
    @test noisy.cross_correlation_estimator != quiet.cross_correlation_estimator

    # A supplied arrival law is used unchanged.
    early = merge(pop, Population(; arrival_time = Uniform(-T / 2, -T / 4)))
    direct = simulate_cbc_background_data(Xoshiro(22), estimator, early, TaylorF2())
    expected, events = staged(Xoshiro(22), early)
    @test direct.cross_correlation_estimator == expected.cross_correlation_estimator
    @test all(t -> -T / 2 <= t <= -T / 4, events.arrival_time)
    @test direct.cross_correlation_estimator !=
        simulate_cbc_background_data(
            Xoshiro(22),
            estimator,
            pop,
            TaylorF2(),
        ).cross_correlation_estimator

    # Counts follow the derived exposure and the population rate.
    long = CrossCorrelationEstimator(
        network,
        _FREQUENCIES;
        num_segments = 400,
        segment_duration = T,
    )
    many = simulate_cbc_background_data(Xoshiro(23), long, pop, TaylorF2())
    @test many.segment_counts ==
        draw_num_events_per_segment(Xoshiro(23), long.observation_time, rate, T)
    @test mean(many.segment_counts) ≈ rate * T rtol = 0.1

    # A zero rate gives a full observation of empty segments.
    silent = _cbc_population(; R₀ = 0.0)
    none = simulate_cbc_background_data(Xoshiro(24), estimator, silent, TaylorF2())
    @test none.segment_counts == zeros(Int, estimator.num_segments)
    @test iszero(none.cross_correlation_estimator)
    noise_only = simulate_cbc_background_data(
        Xoshiro(24),
        estimator,
        silent,
        TaylorF2();
        detector_noise = true,
    )
    @test all(!iszero, noise_only.cross_correlation_estimator)

    # Options are forwarded to the projection.
    @test_throws ArgumentError simulate_cbc_background_data(
        Xoshiro(1),
        estimator,
        pop,
        TaylorF2();
        outside = :inf,
    )
    @test_throws FieldError simulate_cbc_background_data(
        Xoshiro(1),
        estimator,
        pop[(:source_frame_mass,)],
        TaylorF2(),
    )
end

@testset "simulated distances follow the propagation parameters" begin
    estimator = CrossCorrelationEstimator(
        Network([:H1, :L1]),
        _FREQUENCIES;
        num_segments = 2,
        segment_duration = 4.0,
    )
    for propagation in ((; Ξ₀ = 1.2, Ξₙ = 2.0), (; xi_n = 2.0), (; xi_0 = 1.2))
        pop = _cbc_population(; propagation)
        @test_throws ArgumentError simulate_cbc_background_data(
            Xoshiro(1),
            estimator,
            pop,
            TaylorF2(),
        )
    end
    redshifts = RedshiftDistribution(
        MadauDickinson();
        params = (;
            H₀ = 67.66,
            Ωₘ = 0.3096,
            γ = 2.35,
            κ = 4.4,
            z_peak = 2.14,
            xi_0 = 1.2,
            xi_n = 2.0,
        ),
    )
    events = with_luminosity_distance(StructArray((; redshift = [1.0])), redshifts)
    electromagnetic = luminosity_distance(FlatLCDM(67.66, 0.3096), 1.0)
    @test only(events.luminosity_distance) ≈ 1.15 * electromagnetic rtol = 1.0e-12

    # A distance that is already there is rejected rather than overwritten.
    @test_throws ArgumentError with_luminosity_distance(events, redshifts)
    pop = merge(_cbc_population(), Population(; luminosity_distance = Uniform(1.0, 2.0)))
    @test_throws ArgumentError simulate_cbc_background_data(
        Xoshiro(1),
        estimator,
        pop,
        TaylorF2(),
    )
end

# Seeded fixture: about 280 events over 150 segments of 4 s on three detectors, drawn in
# segment order as a downstream cache would store them.
const _FIXTURE_DETECTORS = [:H1, :L1, :V1]

function _fixture_estimator(; num_segments = 150, segment_duration = 4.0)
    return CrossCorrelationEstimator(
        Network(_FIXTURE_DETECTORS),
        _FREQUENCIES;
        num_segments,
        segment_duration,
    )
end

function _fixture_draw(rng, estimator)
    T = estimator.segment_duration
    pop = _cbc_population()
    counts = draw_num_events_per_segment(
        rng,
        estimator.observation_time,
        total_merger_rate(pop[:redshift]),
        T,
    )
    timed = merge(pop, Population(; arrival_time = Uniform(-T / 2, T / 2)))
    events = _with_distances(rand(rng, timed, sum(counts)))
    return counts, events
end

@testset "cached counts and event columns replay the noisy measurement" begin
    estimator = _fixture_estimator()
    T = estimator.segment_duration
    rng = Xoshiro(31)
    counts, events = _fixture_draw(rng, estimator)
    projection_state = copy(rng)
    noisy = project_background(
        rng,
        estimator,
        split_events_into_segments(events, counts),
        TaylorF2();
        detector_noise = true,
    )

    mktempdir() do dir
        path = joinpath(dir, "draw.jld2")
        JLD2.jldsave(path; counts, events, segment_duration = T)
        cached = JLD2.load(path)
        @test cached["counts"] == counts
        @test cached["events"] == events
        @test cached["events"] isa StructArray
        @test propertynames(cached["events"]) == propertynames(events)
        @test cached["segment_duration"] == T
        segments = split_events_into_segments(cached["events"], cached["counts"])
        @test all(segments) do segment
            all(column -> column isa SubArray, StructArrays.components(segment))
        end
        replay = project_background(
            copy(projection_state),
            estimator,
            segments,
            TaylorF2();
            detector_noise = true,
        )
        @test replay.segment_counts == counts
        @test replay.cross_correlation_estimator == noisy.cross_correlation_estimator
        # Another projection seed draws other noise on the same events.
        other = project_background(
            Xoshiro(32),
            estimator,
            segments,
            TaylorF2();
            detector_noise = true,
        )
        @test other.segment_counts == counts
        @test other.cross_correlation_estimator != noisy.cross_correlation_estimator
    end
end

@testset "projection agrees across thread counts" begin
    estimator = _fixture_estimator()
    counts, events = _fixture_draw(Xoshiro(33), estimator)
    seed = 34
    script = joinpath((@__DIR__), "simulation_thread_fixture.jl")
    mktempdir() do dir
        input = joinpath(dir, "fixture.jld2")
        JLD2.jldsave(
            input;
            counts,
            events,
            segment_duration = estimator.segment_duration,
            detectors = _FIXTURE_DETECTORS,
            frequencies = collect(_FREQUENCIES),
            seed,
        )
        outputs = map((1, 4)) do threads
            output = joinpath(dir, "threads_$threads.jld2")
            command = `$(Base.julia_cmd()) --project=$(Base.active_project()) --threads=$threads $script $input $output`
            run(command)
            return JLD2.load(output)
        end
        one, four = outputs
        @test one["nthreads"] == 1
        @test four["nthreads"] == 4
        segments = split_events_into_segments(events, counts)
        quiet = project_background(Xoshiro(seed), estimator, segments, TaylorF2())
        noisy = project_background(
            Xoshiro(seed),
            estimator,
            segments,
            TaylorF2();
            detector_noise = true,
        )
        @test noisy.cross_correlation_estimator != quiet.cross_correlation_estimator
        for result in outputs
            @test result["segment_counts"] == counts
            @test result["quiet"] ≈ quiet.cross_correlation_estimator rtol = 1.0e-12
            @test result["noisy"] ≈ noisy.cross_correlation_estimator rtol = 1.0e-12
        end
        @test one["quiet"] ≈ four["quiet"] rtol = 1.0e-12
        @test one["noisy"] ≈ four["noisy"] rtol = 1.0e-12
    end
end

@testset "projection supports nested threaded callers" begin
    estimator = _fixture_estimator(; num_segments = 8)
    counts, events = _fixture_draw(Xoshiro(37), estimator)
    segments = split_events_into_segments(events, counts)
    expected = project_background(
        Xoshiro(38),
        estimator,
        segments,
        TaylorF2();
        detector_noise = true,
    )
    outputs = Vector{CrossCorrelationMeasurement}(undef, 2)
    Threads.@threads for i in eachindex(outputs)
        outputs[i] = project_background(
            Xoshiro(38),
            estimator,
            segments,
            TaylorF2();
            detector_noise = true,
        )
    end
    for output in outputs
        @test output.segment_counts == counts
        @test output.cross_correlation_estimator ≈
            expected.cross_correlation_estimator rtol = 1.0e-12
    end
end

@testset "projection allocation does not grow with the number of segments" begin
    network = Network([:H1, :L1, :V1])
    grid = range(30.0; step = 10.0, length = 1024)
    function allocated(num_segments)
        estimator = CrossCorrelationEstimator(
            network,
            grid;
            num_segments,
            segment_duration = 4.0,
        )
        segments = fill(_segment(), num_segments)
        project_background(Xoshiro(1), estimator, segments, TaylorF2())
        GC.gc()
        return @allocated project_background(Xoshiro(1), estimator, segments, TaylorF2())
    end
    small = allocated(500)
    large = allocated(1000)
    @test large < 1.5 * small
end

@testset "fixed spectra on composed bands" begin
    network = Network([:H1, :L1])
    spectrum = fill(1.0e-47, 6)
    long = (; num_segments = 50, segment_duration = 100.0)
    fixed = vcat(
        CrossCorrelationEstimator(Network([:H1, :L1]), 30.0:10.0:50.0; long...),
        CrossCorrelationEstimator(Network([:H1, :L1]), 80.0:20.0:120.0; long...),
    )
    quiet = rand(Xoshiro(1), simulation(fixed, FixedSpectrumInjection(spectrum)))
    overlap = overlap_reduction_function(
        network[:H1].detector,
        network[:L1].detector,
        frequencies(fixed),
    )
    @test vec(quiet.cross_correlation_estimator) ≈ overlap .* spectrum
    @test_throws DimensionMismatch simulation(fixed, FixedSpectrumInjection(spectrum[1:5]))
    noisy = simulation(fixed, FixedSpectrumInjection(spectrum); detector_noise = true)
    rng = Xoshiro(3)
    trials = reduce(vcat, [rand(rng, noisy).cross_correlation_estimator for _ in 1:2000])
    sigma = cross_correlation_standard_deviation(fixed)
    @test std(trials; dims = 1) ≈ sigma rtol = 0.1 atol = 0
    @test sigma[:, 4:6] ≈
        cross_correlation_standard_deviation(
            Network([:H1, :L1]),
            80.0:20.0:120.0;
            observation_time = second_to_year(5000.0),
        )
end

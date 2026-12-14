using FrequencyDomainWaveforms: TaylorF2
using GWBackground:
    GWBackground,
    CrossCorrelationMeasurement,
    Detector,
    Network,
    overlap_reduction_function,
    cross_correlation_standard_deviation,
    project_background,
    psd,
    simulate_cross_correlation
using GWDistributions: second_to_year
using HDF5: HDF5, attrs, h5open
using Random: Xoshiro
using Statistics: mean, std
using Test

const _FREQUENCIES = range(30.0; step = 10.0, length = 4)

function _event()
    return (;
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
    )
end

@testset "project_background is deterministic" begin
    detectors = Network([:H1, :L1])
    events = (_event(),)
    first = project_background(
        events, TaylorF2(), detectors, _FREQUENCIES; observation_time = second_to_year(1000.0)
    )
    second = project_background(
        events, TaylorF2(), detectors, _FREQUENCIES; observation_time = second_to_year(1000.0)
    )
    half = project_background(
        events, TaylorF2(), detectors, _FREQUENCIES; observation_time = second_to_year(500.0)
    )
    empty = project_background(
        (), TaylorF2(), detectors, _FREQUENCIES; observation_time = second_to_year(1000.0)
    )
    @test first isa CrossCorrelationMeasurement
    @test first.cross_correlation_estimator == second.cross_correlation_estimator
    @test first.segment_counts == [1]
    @test half.cross_correlation_estimator ≈ 2 .* first.cross_correlation_estimator
    @test all(isfinite, first.cross_correlation_estimator)
    @test empty.cross_correlation_estimator == zeros(1, length(_FREQUENCIES))
    @test empty.segment_counts == [0]
end

@testset "noise-free simulation sits on the overlap times the spectrum" begin
    detectors = Network([:H1, :L1, :V1])
    frequencies = range(25.0; step = 25.0, length = 3)
    spectrum = [1.0e-48, 4.0e-49, 1.0e-49]
    quiet = simulate_cross_correlation(
        Xoshiro(1), spectrum, detectors, frequencies;
        observation_time = 1.0, simulate_detector_noise = false
    )
    other = simulate_cross_correlation(
        Xoshiro(2), spectrum, detectors, frequencies;
        observation_time = 1.0, simulate_detector_noise = false
    )
    @test quiet isa CrossCorrelationMeasurement
    @test quiet.cross_correlation_estimator == other.cross_correlation_estimator
    for (index, (first, second)) in enumerate(((:H1, :L1), (:H1, :V1), (:L1, :V1)))
        overlap = overlap_reduction_function(
            detectors[first].detector, detectors[second].detector, frequencies
        )
        @test all(!=(1.0), overlap)
        @test quiet.cross_correlation_estimator[index, :] ≈ overlap .* spectrum
    end
    default_rng_draw = simulate_cross_correlation(
        spectrum, detectors, frequencies; observation_time = 1.0
    )
    @test default_rng_draw.cross_correlation_estimator ≈ quiet.cross_correlation_estimator
    noisy = simulate_cross_correlation(
        Xoshiro(1), spectrum, detectors, frequencies;
        observation_time = 1.0, simulate_detector_noise = true
    )
    again = simulate_cross_correlation(
        Xoshiro(1), spectrum, detectors, frequencies;
        observation_time = 1.0, simulate_detector_noise = true
    )
    @test noisy.cross_correlation_estimator == again.cross_correlation_estimator
    @test noisy.cross_correlation_estimator != quiet.cross_correlation_estimator
end

@testset "zero-overlap bin preservation in CrossCorrelationMeasurement" begin
    psd_curve = Network([:H1])[:H1].psd
    d1 = Detector(;
        latitude = 0.6, longitude = 1.1, elevation = 20.0,
        xarm_azimuth = 0.2, yarm_azimuth = 0.2 + π / 2, arm_lengths = (4000.0, 4000.0),
    )
    d2 = Detector(;
        latitude = 0.6, longitude = 1.1, elevation = 20.0,
        xarm_azimuth = 0.2 + π / 4, yarm_azimuth = 0.2 + 3π / 4, arm_lengths = (4000.0, 4000.0),
    )
    orthogonal = Network([:A, :B], [d1, d2], [psd_curve, psd_curve])
    frequencies = range(25.0; step = 25.0, length = 3)
    spectrum = [1.0e-48, 4.0e-49, 1.0e-49]
    quiet = simulate_cross_correlation(
        Xoshiro(1), spectrum, orthogonal, frequencies;
        observation_time = 1.0, simulate_detector_noise = false
    )
    @test all(isfinite, quiet.cross_correlation_estimator)
    @test isapprox(quiet.cross_correlation_estimator, zeros(1, 3); atol = 1.0e-60)
    noisy = simulate_cross_correlation(
        Xoshiro(1), spectrum, orthogonal, frequencies;
        observation_time = 1.0, simulate_detector_noise = true
    )
    @test all(isfinite, noisy.cross_correlation_estimator)
    @test all(!iszero, noisy.cross_correlation_estimator)
end

@testset "background HDF5 round trip" begin
    @test Base.get_extension(GWBackground, :GWBackgroundHDF5Ext) !== nothing
    @test which(write, (String, CrossCorrelationMeasurement)).module === GWBackground
    @test which(read, (String, Type{CrossCorrelationMeasurement})).module === GWBackground
    measurement = CrossCorrelationMeasurement(
        [10.0, 20.0, 30.0], [1.0 2.0 3.0; 4.0 5.0 6.0], [2, 0, 5]
    )
    path = tempname() * ".h5"
    @test write(path, measurement) == path
    recovered = read(path, CrossCorrelationMeasurement)
    @test recovered.frequencies == measurement.frequencies
    @test recovered.cross_correlation_estimator == measurement.cross_correlation_estimator
    @test recovered.segment_counts == measurement.segment_counts
    h5open(path, "r") do file
        @test attrs(file)["format_version"] == GWBackground.BACKGROUND_FORMAT_VERSION
        # HDF5.jl reverses the C layout, so the file's (pairs, frequencies) is (nfreq, npair) here.
        @test size(file["pair_spectral_density"]) == (3, 2)
    end

    h5open(path, "r+") do file
        attrs(file)["format_version"] = GWBackground.BACKGROUND_FORMAT_VERSION + 1
    end
    @test_throws ArgumentError read(path, CrossCorrelationMeasurement)

    write(path, measurement)
    h5open(path, "r+") do file
        HDF5.delete_attribute(file, "format_version")
    end
    @test_throws ArgumentError read(path, CrossCorrelationMeasurement)

    write(path, measurement)
    h5open(path, "r+") do file
        HDF5.delete_object(file, "segment_counts")
    end
    @test_throws ArgumentError read(path, CrossCorrelationMeasurement)
    rm(path)
end

@testset "missing source columns are errors, not defaults" begin
    using GWBackground: waveform_parameters
    source = (mass_1 = 30.0, mass_2 = 25.0, luminosity_distance = 500.0)
    generator = TaylorF2()
    @test waveform_parameters(source, generator).theta_jn == 0.0
    @test waveform_parameters(merge(source, (inclination = 0.7,)), generator).theta_jn ==
        0.7
    @test_throws ArgumentError GWBackground._event_sky(source)
end

@testset "segmented event-pool simulation" begin
    network = Network([:L1, :H1])
    frequencies = _FREQUENCIES
    event = _event()
    pool = map(value -> fill(value, 32), event)
    segment_duration = 4.0
    num_segments = 4
    observer_rate_hz = 0.5
    draw(seed; noise = false) = simulate_cross_correlation(
        Xoshiro(seed), pool, TaylorF2(), network, frequencies;
        observer_rate_hz, num_segments, segment_duration,
        simulate_detector_noise = noise
    )

    first = draw(42)
    @test first isa CrossCorrelationMeasurement
    @test sum(first.segment_counts) > 0
    @test maximum(first.segment_counts) > 1
    @test first.segment_counts == draw(42; noise = true).segment_counts
    @test first.cross_correlation_estimator == draw(42).cross_correlation_estimator
    @test first.frequencies == collect(frequencies)

    many = simulate_cross_correlation(
        Xoshiro(42), map(value -> fill(value, 4096), event), TaylorF2(), network, frequencies;
        observer_rate_hz, num_segments = 1000, segment_duration
    )
    @test mean(many.segment_counts) ≈ observer_rate_hz * segment_duration rtol = 0.1

    # Every row describes the same merger, so only within-segment interference
    # can make this draw differ from the sum of its realized individual powers.
    projected = project_background(
        fill(event, sum(first.segment_counts)), TaylorF2(), network, frequencies;
        observation_time = second_to_year(num_segments * segment_duration)
    )
    @test maximum(abs, first.cross_correlation_estimator - projected.cross_correlation_estimator) >
        1.0e-3 * maximum(abs, projected.cross_correlation_estimator)

    @test_throws ArgumentError simulate_cross_correlation(
        Xoshiro(42), map(value -> [value], event), TaylorF2(), network, frequencies;
        observer_rate_hz, num_segments, segment_duration
    )
    @test_throws ArgumentError simulate_cross_correlation(
        Xoshiro(42), pool, TaylorF2(), network, frequencies;
        observer_rate_hz, num_segments, segment_duration = 0.15
    )

    # With at most one event per segment the common arrival phase cancels from
    # each pair power, even though the waveform moves within the segment.
    single = simulate_cross_correlation(
        Xoshiro(1), pool, TaylorF2(), network, frequencies;
        observer_rate_hz = 0.25, num_segments = 1, segment_duration
    )
    @test single.segment_counts == [1]
    expected = project_background(
        (event,), TaylorF2(), network, frequencies;
        observation_time = second_to_year(segment_duration)
    )
    @test single.cross_correlation_estimator ≈ expected.cross_correlation_estimator rtol = 1.0e-12 atol = 0
end

@testset "empty segments contribute the expected detector noise" begin
    network = Network([:H1, :L1])
    frequencies = _FREQUENCIES
    num_segments, segment_duration = 20, 4.0
    rng = Xoshiro(195)
    draw(noise) = simulate_cross_correlation(
        rng, (;), TaylorF2(), network, frequencies;
        observer_rate_hz = 0.0, num_segments, segment_duration,
        simulate_detector_noise = noise
    )
    quiet = draw(false)
    @test quiet.segment_counts == zeros(Int, num_segments)
    @test iszero(quiet.cross_correlation_estimator)

    trials = reduce(vcat, [draw(true).cross_correlation_estimator for _ in 1:1000])
    expected = cross_correlation_standard_deviation(
        network, frequencies; observation_time = second_to_year(num_segments * segment_duration)
    )
    @test all(abs.(mean(trials; dims = 1)) .< 0.12 .* expected)
    @test std(trials; dims = 1) ≈ expected rtol = 0.1 atol = 0
end

@testset "detector noise outside PSD coverage" begin
    network = Network([:H1, :L1])
    frequencies = range(1.0; step = 1.0, length = 12)
    draw(; kwargs...) = simulate_cross_correlation(
        Xoshiro(7), (;), TaylorF2(), network, frequencies;
        observer_rate_hz = 0.0, num_segments = 2, segment_duration = 4.0,
        simulate_detector_noise = true, kwargs...
    )
    @test_throws DomainError draw()
    spectrum = draw(; outside = :zero).cross_correlation_estimator
    covered = [all(curve -> isfinite(psd(f, curve; outside = :inf)), network.psds) for f in frequencies]
    @test any(covered) && !all(covered)
    @test all(iszero, spectrum[:, .!covered])
    @test all(!iszero, spectrum[:, covered])
    @test_throws ArgumentError draw(; outside = :inf)
end

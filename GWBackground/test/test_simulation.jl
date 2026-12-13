using FrequencyDomainWaveforms: TaylorF2
using GWBackground:
    GWBackground,
    BackgroundDraw,
    Network,
    overlap_reduction_function,
    pair_cross_power_std,
    project_background,
    psd,
    simulate_background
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
    @test first.pair_spectral_density == second.pair_spectral_density
    @test first.segment_counts == [1]
    @test half.pair_spectral_density ≈ 2 .* first.pair_spectral_density
    @test all(isfinite, first.pair_spectral_density)
    @test empty.pair_spectral_density == zeros(1, length(_FREQUENCIES))
    @test empty.segment_counts == [0]
end

@testset "noise-free simulation sits on the overlap times the spectrum" begin
    detectors = Network([:H1, :L1, :V1])
    frequencies = range(25.0; step = 25.0, length = 3)
    spectrum = [1.0e-48, 4.0e-49, 1.0e-49]
    quiet = simulate_background(
        Xoshiro(1), spectrum, detectors, frequencies;
        observation_time = 1.0, simulate_detector_noise = false
    )
    other = simulate_background(
        Xoshiro(2), spectrum, detectors, frequencies;
        observation_time = 1.0, simulate_detector_noise = false
    )
    @test quiet.pair_spectral_density == other.pair_spectral_density
    for (index, (first, second)) in enumerate(((:H1, :L1), (:H1, :V1), (:L1, :V1)))
        overlap = overlap_reduction_function(
            detectors[first].detector, detectors[second].detector, frequencies
        )
        @test quiet.pair_spectral_density[index, :] ≈ overlap .* spectrum
    end
    default_rng_draw = simulate_background(
        spectrum, detectors, frequencies; observation_time = 1.0
    )
    @test default_rng_draw.pair_spectral_density ≈ quiet.pair_spectral_density
    noisy = simulate_background(
        Xoshiro(1), spectrum, detectors, frequencies;
        observation_time = 1.0, simulate_detector_noise = true
    )
    again = simulate_background(
        Xoshiro(1), spectrum, detectors, frequencies;
        observation_time = 1.0, simulate_detector_noise = true
    )
    @test noisy.pair_spectral_density == again.pair_spectral_density
    @test noisy.pair_spectral_density != quiet.pair_spectral_density
end

@testset "background HDF5 round trip" begin
    @test Base.get_extension(GWBackground, :GWBackgroundHDF5Ext) !== nothing
    @test which(write, (String, BackgroundDraw)).module === GWBackground
    @test which(read, (String, Type{BackgroundDraw})).module === GWBackground
    draw = BackgroundDraw([10.0, 20.0, 30.0], [1.0 2.0 3.0; 4.0 5.0 6.0], [2, 0, 5])
    path = tempname() * ".h5"
    @test write(path, draw) == path
    recovered = read(path, BackgroundDraw)
    @test recovered.frequencies == draw.frequencies
    @test recovered.pair_spectral_density == draw.pair_spectral_density
    @test recovered.segment_counts == draw.segment_counts
    h5open(path, "r") do file
        @test attrs(file)["format_version"] == GWBackground.BACKGROUND_FORMAT_VERSION
        # HDF5.jl reverses the C layout, so the file's (pairs, frequencies) is (nfreq, npair) here.
        @test size(file["pair_spectral_density"]) == (3, 2)
    end

    h5open(path, "r+") do file
        attrs(file)["format_version"] = GWBackground.BACKGROUND_FORMAT_VERSION + 1
    end
    @test_throws ArgumentError read(path, BackgroundDraw)

    write(path, draw)
    h5open(path, "r+") do file
        HDF5.delete_attribute(file, "format_version")
    end
    @test_throws ArgumentError read(path, BackgroundDraw)

    write(path, draw)
    h5open(path, "r+") do file
        HDF5.delete_object(file, "segment_counts")
    end
    @test_throws ArgumentError read(path, BackgroundDraw)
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
    draw(seed; noise = false) = simulate_background(
        Xoshiro(seed), pool, TaylorF2(), network, frequencies;
        observer_rate_hz, num_segments, segment_duration,
        simulate_detector_noise = noise
    )

    first = draw(42)
    @test sum(first.segment_counts) > 0
    @test maximum(first.segment_counts) > 1
    @test first.segment_counts == draw(42; noise = true).segment_counts
    @test first.pair_spectral_density == draw(42).pair_spectral_density
    @test first.frequencies == collect(frequencies)

    many = simulate_background(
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
    @test maximum(abs, first.pair_spectral_density - projected.pair_spectral_density) >
        1.0e-3 * maximum(abs, projected.pair_spectral_density)

    @test_throws ArgumentError simulate_background(
        Xoshiro(42), map(value -> [value], event), TaylorF2(), network, frequencies;
        observer_rate_hz, num_segments, segment_duration
    )
    @test_throws ArgumentError simulate_background(
        Xoshiro(42), pool, TaylorF2(), network, frequencies;
        observer_rate_hz, num_segments, segment_duration = 0.15
    )

    # With at most one event per segment the common arrival phase cancels from
    # each pair power, even though the waveform moves within the segment.
    single = simulate_background(
        Xoshiro(1), pool, TaylorF2(), network, frequencies;
        observer_rate_hz = 0.25, num_segments = 1, segment_duration
    )
    @test single.segment_counts == [1]
    expected = project_background(
        (event,), TaylorF2(), network, frequencies;
        observation_time = second_to_year(segment_duration)
    )
    @test single.pair_spectral_density ≈ expected.pair_spectral_density rtol = 1.0e-12 atol = 0
end

@testset "empty segments contribute the expected detector noise" begin
    network = Network([:H1, :L1])
    frequencies = _FREQUENCIES
    num_segments, segment_duration = 20, 4.0
    rng = Xoshiro(195)
    draw(noise) = simulate_background(
        rng, (;), TaylorF2(), network, frequencies;
        observer_rate_hz = 0.0, num_segments, segment_duration,
        simulate_detector_noise = noise
    )
    quiet = draw(false)
    @test quiet.segment_counts == zeros(Int, num_segments)
    @test iszero(quiet.pair_spectral_density)

    trials = reduce(vcat, [draw(true).pair_spectral_density for _ in 1:1000])
    expected = pair_cross_power_std(
        network, frequencies; observation_time = second_to_year(num_segments * segment_duration)
    )
    @test all(abs.(mean(trials; dims = 1)) .< 0.12 .* expected)
    @test std(trials; dims = 1) ≈ expected rtol = 0.1 atol = 0
end

@testset "detector noise outside PSD coverage" begin
    network = Network([:H1, :L1])
    frequencies = range(1.0; step = 1.0, length = 12)
    draw(; kwargs...) = simulate_background(
        Xoshiro(7), (;), TaylorF2(), network, frequencies;
        observer_rate_hz = 0.0, num_segments = 2, segment_duration = 4.0,
        simulate_detector_noise = true, kwargs...
    )
    @test_throws DomainError draw()
    spectrum = draw(; outside = :zero).pair_spectral_density
    covered = [all(curve -> isfinite(psd(f, curve; outside = :inf)), network.psds) for f in frequencies]
    @test any(covered) && !all(covered)
    @test all(iszero, spectrum[:, .!covered])
    @test all(!iszero, spectrum[:, covered])
    @test_throws ArgumentError draw(; outside = :inf)
end

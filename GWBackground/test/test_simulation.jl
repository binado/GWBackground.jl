using FrequencyDomainWaveforms: TaylorF2
using GWBackground:
    GWBackground,
    detector_pairs,
    frequencies,
    select_network,
    CrossCorrelationMeasurement,
    Detector,
    Network,
    overlap_reduction_function,
    cross_correlation_standard_deviation,
    project_background,
    psd,
    CrossCorrelationEstimator,
    CBCBackgroundInjection,
    FixedSpectrumInjection,
    simulation
using GWDistributions: second_to_year, year_to_second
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
            detectors[first].detector, detectors[second].detector, frequencies
        )
        @test all(!=(1.0), overlap)
        @test quiet.cross_correlation_estimator[index, :] ≈ overlap .* spectrum
    end
    default_rng_draw = rand(experiment)
    @test default_rng_draw.cross_correlation_estimator ≈ quiet.cross_correlation_estimator
    noisy_experiment = simulation(estimator, FixedSpectrumInjection(spectrum); detector_noise = true)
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
    estimator = CrossCorrelationEstimator(network, frequencies; num_segments = 50, segment_duration = 100.0)
    experiment = simulation(estimator, FixedSpectrumInjection(spectrum); detector_noise = true)
    rng = Xoshiro(11)
    trials = reduce(vcat, [rand(rng, experiment).cross_correlation_estimator for _ in 1:2000])
    sigma = cross_correlation_standard_deviation(estimator)
    @test std(trials; dims = 1) ≈ sigma rtol = 0.1 atol = 0
    @test sigma ≈ cross_correlation_standard_deviation(
        network, frequencies; observation_time = second_to_year(5000.0)
    )
end

@testset "fixed counts are metadata following the estimator segmentation" begin
    network = Network([:H1, :L1])
    frequencies = range(30.0; step = 10.0, length = 4)
    spectrum = fill(1.0e-47, length(frequencies))
    few = CrossCorrelationEstimator(network, frequencies; num_segments = 2, segment_duration = 50.0)
    many = CrossCorrelationEstimator(network, frequencies; num_segments = 400, segment_duration = 50.0)
    sparse = rand(Xoshiro(3), simulation(few, FixedSpectrumInjection(spectrum)))
    dense = rand(Xoshiro(3), simulation(many, FixedSpectrumInjection(spectrum); expected_count = 7.0))
    @test length(sparse.segment_counts) == 2
    @test length(dense.segment_counts) == 400
    @test mean(dense.segment_counts) ≈ 7.0 rtol = 0.1
    @test dense.cross_correlation_estimator == sparse.cross_correlation_estimator
    none = rand(Xoshiro(3), simulation(many, FixedSpectrumInjection(spectrum); expected_count = 0))
    @test iszero(none.segment_counts)
    @test none.cross_correlation_estimator == sparse.cross_correlation_estimator
end

@testset "fixed simulation binding and borrowed spectrum" begin
    network = Network([:H1, :L1])
    frequencies = [20.0, 30.0, 40.0]
    estimator = CrossCorrelationEstimator(network, frequencies; num_segments = 1, segment_duration = 4.0)
    spectrum = [1.0e-48, 4.0e-49, 1.0e-49]
    @test_throws DimensionMismatch simulation(estimator, FixedSpectrumInjection(spectrum[1:2]))
    @test_throws ArgumentError simulation(estimator, FixedSpectrumInjection(spectrum); expected_count = -1.0)
    # Fixed spectra accept any grid; Fourier-mode constraints are CBC-only.
    @test rand(simulation(estimator, FixedSpectrumInjection(spectrum))) isa CrossCorrelationMeasurement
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
    estimator = CrossCorrelationEstimator(orthogonal, frequencies; _ONE_YEAR...)
    quiet = rand(Xoshiro(1), simulation(estimator, FixedSpectrumInjection(spectrum)))
    @test all(isfinite, quiet.cross_correlation_estimator)
    @test isapprox(quiet.cross_correlation_estimator, zeros(1, 3); atol = 1.0e-60)
    noisy = rand(
        Xoshiro(1), simulation(estimator, FixedSpectrumInjection(spectrum); detector_noise = true)
    )
    @test all(isfinite, noisy.cross_correlation_estimator)
    @test all(!iszero, noisy.cross_correlation_estimator)
end

@testset "background HDF5 round trip" begin
    @test Base.get_extension(GWBackground, :GWBackgroundHDF5Ext) !== nothing
    @test which(write, (String, CrossCorrelationMeasurement)).module === GWBackground
    @test which(read, (String, Type{CrossCorrelationMeasurement})).module === GWBackground
    network = Network([:H1, :L1, :V1])
    kwargs = (; num_segments = 3, segment_duration = 10.0)
    estimator = vcat(
        CrossCorrelationEstimator(network, [10.0, 20.0, 30.0]; kwargs...),
        CrossCorrelationEstimator(network, 60.0:20.0:80.0; kwargs...)
    )
    X = [1.0e-3 * pair + 1.0e-5 * bin for pair in 1:3, bin in 1:5]
    measurement = CrossCorrelationMeasurement(estimator, X, [2, 0, 5])
    path = tempname() * ".h5"
    @test write(path, measurement) == path
    recovered = read(path, CrossCorrelationMeasurement)
    @test recovered.bands == measurement.bands
    @test detector_pairs(recovered) == detector_pairs(measurement)
    @test GWBackground.frequencies(recovered) == GWBackground.frequencies(measurement)
    @test recovered.cross_correlation_estimator == measurement.cross_correlation_estimator
    @test recovered.segment_counts == measurement.segment_counts
    h5open(path, "r") do file
        @test attrs(file)["format_version"] == GWBackground.BACKGROUND_FORMAT_VERSION == 3
        # HDF5.jl reverses the C layout, so the file's (pairs, frequencies) is (nfreq, npair) here.
        @test size(file["pair_spectral_density"]) == (5, 3)
        @test read(file, "pair_a") == ["H1", "H1", "L1"]
        @test read(file, "pair_b") == ["L1", "V1", "V1"]
        @test read(file, "band_lengths") == [3, 2]
    end

    # Unsupported versions (including v2, which has no pair identities) and missing metadata.
    for version in (2, GWBackground.BACKGROUND_FORMAT_VERSION + 1)
        write(path, measurement)
        h5open(path, "r+") do file
            attrs(file)["format_version"] = version
        end
        @test_throws ArgumentError read(path, CrossCorrelationMeasurement)
    end

    write(path, measurement)
    h5open(path, "r+") do file
        HDF5.delete_attribute(file, "format_version")
    end
    @test_throws ArgumentError read(path, CrossCorrelationMeasurement)

    for key in ("segment_counts", "pair_a", "pair_b", "band_lengths", "frequencies")
        write(path, measurement)
        h5open(path, "r+") do file
            HDF5.delete_object(file, key)
        end
        @test_throws ArgumentError read(path, CrossCorrelationMeasurement)
    end

    # Inconsistent labels or bands are rejected on read.
    corruptions = (
        ("band_lengths", [3, 1]),
        ("band_lengths", [2, 3]),
        ("pair_a", ["L1", "H1", "L1"]),
        ("pair_a", ["H1", "H1"]),
        ("frequencies", [10.0, 20.0, 35.0, 60.0, 80.0]),
    )
    for (key, value) in corruptions
        write(path, measurement)
        h5open(path, "r+") do file
            HDF5.delete_object(file, key)
            file[key] = value
        end
        @test_throws ArgumentError read(path, CrossCorrelationMeasurement)
    end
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

@testset "CBC injection and binding validation" begin
    network = Network([:L1, :H1])
    event = _event()
    pool = map(value -> fill(value, 8), event)
    @test_throws ArgumentError CBCBackgroundInjection(pool, TaylorF2(); observer_rate_hz = -1.0)
    @test_throws ArgumentError CBCBackgroundInjection(pool, TaylorF2(); observer_rate_hz = Inf)
    @test_throws ArgumentError CBCBackgroundInjection(pool, TaylorF2(); observer_rate_hz = NaN)
    @test_throws DimensionMismatch CBCBackgroundInjection(
        merge(pool, (; mass_1 = fill(36.0, 7))), TaylorF2(); observer_rate_hz = 0.5
    )
    injection = CBCBackgroundInjection(pool, TaylorF2(); observer_rate_hz = 0.5)
    estimator = CrossCorrelationEstimator(network, _FREQUENCIES; num_segments = 2, segment_duration = 4.0)
    experiment = simulation(estimator, injection)
    @test !experiment.detector_noise
    @test_throws ArgumentError simulation(estimator, injection; outside = :inf)
    fractional = CrossCorrelationEstimator(network, _FREQUENCIES; num_segments = 2, segment_duration = 0.15)
    @test_throws ArgumentError simulation(fractional, injection)
    vector_grid = CrossCorrelationEstimator(network, collect(_FREQUENCIES); num_segments = 2, segment_duration = 4.0)
    @test simulation(vector_grid, injection) isa Any
    @test_throws ArgumentError CrossCorrelationEstimator(
        network, 30.0:10.0:30.0; num_segments = 2, segment_duration = 4.0
    )
    # Every band needs whole segment modes, including bands after the first.
    ragged = vcat(estimator, CrossCorrelationEstimator(network, 80.0:0.15:81.0; num_segments = 2, segment_duration = 4.0))
    @test_throws ArgumentError simulation(ragged, injection)
end

@testset "segmented event-pool simulation" begin
    network = Network([:L1, :H1])
    frequencies = _FREQUENCIES
    event = _event()
    pool = map(value -> fill(value, 32), event)
    segment_duration = 4.0
    num_segments = 4
    observer_rate_hz = 0.5
    estimator = CrossCorrelationEstimator(network, frequencies; num_segments, segment_duration)
    injection = CBCBackgroundInjection(pool, TaylorF2(); observer_rate_hz)
    quiet = simulation(estimator, injection)
    noisy = simulation(estimator, injection; detector_noise = true)

    first = rand(Xoshiro(42), quiet)
    @test first isa CrossCorrelationMeasurement
    @test length(first.segment_counts) == num_segments
    @test sum(first.segment_counts) > 0
    @test maximum(first.segment_counts) > 1
    @test first.segment_counts == rand(Xoshiro(42), noisy).segment_counts
    @test first.cross_correlation_estimator == rand(Xoshiro(42), quiet).cross_correlation_estimator
    @test GWBackground.frequencies(first) == collect(frequencies)

    # Fresh draws from one RNG are independent realizations with their own buffers.
    rng = Xoshiro(42)
    a, b = rand(rng, quiet), rand(rng, quiet)
    @test a.cross_correlation_estimator != b.cross_correlation_estimator
    @test a.cross_correlation_estimator !== b.cross_correlation_estimator
    a.cross_correlation_estimator .= 0
    a.segment_counts .= 0
    @test rand(Xoshiro(42), quiet).cross_correlation_estimator == first.cross_correlation_estimator
    @test rand(quiet) isa CrossCorrelationMeasurement

    many_estimator = CrossCorrelationEstimator(network, frequencies; num_segments = 1000, segment_duration)
    many_injection = CBCBackgroundInjection(map(value -> fill(value, 4096), event), TaylorF2(); observer_rate_hz)
    many = rand(Xoshiro(42), simulation(many_estimator, many_injection))
    @test mean(many.segment_counts) ≈ observer_rate_hz * segment_duration rtol = 0.1

    # Every row describes the same merger, so only within-segment interference
    # can make this draw differ from the sum of its realized individual powers.
    projected = project_background(
        fill(event, sum(first.segment_counts)), TaylorF2(), network, frequencies;
        observation_time = second_to_year(num_segments * segment_duration)
    )
    @test maximum(abs, first.cross_correlation_estimator - projected.cross_correlation_estimator) >
        1.0e-3 * maximum(abs, projected.cross_correlation_estimator)

    small = CBCBackgroundInjection(map(value -> [value], event), TaylorF2(); observer_rate_hz)
    err = try
        rand(Xoshiro(42), simulation(estimator, small))
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("1 rows", err.msg) && occursin("requires", err.msg)

    # With at most one event per segment the common arrival phase cancels from
    # each pair power, even though the waveform moves within the segment.
    one_segment = CrossCorrelationEstimator(network, frequencies; num_segments = 1, segment_duration)
    single = rand(
        Xoshiro(1),
        simulation(one_segment, CBCBackgroundInjection(pool, TaylorF2(); observer_rate_hz = 0.25))
    )
    @test single.segment_counts == [1]
    expected = project_background(
        (event,), TaylorF2(), network, frequencies;
        observation_time = second_to_year(segment_duration)
    )
    @test single.cross_correlation_estimator ≈ expected.cross_correlation_estimator rtol = 1.0e-12 atol = 0
end

@testset "CBC draws borrow the event pool" begin
    network = Network([:L1, :H1])
    event = _event()
    pool = map(value -> fill(value, 16), event)
    estimator = CrossCorrelationEstimator(network, _FREQUENCIES; num_segments = 1, segment_duration = 4.0)
    experiment = simulation(estimator, CBCBackgroundInjection(pool, TaylorF2(); observer_rate_hz = 0.25))
    before = rand(Xoshiro(1), experiment)
    @test before.segment_counts == [1]
    # Doubling every luminosity distance quarters the projected power.
    pool.luminosity_distance .*= 2
    after = rand(Xoshiro(1), experiment)
    @test after.segment_counts == before.segment_counts
    @test after.cross_correlation_estimator ≈ before.cross_correlation_estimator ./ 4 rtol = 1.0e-10
    # Inconsistent column lengths are caught again at draw time.
    push!(pool.mass_1, 30.0)
    @test_throws DimensionMismatch rand(Xoshiro(1), experiment)
end

@testset "empty segments contribute the expected detector noise" begin
    network = Network([:H1, :L1])
    frequencies = _FREQUENCIES
    num_segments, segment_duration = 20, 4.0
    estimator = CrossCorrelationEstimator(network, frequencies; num_segments, segment_duration)
    empty_pool = CBCBackgroundInjection((;), TaylorF2(); observer_rate_hz = 0.0)
    rng = Xoshiro(195)
    quiet = rand(rng, simulation(estimator, empty_pool))
    @test quiet.segment_counts == zeros(Int, num_segments)
    @test iszero(quiet.cross_correlation_estimator)

    noisy = simulation(estimator, empty_pool; detector_noise = true)
    trials = reduce(vcat, [rand(rng, noisy).cross_correlation_estimator for _ in 1:1000])
    expected = cross_correlation_standard_deviation(estimator)
    @test all(abs.(mean(trials; dims = 1)) .< 0.12 .* expected)
    @test std(trials; dims = 1) ≈ expected rtol = 0.1 atol = 0
end

@testset "detector noise outside PSD coverage" begin
    network = Network([:H1, :L1])
    frequencies = range(1.0; step = 1.0, length = 12)
    estimator = CrossCorrelationEstimator(network, frequencies; num_segments = 2, segment_duration = 4.0)
    injection = CBCBackgroundInjection((;), TaylorF2(); observer_rate_hz = 0.0)
    # Binding evaluates no PSD; coverage errors surface on the draw.
    experiment = simulation(estimator, injection; detector_noise = true)
    @test_throws DomainError rand(Xoshiro(7), experiment)
    spectrum = rand(Xoshiro(7), simulation(estimator, injection; detector_noise = true, outside = :zero)).cross_correlation_estimator
    covered = [all(curve -> isfinite(psd(f, curve; outside = :inf)), network.psds) for f in frequencies]
    @test any(covered) && !all(covered)
    @test all(iszero, spectrum[:, .!covered])
    @test all(!iszero, spectrum[:, covered])
end

@testset "bands share one event realization" begin
    network = Network([:H1, :L1, :V1])
    event = _event()
    pool = map(value -> fill(value, 64), event)
    kwargs = (; num_segments = 4, segment_duration = 4.0)
    injection = CBCBackgroundInjection(pool, TaylorF2(); observer_rate_hz = 0.5)
    whole = CrossCorrelationEstimator(network, 30.0:10.0:70.0; kwargs...)
    split = vcat(
        CrossCorrelationEstimator(network, 30.0:10.0:50.0; kwargs...),
        CrossCorrelationEstimator(network, 60.0:10.0:70.0; kwargs...)
    )
    a = rand(Xoshiro(5), simulation(whole, injection))
    b = rand(Xoshiro(5), simulation(split, injection))
    @test sum(a.segment_counts) > 0
    @test b.segment_counts == a.segment_counts
    @test b.cross_correlation_estimator ≈ a.cross_correlation_estimator rtol = 1.0e-12
    @test frequencies(b) == frequencies(a)

    # Unequal widths: every band keeps the shared counts and gets its own mode count.
    unequal = vcat(
        CrossCorrelationEstimator(network, 30.0:10.0:50.0; kwargs...),
        CrossCorrelationEstimator(network, 80.0:20.0:120.0; kwargs...)
    )
    single_band = CrossCorrelationEstimator(network, 80.0:20.0:120.0; kwargs...)
    c = rand(Xoshiro(5), simulation(unequal, injection))
    d = rand(Xoshiro(5), simulation(single_band, injection))
    @test size(c.cross_correlation_estimator) == (3, 6)
    @test c.segment_counts == d.segment_counts
    @test c.cross_correlation_estimator[:, 4:6] ≈ d.cross_correlation_estimator rtol = 1.0e-12

    # Noise-free sub-networks equal separate seeded draws.
    sub = Network([:H1, :V1])
    sub_estimator = vcat(
        CrossCorrelationEstimator(sub, 30.0:10.0:50.0; kwargs...),
        CrossCorrelationEstimator(sub, 80.0:20.0:120.0; kwargs...)
    )
    selected = select_network(c, sub)
    separate = rand(Xoshiro(5), simulation(sub_estimator, injection))
    @test selected.cross_correlation_estimator ≈ separate.cross_correlation_estimator rtol = 1.0e-12
    @test selected.segment_counts == separate.segment_counts
    @test selected.bands == separate.bands

    # Fixed spectrum on the flat union grid, with per-band detector scales.
    spectrum = fill(1.0e-47, 6)
    long = (; num_segments = 50, segment_duration = 100.0)
    fixed = vcat(
        CrossCorrelationEstimator(Network([:H1, :L1]), 30.0:10.0:50.0; long...),
        CrossCorrelationEstimator(Network([:H1, :L1]), 80.0:20.0:120.0; long...)
    )
    quiet = rand(Xoshiro(1), simulation(fixed, FixedSpectrumInjection(spectrum)))
    overlap = overlap_reduction_function(
        network[:H1].detector, network[:L1].detector, frequencies(fixed)
    )
    @test vec(quiet.cross_correlation_estimator) ≈ overlap .* spectrum
    @test_throws DimensionMismatch simulation(fixed, FixedSpectrumInjection(spectrum[1:5]))
    noisy = simulation(fixed, FixedSpectrumInjection(spectrum); detector_noise = true)
    rng = Xoshiro(3)
    trials = reduce(vcat, [rand(rng, noisy).cross_correlation_estimator for _ in 1:2000])
    sigma = cross_correlation_standard_deviation(fixed)
    @test std(trials; dims = 1) ≈ sigma rtol = 0.1 atol = 0
    @test sigma[:, 4:6] ≈ cross_correlation_standard_deviation(
        Network([:H1, :L1]), 80.0:20.0:120.0; observation_time = second_to_year(5000.0)
    )
end

using FastGaussQuadrature: gausslegendre
using GWBackground
using GWBackground:
    Detector,
    Network,
    SkySample,
    cross_correlation_standard_deviation,
    detector_pairs,
    effective_psd,
    frequency_bin_width,
    gaussian_bin_scale,
    generalized_overlap_reduction_function,
    isotropic_overlap_reduction_function,
    network_cross_power_std,
    network_spectral_density_estimator,
    overlap_reduction_function,
    pairwise_overlap_reduction_function,
    select_network,
    simulation,
    stokes_overlap_reduction_functions
using GWBackground: CrossCorrelationEstimator, FixedSpectrumInjection
using GWDistributions: year_to_second
using NPZ
using Random: Xoshiro
using Test

# Reference arrays from GWFast: `test/fixtures/orf_gwfast_reference.npz`.
# Regenerate from the repo root with::
#   uv run --script scripts/generate_orf_fixtures.py
# (Same logic as Python `asgwb/scripts/generate_orf_fixtures.py`, pinned gwfast.)

# atol is 3e-3, not tighter: GWFast places vertices on its own Earth model, while ours uses
# WGS-84 with elevation and arm tilt. A wrong azimuth convention is off by ~0.5 at 20 Hz.
@testset "ORF matches Python asgwb GWFast reference fixture" begin
    path = joinpath((@__DIR__), "fixtures", "orf_gwfast_reference.npz")
    if !isfile(path)
        # Fixture missing: regenerate it (see comment above).
        @test_skip false
    else
        data = NPZ.npzread(path)
        freqs = Vector{Float64}(vec(data["frequencies"]))
        network = Network([:H1, :L1, :V1])
        pairs = ((:H1, :L1, "H1_L1"), (:H1, :V1, "H1_V1"), (:L1, :V1, "L1_V1"))
        for (n1, n2, key) in pairs
            ref = Vector{Float64}(vec(data[key]))
            jl = overlap_reduction_function(
                network[n1].detector,
                network[n2].detector,
                freqs,
            )
            @test size(jl) == size(ref)
            @test maximum(abs, jl .- ref) < 3.0e-3
        end
        pw = pairwise_overlap_reduction_function(network.detectors, freqs)
        @test maximum(abs, pw[1, 2, :] .- Vector{Float64}(vec(data["H1_L1"]))) < 3.0e-3
        @test maximum(abs, pw[1, 3, :] .- Vector{Float64}(vec(data["H1_V1"]))) < 3.0e-3
        @test maximum(abs, pw[2, 3, :] .- Vector{Float64}(vec(data["L1_V1"]))) < 3.0e-3
    end
end

@testset "out-of-band bins carry no weight in the effective PSD" begin
    eff = effective_psd(Network([:H1, :L1]), [100.0, 1.0e6])
    @test isfinite(eff[1])
    @test eff[2] == Inf
end

@testset "Network from built-in detectors" begin
    network = Network([:H1, :V1])
    @test network.names == [:H1, :V1]
    @test network[:H1].detector isa Detector
    @test_throws ArgumentError Network([:NONEXISTENT_DETECTOR_XYZ])
    @test_throws ArgumentError network[:L1]
    # A curve override replaces the default sensitivity of just that detector.
    custom = Network([:S1, :H1]; psds = (; S1 = :ET_000A_18_ETD_hlf))
    @test custom[:S1].psd.values != Network([:S1])[:S1].psd.values
    @test custom[:H1].psd.values == network[:H1].psd.values
    @test_throws ArgumentError Network([:S1]; psds = (; S1 = :no_such_curve))
end

@testset "effective_psd and gaussian_bin_scale" begin
    network = Network([:H1, :L1])
    f = collect(range(20.0; step = 20.0, length = 16))
    eff = effective_psd(network, f)
    @test length(eff) == length(f)
    @test all(isfinite, eff) && all(eff .> 0)
    @test_throws ArgumentError effective_psd(Network([:H1]), f)
    scale = gaussian_bin_scale(;
        effective_psd = eff,
        frequencies = f,
        observation_time = 1.0,
    )
    @test length(scale) == length(f)
    @test all(isfinite, scale) && all(scale .> 0)
end

@testset "tilt and elevation enter the response and the overlap" begin
    flat = Detector(;
        latitude = 0.4,
        longitude = -2.0,
        xarm_azimuth = 0.3,
        yarm_azimuth = 0.3 + π / 2,
        arm_lengths = (4000.0, 4000.0),
    )
    tilted = Detector(;
        latitude = 0.4,
        longitude = -2.0,
        xarm_azimuth = 0.3,
        yarm_azimuth = 0.3 + π / 2,
        xarm_tilt = 0.2,
        yarm_tilt = -0.1,
        arm_lengths = (4000.0, 4000.0),
    )
    raised = Detector(;
        latitude = 0.4,
        longitude = -2.0,
        elevation = 150.0,
        xarm_azimuth = 0.3,
        yarm_azimuth = 0.3 + π / 2,
        arm_lengths = (4000.0, 4000.0),
    )
    @test GWBackground.detector_tensor(tilted) ≉ GWBackground.detector_tensor(flat)
    @test raised.vertex[3] > flat.vertex[3]
    partner = Network([:V1])[:V1].detector
    reference = overlap_reduction_function(flat, partner, [100.0])
    @test overlap_reduction_function(tilted, partner, [100.0]) ≉ reference
    @test overlap_reduction_function(raised, partner, [100.0]) ≉ reference
end

@testset "co-located L-shaped detectors have unit overlap" begin
    here = Detector(;
        latitude = 0.6,
        longitude = 1.1,
        elevation = 20.0,
        xarm_azimuth = 0.2,
        yarm_azimuth = 0.2 + π / 2,
        arm_lengths = (4000.0, 4000.0),
    )
    γ = isotropic_overlap_reduction_function(here, here, [0.0, 30.0])
    @test γ ≈ [1.0, 1.0] atol = 1.0e-12
end

@testset "overlap coefficients stay accurate across the series/direct crossover" begin
    for α in (0.0, 1.0e-4, 0.01001, 0.02, 0.1, 0.29, 0.31, 1.0)
        got = GWBackground._overlap_coefficients(α)
        exact = α == 0 ?
            (5 - 10 / 3 + 5 / 15, -10 + 40 / 3 - 50 / 15, 2.5 - 25 / 3 + 87.5 / 15) :
            GWBackground._overlap_coefficients(big(α))
        @test collect(got) ≈ collect(Float64.(exact)) atol = 1.0e-10
    end
    @test_throws ArgumentError SkySample([0.0, 1.0], [0.0, 0.0], [-0.5, 1.5])
end

function _gauss_sky(n_mu, n_phi)
    cosine, cosine_weight = gausslegendre(n_mu)
    n = n_mu * n_phi
    right_ascension = Vector{Float64}(undef, n)
    declination = Vector{Float64}(undef, n)
    weight = Vector{Float64}(undef, n)
    dφ = 2π / n_phi
    k = 1
    for i in 1:n_mu
        declination_i = asin(clamp(cosine[i], -1, 1))
        for j in 1:n_phi
            right_ascension[k] = (j - 0.5) * dφ
            declination[k] = declination_i
            weight[k] = cosine_weight[i] * dφ / (4π)
            k += 1
        end
    end
    return SkySample(right_ascension, declination, weight)
end

@testset "closed-form overlap matches a resolved sky integral" begin
    network = Network([:H1, :L1, :V1])
    h1, l1, v1 = network[:H1].detector, network[:L1].detector, network[:V1].detector
    frequencies = [0.0, 25.0, 100.0, 200.0, 500.0]
    sky = _gauss_sky(64, 128)
    for (first, second) in ((h1, l1), (h1, v1), (l1, v1))
        analytic = isotropic_overlap_reduction_function(first, second, frequencies)
        numeric = isotropic_overlap_reduction_function(first, second, frequencies, sky)
        @test analytic ≈ numeric atol = 1.0e-10
        d1 = GWBackground.detector_tensor(first)
        d2 = GWBackground.detector_tensor(second)
        @test analytic[1] ≈ 2 * sum(d1 .* d2) atol = 1.0e-12
    end
    flat = Detector(;
        latitude = 0.7,
        longitude = -2.0,
        xarm_azimuth = 0.4,
        yarm_azimuth = 0.4 + π / 2,
        arm_lengths = (4000.0, 4000.0),
    )
    tilted = Detector(;
        latitude = 0.7,
        longitude = -2.0,
        xarm_azimuth = 0.4,
        yarm_azimuth = 0.4 + π / 2,
        xarm_tilt = 0.25,
        yarm_tilt = -0.15,
        arm_lengths = (4000.0, 4000.0),
    )
    raised = Detector(;
        latitude = 0.7,
        longitude = -2.0,
        elevation = 2.0e3,
        xarm_azimuth = 0.4,
        yarm_azimuth = 0.4 + π / 2,
        arm_lengths = (4000.0, 4000.0),
    )
    reference = isotropic_overlap_reduction_function(flat, v1, [100.0])
    @test isotropic_overlap_reduction_function(tilted, v1, [100.0]) ≉ reference
    @test isotropic_overlap_reduction_function(raised, v1, [100.0]) ≉ reference
end

@testset "network pairs and cross-power scales" begin
    network = Network([:V1, :H1, :L1])
    @test detector_pairs(network) == [(:H1, :L1), (:H1, :V1), (:L1, :V1)]
    @test [e.detector for e in (network[:V1], network[:H1])] ==
        select_network(network, [:V1, :H1]).detectors
    @test_throws ArgumentError select_network(Network([:H1, :L1]), [:H1, :K1])
    @test_throws ArgumentError Network([:H1, :H1])
    pair = Network([:H1, :L1])
    f = [20.0, 40.0, 60.0]
    h1, l1 = pair[:H1], pair[:L1]
    γ = overlap_reduction_function(h1.detector, l1.detector, f)
    σ_pair = cross_correlation_standard_deviation(
        GWBackground.psd.(f, h1.psd; outside = :inf),
        GWBackground.psd.(f, l1.psd; outside = :inf),
        f;
        observation_time = 1.0,
    )
    σ_network = network_cross_power_std(effective_psd(pair, f), f; observation_time = 1.0)
    @test σ_network ≈ σ_pair ./ abs.(γ) rtol = 1.0e-10
    @test σ_network ≈
        gaussian_bin_scale(;
            effective_psd = effective_psd(pair, f),
            frequencies = f,
            observation_time = 1.0,
        )

    sigma_matrix = cross_correlation_standard_deviation(network, f; observation_time = 1.0)
    @test size(sigma_matrix) == (3, length(f))
    for (idx, (first, second)) in enumerate(detector_pairs(network))
        @test sigma_matrix[idx, :] ≈
            cross_correlation_standard_deviation(
                GWBackground.psd.(f, network[first].psd; outside = :inf),
                GWBackground.psd.(f, network[second].psd; outside = :inf),
                f;
                observation_time = 1.0,
            )
    end
    @test_throws ArgumentError cross_correlation_standard_deviation(
        Network([:H1]),
        f;
        observation_time = 1.0,
    )

    spectrum = [1.0e-48, 4.0e-49, 1.0e-49]
    one_year = (; num_segments = 1, segment_duration = year_to_second(1.0))
    measurement = rand(simulation(
        CrossCorrelationEstimator(network, f; one_year...),
        FixedSpectrumInjection(spectrum),
    ))
    @test network_spectral_density_estimator(
        measurement.cross_correlation_estimator,
        network,
        f,
    ) ≈
        spectrum rtol = 1.0e-8
    @test_throws DimensionMismatch network_spectral_density_estimator(
        zeros(3, 1),
        network,
        f,
    )

    # Zero-overlap pair: co-located L-shaped detectors rotated by pi/4 have gamma ≈ 0.
    psd_curve = pair[:H1].psd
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
    three_det = Network(
        [:A, :B, :H1],
        [d1, d2, pair[:H1].detector],
        [psd_curve, psd_curve, psd_curve],
    )
    @test overlap_reduction_function(d1, d2, f) ≈ zeros(length(f)) atol = 1.0e-12
    orth_measurement = rand(simulation(
        CrossCorrelationEstimator(three_det, f; one_year...),
        FixedSpectrumInjection(spectrum),
    ))
    @test orth_measurement.cross_correlation_estimator[1, :] ≈
        zeros(length(f)) atol = 1.0e-60
    @test network_spectral_density_estimator(
        orth_measurement.cross_correlation_estimator,
        three_det,
        f,
    ) ≈
        spectrum rtol = 1.0e-8
end

@testset "network spectrum with partial detector noise coverage" begin
    network = Network([:H1, :L1, :V1])
    frequencies = [2.0, 6.0, 10.0]
    estimator = CrossCorrelationEstimator(
        network,
        frequencies;
        num_segments = 1,
        segment_duration = year_to_second(1.0),
    )
    injection = FixedSpectrumInjection(fill(1.0e-48, length(frequencies)))
    measurement = rand(Xoshiro(43), simulation(estimator, injection; detector_noise = true))
    X = measurement.cross_correlation_estimator
    @test all(isinf, X[:, 1])
    @test isfinite(X[1, 2]) && all(isinf, X[2:3, 2])
    @test all(isfinite, X[:, 3])

    estimate = network_spectral_density_estimator(X, network, frequencies)
    γ = overlap_reduction_function(
        network[:H1].detector,
        network[:L1].detector,
        frequencies,
    )
    @test estimate[1] == 0.0
    @test estimate[2] ≈ X[1, 2] / γ[2] rtol = 1.0e-12
    @test isfinite(estimate[3])
end

@testset "generalized overlaps follow the sky sample" begin
    detectors = Network([:H1, :L1, :V1])
    frequencies = [30.0, 60.0]
    sky_0 = SkySample([0.2, 1.4, 2.6, 4.0], [0.3, -0.4, 0.8, -0.2], fill(0.25, 4))
    sky_shifted = SkySample([0.9, 1.4, 2.6, 4.0], [0.3, -0.4, 0.8, -0.2], fill(0.25, 4))
    first = generalized_overlap_reduction_function(detectors, frequencies, sky_0)
    second = generalized_overlap_reduction_function(detectors, frequencies, sky_0)
    other = generalized_overlap_reduction_function(detectors, frequencies, sky_shifted)
    @test first == second
    @test first != other
end

@testset "generalized Stokes overlaps match astrogwb" begin
    network = Network([:V1, :H1, :L1])
    frequencies = [0.0, 30.0, 60.0]
    sky = SkySample([0.2, 1.4, 2.6, 4.0], [0.3, -0.4, 0.8, -0.2], [0.1, 0.2, 0.3, 0.4])
    overlaps = stokes_overlap_reduction_functions(network, frequencies, sky)
    # Four times the weighted products from Python's stokes_cross_power with
    # unit I, Q, U and V at ψ = 0, in pair order H1–L1, H1–V1, L1–V1.
    reference = (;
        II = [0.00540930095676, 0.035489106932881, 0.109753784382115],
        QQ = [0.035592205379943, 0.026833530408754, 0.023474054531568],
        UU = [-0.01932359080298, 0.016200306305298, 0.098486936069121],
        VV = [-0.003517240723199, 0.008603966060387, 0.005202052361395],
    )
    @test keys(overlaps) == keys(reference)
    for (overlap, expected) in zip(overlaps, reference)
        @test size(overlap) == (3, 3, 3, 3)
        @test overlap == permutedims(overlap, (3, 4, 1, 2))
        @test [overlap[1, 2, 2, 3], overlap[2, 3, 3, 2], overlap[1, 3, 1, 3]] ≈
            expected atol = 1.0e-10 rtol = 0
    end
    @test iszero(overlaps.VV[:, 1, :, :])
    @test overlaps.II == generalized_overlap_reduction_function(network, frequencies, sky)

    repetitions = 65
    repeated_sky = SkySample(
        repeat(sky.right_ascension, repetitions),
        repeat(sky.declination, repetitions),
        repeat(sky.weight, repetitions) ./ repetitions,
    )
    repeated_overlaps = stokes_overlap_reduction_functions(
        network,
        frequencies,
        repeated_sky,
    )
    for (overlap, repeated) in zip(overlaps, repeated_overlaps)
        @test overlap ≈ repeated rtol = 1.0e-13
    end
end

@testset "estimators compose into ordered uniform bands" begin
    network = Network([:H1, :L1, :V1])
    kwargs = (; num_segments = 4, segment_duration = 10.0)
    low = CrossCorrelationEstimator(network, 5.0:1.0:200.0; kwargs...)
    high = CrossCorrelationEstimator(network, collect(203.0:5.0:1023.0); kwargs...)
    third = CrossCorrelationEstimator(network, 1100.0:10.0:1200.0; kwargs...)
    e = vcat(low, high)
    @test length(e.bands) == 2
    @test frequencies(e) == vcat(collect(5.0:1.0:200.0), collect(203.0:5.0:1023.0))
    @test frequencies(vcat(low, high, third)) ==
        vcat(frequencies(e), collect(1100.0:10.0:1200.0))
    @test length(vcat(vcat(low, high), third).bands) == 3
    # a single estimator composes to itself, so folds work for any count
    @test vcat(low) === low
    @test reduce(vcat, (low,)) === low
    @test foldl(vcat, (low, high)) == e
    @test reduce(vcat, [low, high, third]) == vcat(low, high, third)
    @test e.observation_time == low.observation_time
    sigma = cross_correlation_standard_deviation(e)
    @test sigma[:, 1:length(low.bands[1])] ≈ cross_correlation_standard_deviation(low)

    # touching bands are valid, overlapping or reversed bands are not
    touching = CrossCorrelationEstimator(network, 200.5 .+ (0.5:1.0:10.5); kwargs...)
    @test length(vcat(low, touching).bands) == 2
    @test_throws ArgumentError vcat(
        low,
        CrossCorrelationEstimator(network, 100.0:1.0:300.0; kwargs...),
    )
    @test_throws ArgumentError vcat(high, low)
    @test_throws ArgumentError vcat(
        low,
        CrossCorrelationEstimator(
            network,
            300.0:1.0:400.0;
            num_segments = 5,
            segment_duration = 10.0,
        ),
    )
    @test_throws ArgumentError vcat(
        low,
        CrossCorrelationEstimator(Network([:H1, :L1]), 300.0:1.0:400.0; kwargs...),
    )
    @test_throws ArgumentError CrossCorrelationEstimator(
        network,
        [10.0, 20.0, 35.0];
        kwargs...,
    )
    @test_throws ArgumentError CrossCorrelationEstimator(network, [20.0, 10.0]; kwargs...)
    @test_throws ArgumentError CrossCorrelationEstimator(network, [10.0]; kwargs...)
end

@testset "measurements carry labels and select sub-networks" begin
    network = Network([:H1, :L1, :V1])
    e = vcat(
        CrossCorrelationEstimator(
            network,
            5.0:1.0:8.0;
            num_segments = 2,
            segment_duration = 10.0,
        ),
        CrossCorrelationEstimator(
            network,
            20.0:5.0:30.0;
            num_segments = 2,
            segment_duration = 10.0,
        ),
    )
    X = reshape(collect(1.0:21.0), 3, 7)
    m = CrossCorrelationMeasurement(e, X, [1, 2])
    @test frequencies(m) == frequencies(e)
    @test detector_pairs(m) == detector_pairs(network)
    @test m.cross_correlation_estimator == X
    @test m.cross_correlation_estimator !== X
    @test_throws DimensionMismatch CrossCorrelationMeasurement(e, X[:, 1:6], [1, 2])
    @test_throws DimensionMismatch CrossCorrelationMeasurement(e, X[1:2, :], [1, 2])

    sub = select_network(m, Network([:L1, :V1]))
    @test detector_pairs(sub) == [(:L1, :V1)]
    @test sub.cross_correlation_estimator == X[3:3, :]
    @test sub.bands == m.bands
    @test sub.segment_counts == m.segment_counts && sub.segment_counts !== m.segment_counts
    sub.cross_correlation_estimator[1] = -1.0
    @test m.cross_correlation_estimator[3, 1] == X[3, 1]
    @test_throws ArgumentError select_network(sub, network)
    @test_throws ArgumentError select_network(m, Network([:H1, :K1]))
    @test_throws ArgumentError CrossCorrelationMeasurement(
        m.bands,
        [(:L1, :H1), (:H1, :V1), (:L1, :V1)],
        X,
        [1, 2],
    )
end

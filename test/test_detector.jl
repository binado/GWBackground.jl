using TestItems

@testsnippet DetectorsSetup begin
    using GWBackground:
        Detector,
        Network,
        Stokes,
        detector_pairs,
        effective_psd,
        network_spectral_density_estimator,
        orf,
        select_network,
        spectrum_uncertainty,
        pair_correlation_uncertainty
    using GWBackground: CrossCorrelationEstimator, InterpolatedPSD
    using GWDistributions: JULIAN_YEAR_SEC
    using NPZ
    using Random: Xoshiro

    # Reference arrays from GWFast: `test/fixtures/orf_gwfast_reference.npz`.
    # Regenerate from the repo root with::
    #   uv run --script scripts/generate_orf_fixtures.py
    # (Same logic as Python `asgwb/scripts/generate_orf_fixtures.py`, pinned gwfast.)
end

@testitem "overlap reduction functions" setup = [StokesReference, DetectorsSetup] begin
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
                jl = orf(network[n1].detector, network[n2].detector, freqs)
                @test size(jl) == size(ref)
                @test maximum(abs, jl .- ref) < 3.0e-3
            end
            pw = orf(network.detectors, freqs)
            @test maximum(abs, pw[1, 2, :] .- Vector{Float64}(vec(data["H1_L1"]))) < 3.0e-3
            @test maximum(abs, pw[1, 3, :] .- Vector{Float64}(vec(data["H1_V1"]))) < 3.0e-3
            @test maximum(abs, pw[2, 3, :] .- Vector{Float64}(vec(data["L1_V1"]))) < 3.0e-3
        end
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
        reference = orf(flat, partner, [100.0])
        @test orf(tilted, partner, [100.0]) ≉ reference
        @test orf(raised, partner, [100.0]) ≉ reference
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
        γ = orf(here, here, [0.0, 30.0])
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
    end

    @testset "closed-form overlap matches a resolved sky integral" begin
        network = Network([:H1, :L1, :V1])
        h1, l1, v1 = network[:H1].detector, network[:L1].detector, network[:V1].detector
        frequencies = [0.0, 25.0, 100.0, 200.0, 500.0]
        sky = _gauss_sky(64, 128)
        for (first, second) in ((h1, l1), (h1, v1), (l1, v1))
            analytic = orf(first, second, frequencies)
            numeric = sampled_orf(first, second, frequencies, sky)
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
        reference = orf(flat, v1, [100.0])
        @test orf(tilted, v1, [100.0]) ≉ reference
        @test orf(raised, v1, [100.0]) ≉ reference
    end

    @testset "finite Stokes expansion vs direct sky integral" begin
        for (names, f, n) in (
                ([:E1, :E2, :E3], [0.0, 0.001, 2.0, 200.0], 24),
                ([:H1, :L1, :V1], [0.0, 30.0, 30.000001, 200.0], 96),
                ([:E1, :E2, :E3, :C1], [2.0, 2044.5], 576),
                ([:H1, :C1, :L1], [0.0, 30.0, 200.0], 96),
            )
            net = Network(names)
            actual = orf(Stokes(), net, f)
            ref = gl_stokes(net, f, n)
            for key in (:II, :linear, :VV)
                a = actual[key]
                @test a ≈ ref[key] rtol = 1.0e-10 atol = 1.0e-15
                @test a == permutedims(a, (3, 4, 1, 2))
            end
            if iszero(first(f))
                @test iszero(actual.VV[:, 1, :, :])
            end
        end
    end

    @testset "coincident detector pair" begin
        net = Network([:H1, :C1, :L1])
        @test net[:H1].detector.vertex == net[:C1].detector.vertex
        coincident = findfirst(pair -> issetequal(pair, (:H1, :C1)), detector_pairs(net))
        # A zero baseline has no relative delay, so its sine (V) response vanishes.
        actual = orf(Stokes(), net, [30.0, 200.0])
        @test maximum(abs, actual.VV[coincident, :, :, :]) < 1.0e-15
    end
end

@testitem "networks and noise" setup = [SyntheticMeasurements, DetectorsSetup] begin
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

    @testset "effective_psd and σ" begin
        network = Network([:H1, :L1])
        f = collect(range(20.0; step = 20.0, length = 16))
        eff = effective_psd(network, f)
        @test length(eff) == length(f)
        @test all(isfinite, eff) && all(eff .> 0)
        @test_throws ArgumentError effective_psd(Network([:H1]), f)
        scale = spectrum_uncertainty(eff, f; observation_time = JULIAN_YEAR_SEC)
        @test length(scale) == length(f)
        @test all(isfinite, scale) && all(scale .> 0)
    end

    @testset "network pairs and cross-power scales" begin
        network = Network([:V1, :H1, :L1])
        @test detector_pairs(network) == [(:H1, :L1), (:H1, :V1), (:L1, :V1)]
        @test [e.detector for e in (network[:V1], network[:H1])] ==
            network[[:V1, :H1]].detectors
        @test_throws ArgumentError Network([:H1, :L1])[[:H1, :K1]]
        @test_throws ArgumentError Network([:H1, :H1])
        pair = Network([:H1, :L1])
        f = [20.0, 40.0, 60.0]
        h1, l1 = pair[:H1], pair[:L1]
        γ = orf(h1.detector, l1.detector, f)
        σ_pair = pair_correlation_uncertainty(
            h1.psd.(f; outside = :inf),
            l1.psd.(f; outside = :inf),
            f;
            observation_time = JULIAN_YEAR_SEC,
        )
        σ_network = spectrum_uncertainty(
            effective_psd(pair, f),
            f;
            observation_time = JULIAN_YEAR_SEC,
        )
        @test σ_network ≈ σ_pair ./ abs.(γ) rtol = 1.0e-10
        @test σ_network ≈
            spectrum_uncertainty(
                effective_psd(pair, f),
                f;
                observation_time = JULIAN_YEAR_SEC,
            )

        sigma_matrix = pair_correlation_uncertainty(
            network,
            f;
            observation_time = JULIAN_YEAR_SEC,
        )
        @test size(sigma_matrix) == (3, length(f))
        step_f = f[2] - f[1]
        for (idx, (first, second)) in enumerate(detector_pairs(network))
            # Mean of the noise product over each bin, from a fine midpoint grid.
            product = map(f) do center
                grid = center .+ step_f .* (((1:20_000) .- 0.5) ./ 20_000 .- 0.5)
                sum(network[first].psd.(grid) .* network[second].psd.(grid)) / length(grid)
            end
            @test sigma_matrix[idx, :] ≈
                pair_correlation_uncertainty(
                    sqrt.(product),
                    sqrt.(product),
                    f;
                    observation_time = JULIAN_YEAR_SEC,
                ) rtol = 1.0e-5
        end
        @test_throws ArgumentError pair_correlation_uncertainty(
            Network([:H1]),
            f;
            observation_time = JULIAN_YEAR_SEC,
        )

        spectrum = [1.0e-48, 4.0e-49, 1.0e-49]
        one_year = (; num_segments = 1, segment_duration = JULIAN_YEAR_SEC)
        measurement = rand(SyntheticMeasurement(
            CrossCorrelationEstimator(network, f; one_year...),
            spectrum,
        ))
        @test network_spectral_density_estimator(measurement.X, network, f) ≈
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
        @test orf(d1, d2, f) ≈ zeros(length(f)) atol = 1.0e-12
        orth_measurement = rand(SyntheticMeasurement(
            CrossCorrelationEstimator(three_det, f; one_year...),
            spectrum,
        ))
        @test orth_measurement.X[1, :] ≈ zeros(length(f)) atol = 1.0e-60
        @test network_spectral_density_estimator(orth_measurement.X, three_det, f) ≈
            spectrum rtol = 1.0e-8
    end

    @testset "noise lines are averaged over their bin" begin
        # A triangular line of half-width 0.01 Hz and height 1000 between the bin centers.
        line = InterpolatedPSD(
            [1.0, 10.29, 10.3, 10.31, 50.0],
            [1.0, 1.0, 1000.0, 1.0, 1.0],
        )
        flat = InterpolatedPSD([1.0, 50.0], [2.0, 2.0])
        pair = Network([:H1, :L1])
        average(psds; spectral_index = 0.0) = GWBackground._mean_noise_products(
            Network(pair.names, pair.detectors, psds),
            9.0:1.0:12.0,
            spectral_index,
        )
        height = 999.0
        @test average([line, flat]) ≈ [2.0 2 * (1 + 0.01 * height) 2.0 2.0] rtol = 1.0e-10
        # A line common to both detectors adds the mean of its square.
        @test average([line, line]) ≈
            [1.0 (1 + 0.02 * height + 0.02 / 3 * height^2) 1.0 1.0] rtol = 1.0e-10
        # A bin that a table covers only in part is not analyzed.
        partial = InterpolatedPSD([9.0, 50.0], [1.0, 1.0])
        @test average([partial, flat]) ≈ [Inf 2.0 2.0 2.0]
        # The weights (f / f_c)^(7/3) of the modes enter squared.
        weight(c) = 3 / 17 * c * (((c + 0.5) / c)^(17 / 3) - ((c - 0.5) / c)^(17 / 3))
        @test average([flat, flat]; spectral_index = -7 / 3) ≈
            4 .* weight.([9.0 10.0 11.0 12.0]) rtol = 1.0e-8

        kwargs = (; num_segments = 4, segment_duration = 10.0)
        weighted = CrossCorrelationEstimator(
            pair,
            9.0:1.0:12.0;
            spectral_index = -7 / 3,
            kwargs...,
        )
        @test pair_correlation_uncertainty(weighted) ≈
            pair_correlation_uncertainty(
                pair,
                9.0:1.0:12.0;
                observation_time = 40.0,
                spectral_index = -7 / 3,
            )
        @test_throws "spectral index" vcat(
            weighted,
            CrossCorrelationEstimator(pair, 20.0:1.0:22.0; kwargs...),
        )
        @test vcat(
            weighted,
            CrossCorrelationEstimator(
                pair,
                20.0:1.0:22.0;
                spectral_index = -7 / 3,
                kwargs...,
            ),
        ).spectral_index ==
            -7 / 3
    end

    @testset "network spectrum with partial detector noise coverage" begin
        network = Network([:H1, :L1, :V1])
        frequencies = [2.5, 7.5, 12.5]
        estimator = CrossCorrelationEstimator(
            network,
            frequencies;
            num_segments = 1,
            segment_duration = JULIAN_YEAR_SEC,
        )
        injection = fill(1.0e-48, length(frequencies))
        measurement = rand(
            Xoshiro(43),
            SyntheticMeasurement(estimator, injection; detector_noise = true),
        )
        X = measurement.X
        @test all(isinf, X[:, 1])
        @test isfinite(X[1, 2]) && all(isinf, X[2:3, 2])
        @test all(isfinite, X[:, 3])

        estimate = network_spectral_density_estimator(X, network, frequencies)
        γ = orf(network[:H1].detector, network[:L1].detector, frequencies)
        @test estimate[1] == 0.0
        @test estimate[2] ≈ X[1, 2] / γ[2] rtol = 1.0e-12
        @test isfinite(estimate[3])
    end
end

@testitem "estimators and measurements" setup = [DetectorsSetup] begin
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
        sigma = pair_correlation_uncertainty(e)
        @test sigma[:, 1:length(low.bands[1])] ≈ pair_correlation_uncertainty(low)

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

        # The start time is kept by composition and must be shared.
        started(band) = CrossCorrelationEstimator(
            network,
            band;
            kwargs...,
            start_time = 1.0e9,
        )
        @test vcat(started(5.0:1.0:200.0), started(300.0:1.0:400.0)).start_time == 1.0e9
        @test_throws ArgumentError vcat(low, started(300.0:1.0:400.0))
        for start_time in (-1.0, Inf, NaN)
            @test_throws ArgumentError CrossCorrelationEstimator(
                network,
                5.0:1.0:200.0;
                kwargs...,
                start_time,
            )
        end
        @test_throws ArgumentError CrossCorrelationEstimator(
            network,
            [10.0, 20.0, 35.0];
            kwargs...,
        )
        @test_throws ArgumentError CrossCorrelationEstimator(
            network,
            [20.0, 10.0];
            kwargs...,
        )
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
        @test m.X == X
        @test m.X !== X
        @test_throws DimensionMismatch CrossCorrelationMeasurement(e, X[:, 1:6], [1, 2])
        @test_throws DimensionMismatch CrossCorrelationMeasurement(e, X[1:2, :], [1, 2])

        sub = select_network(m, Network([:L1, :V1]))
        @test detector_pairs(sub) == [(:L1, :V1)]
        @test sub.X == X[3:3, :]
        @test sub.bands == m.bands
        @test sub.segment_counts == m.segment_counts &&
            sub.segment_counts !== m.segment_counts
        sub.X[1] = -1.0
        @test m.X[3, 1] == X[3, 1]
        @test_throws ArgumentError select_network(sub, network)
        @test_throws ArgumentError select_network(m, Network([:H1, :K1]))
        @test_throws ArgumentError CrossCorrelationMeasurement(
            m.bands,
            [(:L1, :H1), (:H1, :V1), (:L1, :V1)],
            X,
            [1, 2],
        )
    end
end

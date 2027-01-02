using TestItems

@testsnippet SegmentedSetup begin
    using ForwardDiff
    using GWBackground:
        CrossCorrelationEstimator,
        GWBackground,
        Network,
        QuadrupolarInclination,
        ReferenceIntensityCatalog,
        ShotNoise,
        covariance_components,
        cross_correlation_vector,
        expected_cross_correlation,
        likelihood,
        loglikelihood,
        pn_time_to_coalescence
    using Distributions: logpdf
    using Hubble: FlatLCDM, luminosity_distance
    using LinearAlgebra: issymmetric
    using Random: Xoshiro

    const _SEGMENT_Λ = (; H₀ = 67.66, Ωₘ = 0.3, R₀ = 30.0)

    # Two neutron-star binaries with inspiral-like spectra.
    function _bns_background(; intrinsic = nothing, scale = 1.0, source_frame = false)
        frequencies = collect(range(4.0, 80.0; step = 1.0))
        draws = source_frame ?
            (
                source_frame_mass_1 = [1.4, 2.2] ./ 1.05,
                source_frame_mass_2 = [1.3, 1.9] ./ 1.05,
            ) :
            (mass_1 = [1.4, 2.2], mass_2 = [1.3, 1.9])
        catalog = ReferenceIntensityCatalog(;
            frequencies,
            intensity = scale * 1.0e-46 .* frequencies.^(-7 / 3) .* [1.0 1.8],
            intrinsic = draws,
            proposal = _flat_proposal(keys(draws)...),
            inclination = QuadrupolarInclination(),
            reference_redshift = 0.05,
            reference_distance = luminosity_distance(FlatLCDM(67.66, 0.3), 0.05),
        )
        return _catalog_background(
            catalog;
            intrinsic,
            num_redshift_nodes = 5,
            merger_rate = (z, Λ) -> Λ.R₀,
            minimum_redshift = 0.05,
            maximum_redshift = 1.0,
        )
    end

    _segmented_estimator(num_segments, segment_duration) = vcat(
        CrossCorrelationEstimator(
            Network([:H1, :L1, :V1]),
            [6.0, 7.0, 8.0];
            num_segments,
            segment_duration,
        ),
        CrossCorrelationEstimator(
            Network([:H1, :L1, :V1]),
            [18.0, 20.0];
            num_segments,
            segment_duration,
        ),
    )

    _shot(estimator, background, shot_noise; kwargs...) = Matrix(
        covariance_components(
            _family(estimator, background; shot_noise, kwargs...),
            _SEGMENT_Λ,
        ).shot,
    )

    # Fractions of coalescence times for which bins `i` and `j` are crossed inside the run at
    # most `L` segments apart, per unit of observing time. `early` and `late` bound the time to
    # coalescence inside each bin; the two crossings use independent modes of their bins.
    function _crossing_overlap(rng, early, late, N, τ, lags, draws)
        n = length(early)
        counts = [zeros(n, n) for _ in lags]
        window = N * τ + maximum(early)
        segment(t_c, i) = floor(Int, (t_c - late[i] - (early[i] - late[i]) * rand(rng)) / τ)
        first_modes, second_modes = zeros(Int, n), zeros(Int, n)
        for _ in 1:draws
            t_c = window * rand(rng)
            for i in 1:n
                first_modes[i] = segment(t_c, i)
                second_modes[i] = segment(t_c, i)
            end
            for j in 1:n, i in 1:n
                a, b = first_modes[i], second_modes[j]
                (0 <= a < N && 0 <= b < N) || continue
                for (k, L) in enumerate(lags)
                    counts[k][i, j] += abs(a - b) <= L
                end
            end
        end
        return [c .* (window / (N * τ) / draws) for c in counts]
    end
end

@testitem "post-Newtonian time to coalescence" setup = [SegmentedSetup] begin
    using DynamicQuantities: @u_str
    @testset "physical units" begin
        @test_throws ArgumentError pn_time_to_coalescence(-10, 1, 1)
        @test pn_time_to_coalescence(0.01u"kHz", 1.4u"Constants.M_sun", 1.3) ≈
            pn_time_to_coalescence(10.0, 1.4, 1.3)
    end
    using PhenomWaveforms: PhenomWaveforms, taylorf2_pn_phasing

    @testset "matches the derivative of the TaylorF2 phase" begin
        for (m₁, m₂) in ((1.4, 1.4), (2.5, 1.1), (30.0, 12.0)), f in (3.0, 10.0, 30.0)
            pn = PhenomWaveforms.truncate_phasing(taylorf2_pn_phasing(m₁, m₂, 0.0, 0.0), 4)
            M = (m₁ + m₂) * GWBackground.SOLAR_MASS_IN_SECONDS
            phase(f) = PhenomWaveforms.taylorf2_phasing(pn, cbrt(π * M * f))
            @test pn_time_to_coalescence(f, m₁, m₂) ≈
                -ForwardDiff.derivative(phase, f) / 2π rtol = 1.0e-9
        end
    end
end

@testitem "segment lag weight" setup = [SegmentedSetup] begin
    @testset "equals the sum of overlap triangles" begin
        for (N, L) in ((1, 0), (7, 0), (7, 1), (7, 3), (7, 6), (7, typemax(Int)))
            g = GWBackground._LagWeight(N, L)
            for x in -9.3:0.37:9.3
                direct = sum(-(N - 1):(N - 1)) do ℓ
                    abs(ℓ) <= L ? (1 - abs(ℓ) / N) * max(0, 1 - abs(ℓ - x)) : 0.0
                end
                @test g(x, 0.0, 0.0) ≈ direct atol = 1.0e-13
            end
        end
        # All lags together restore the overlap of the two crossings with the observation.
        all_lags = GWBackground._LagWeight(7, 6)
        @test all_lags(2.4, 0.0, 0.0) ≈ 1 - 2.4 / 7
    end

    @testset "averages over the crossing times of both bins" begin
        g = GWBackground._LagWeight(7, 1)
        n = 1000
        nodes = ((1:n) .- 0.5) .* 2 ./ n .- 1
        for (x, a, b) in (
                (0.0, 0.4, 0.4),
                (0.3, 1.7, 0.2),
                (1.2, 0.05, 0.6),
                (2.0, 0.3, 0.0),
            )
            direct = sum(g(x + a * s + b * t, 0.0, 0.0) for s in nodes, t in nodes) / n^2
            @test g(x, a, b) ≈ direct atol = 1.0e-5
            @test g(x, a, b) ≈ g(-x, b, a) atol = 1.0e-13
        end
        @test g(0.3, 0.5, 1.0e-7) ≈ g(0.3, 0.5, 0.0) atol = 1.0e-7
    end
end

@testitem "frequency-bin accuracy" setup = [SegmentedSetup] begin
    @testset "independent frequency draws in a narrow bin" begin
        u(f) = pn_time_to_coalescence(f, 1.4, 1.3) / 192
        width = 0.25
        lo, hi = 5 - width / 2, 5 + width / 2
        times = u.(lo .+ width .* ((1:1000) .- 0.5) ./ 1000)
        reference = sum(max(0, 1 - abs(a - b)) for a in times, b in times) / length(times)^2
        halfwidth = (u(lo) - u(hi)) / 2
        @test GWBackground._LagWeight(20, 0)(0.0, halfwidth, halfwidth) ≈
            reference rtol = 0.005
    end
end

@testitem "segmented shot noise" setup = [BackgroundModels, SegmentedSetup] begin
    background = _bns_background()

    @testset "all lags recover the full covariance in a long observation" begin
        estimator = _segmented_estimator(1_000_000, 512.0)
        full = _shot(estimator, background, ShotNoise.Full())
        @test _shot(estimator, background, ShotNoise.Segmented()) ≈ full rtol = 1.0e-5
        # Independent segments miss the pairs of crossings that fall in different segments.
        independent = _shot(estimator, background, ShotNoise.Segmented(; lags = :zero))
        @test _shot(
            estimator,
            _bns_background(; source_frame = true),
            ShotNoise.Segmented(; lags = :zero),
        ) ≈
            independent
        @test independent[1, 5] / full[1, 5] < 0.5
        @test independent[5, 5] / full[5, 5] > 0.95
        # Simultaneous crossings are always in the same segment.
        @test _shot(
            estimator,
            background,
            ShotNoise.Segmented(; lags = :zero);
            time_to_coalescence = Returns(0.0),
        ) ≈
            full rtol = 1.0e-13
    end

    @testset "matches sharp crossings drawn uniformly in time" begin
        N, τ = 6, 700.0
        estimator = _segmented_estimator(N, τ)
        catalog = background.algorithm.catalog
        f = GWBackground.frequencies(estimator)
        δ = [1.0, 1.0, 1.0, 2.0, 2.0]
        prepared = GWBackground._prepare_catalog(background, f)
        node = 2
        s = (1 + prepared.redshift[node]) / (1 + catalog.reference_redshift)
        grid = GWBackground._prepare_observation(estimator; mask = nothing)
        power_buffer, center, width = zeros(5), zeros(5), zeros(5)
        timing(f, m₁, m₂) = (m₁ + m₂) / f^2
        GWBackground._source_at_node!(
            power_buffer,
            center,
            width,
            prepared,
            grid,
            timing,
            [(1.4, 1.3)],
            1,
            node,
        )
        @test center[1] + width[1] ≈ timing(5.5, s * 1.4, s * 1.3) / τ
        lags = (0, 1, 5)
        expected = [zeros(5, 5) for _ in lags]
        for source in 1:2
            m₁, m₂ = catalog.intrinsic.mass_1[source], catalog.intrinsic.mass_2[source]
            time(f) = s * pn_time_to_coalescence(s * f, m₁, m₂)
            power = map(1:5) do i
                k, w = prepared.interp_index[i, node], prepared.interp_fraction[i, node]
                (1 - w) * catalog.intensity[k, source] +
                    w * catalog.intensity[k + 1, source]
            end
            overlaps = _crossing_overlap(
                Xoshiro(source),
                time.(f .- δ ./ 2),
                time.(f .+ δ ./ 2),
                N,
                τ,
                lags,
                400_000,
            )
            for (total, overlap) in zip(expected, overlaps)
                total .+= overlap .* power .* power' ./ 2
            end
        end
        for (L, total) in zip(lags, expected)
            nodes = GWBackground._segmented_node_moments(
                prepared,
                GWBackground._prepare_observation(estimator; mask = nothing),
                pn_time_to_coalescence,
                GWBackground._LagWeight(N, L),
            )
            @test nodes.values[:, :, node] ≈
                total .* prepared.intensity_scale[node]^2 rtol = 0.01
        end
    end

    @testset "families, likelihoods and gradients" begin
        estimator = _segmented_estimator(20, 512.0)
        loud = _bns_background(; scale = 1.0e5)
        family = _family(estimator, loud; shot_noise = ShotNoise.Segmented())
        Λ = merge(_SEGMENT_Λ, (; R₀ = 1.0e9))
        (; detector, shot) = covariance_components(family, Λ)
        @test maximum(shot[i, i] / detector[i, i] for i in axes(shot, 1)) > 1
        # At zero residual only the covariance contributes to the score.
        X = expected_cross_correlation(family, Λ)
        x = cross_correlation_vector(family, X)
        ℒ = likelihood(family, X)
        @test loglikelihood(ℒ, Λ) ≈ logpdf(family(Λ), x)
        for key in (:R₀, :H₀)
            params(v) = merge(Λ, NamedTuple{(key,)}((v,)))
            score(v) = loglikelihood(ℒ, params(v))
            reference(v) = logpdf(
                family(params(v)),
                cross_correlation_vector(
                    family,
                    expected_cross_correlation(family, params(v)),
                ),
            )
            v = Λ[key]
            h = 1.0e-4 * v
            gradient = ForwardDiff.derivative(score, v)
            @test abs(gradient * v) > 0.01
            @test gradient ≈ (reference(v + h) - reference(v - h)) / (2h) rtol = 1.0e-5
        end
        moments = family.prediction(Λ)
        @test issymmetric(moments.intensity_second_moment_rate)
        @test moments.strain_psd == _strain_psd(loud, family.frequencies, Λ)
    end

    @testset "rejects unsupported configurations" begin
        estimator = _segmented_estimator(20, 512.0)
        reweighted = _bns_background(; intrinsic = _gaussian_target(2.0))
        @test_throws "requires a CBCBackground with MonteCarlo" _family(
            estimator,
            reweighted;
            shot_noise = ShotNoise.Segmented(),
        )
        for timing in (Returns(NaN), Returns(Inf), (f, m₁, m₂) -> f)
            @test_throws "crossing time" _family(
                estimator,
                background;
                shot_noise = ShotNoise.Segmented(),
                time_to_coalescence = timing,
            )
        end
        @test_throws ArgumentError ShotNoise.Segmented(; lags = :some)
    end
end

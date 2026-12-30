using TestItems

@testsnippet LikelihoodsSetup begin
    using ForwardDiff
    using Hubble: FlatLCDM, luminosity_distance
    using GWBackground:
        CrossCorrelationEstimator,
        CrossCorrelationMeasurement,
        GWBackground,
        NORMALIZED_ORF_SCALE,
        Network,
        QuadrupolarInclination,
        ReferenceIntensityCatalog,
        ShotNoise,
        amplitude_estimate,
        amplitude_variance,
        amplitude_weights,
        analysis_mask,
        covariance,
        covariance_components,
        cross_correlation_vector,
        detector_pairs,
        expected_cross_correlation,
        likelihood,
        loglikelihood,
        network_spectral_density_estimator,
        project_background,
        select_network,
        simulate,
        split_events_into_segments,
        pair_correlation_uncertainty
    using GWDistributions: JULIAN_YEAR_SEC, Population
    using Distributions: MvNormal, cov, logpdf, mean, var
    using LinearAlgebra: Diagonal, I, Symmetric, diag, eigen, logdet
    using PhenomWaveforms: TaylorF2
    using Random: MersenneTwister, Xoshiro

    function _likelihood_model()
        cosmology = FlatLCDM(67.66, 0.3)
        frequencies = [10.0, 30.0, 60.0, 120.0]
        intensity = hcat(fill(1.0e-46, 4), fill(2.0e-46, 4))
        catalog = ReferenceIntensityCatalog(;
            frequencies,
            intensity,
            intrinsic = (mass_1 = [30.0, 36.0], mass_2 = [20.0, 29.0]),
            proposal = _flat_proposal(:mass_1, :mass_2),
            inclination = QuadrupolarInclination(),
            reference_redshift = 0.05,
            reference_distance = luminosity_distance(cosmology, 0.05),
        )
        return _catalog_background(
            catalog;
            num_redshift_nodes = 6,
            merger_rate = (z, Λ) -> Λ.R₀,
            minimum_redshift = 0.05,
            maximum_redshift = 1.0,
        )
    end

    function _reweighted_model()
        catalog = ReferenceIntensityCatalog(;
            frequencies = [10.0, 30.0, 60.0, 120.0],
            intensity = hcat(fill(1.0e-46, 4), fill(4.0e-46, 4)),
            intrinsic = (mass_1 = [30.0, 36.0], mass_2 = [20.0, 29.0]),
            proposal = _flat_proposal(:mass_1, :mass_2),
            inclination = QuadrupolarInclination(),
            reference_redshift = 0.05,
            reference_distance = luminosity_distance(FlatLCDM(67.66, 0.3), 0.05),
        )
        return _catalog_background(
            catalog;
            num_redshift_nodes = 6,
            merger_rate = (z, Λ) -> Λ.R₀,
            minimum_redshift = 0.05,
            maximum_redshift = 1.0,
            intrinsic = _gaussian_target(2.0),
        )
    end

    # Returns the spectrum held in `Λ`, whatever its length.
    struct _SpectrumToy end
    GWBackground.BackgroundSpectrum(
        rate,
        frequencies,
        ::_SpectrumToy;
        kwargs...,
    ) = GWBackground.BackgroundSpectrum(Λ -> Λ.spectrum)

    const _DETECTORS = Network([:H1, :L1, :V1])
    const _Λ = (; H₀ = 67.66, Ωₘ = 0.3, R₀ = 30.0)

    # One effective segment spanning `observation_time` Julian years.
    function _likelihood_estimator(network, frequencies, observation_time)
        return CrossCorrelationEstimator(
            network,
            frequencies;
            num_segments = 1,
            segment_duration = observation_time * JULIAN_YEAR_SEC,
        )
    end
end

@testitem "estimator timing and simulation" setup = [
    SyntheticMeasurements,
    BackgroundModels,
    LikelihoodsSetup,
] begin
    @testset "CrossCorrelationEstimator timing, derived exposure, and equal-exposure segmentations" begin
        frequencies = [30.0, 60.0]

        # Invalid timing and networks raise ArgumentError; both timing keywords are required.
        for (num_segments, segment_duration) in (
                (0, 4.0),
                (-3, 4.0),
                (10, 0.0),
                (10, -4.0),
                (10, Inf),
                (10, NaN),
            )
            @test_throws ArgumentError CrossCorrelationEstimator(
                _DETECTORS,
                frequencies;
                num_segments,
                segment_duration,
            )
        end
        @test_throws ArgumentError CrossCorrelationEstimator(
            Network([:H1]),
            frequencies;
            num_segments = 1,
            segment_duration = 4.0,
        )
        @test_throws UndefKeywordError CrossCorrelationEstimator(
            _DETECTORS,
            frequencies;
            num_segments = 1,
        )
        @test_throws UndefKeywordError CrossCorrelationEstimator(
            _DETECTORS,
            frequencies;
            segment_duration = 4.0,
        )

        # The sole derived time field is the total exposure in seconds.
        estimator = CrossCorrelationEstimator(
            _DETECTORS,
            frequencies;
            num_segments = 250,
            segment_duration = 4,
        )
        @test estimator.num_segments === 250
        @test estimator.segment_duration === 4.0
        @test estimator.observation_time === 1000.0
        @test _likelihood_estimator(_DETECTORS, frequencies, 0.4).observation_time ≈
            0.4 * JULIAN_YEAR_SEC rtol = 1.0e-15
        @test pair_correlation_uncertainty(estimator) ==
            pair_correlation_uncertainty(
                _DETECTORS,
                frequencies;
                observation_time = estimator.observation_time,
            )

        # Segmentations with equal total duration share noise, families, likelihoods and
        # noise-free fixed power; only the per-segment count metadata differs.
        model = _likelihood_model()
        seconds = 4.0e6
        segmentations = [
            CrossCorrelationEstimator(
                _DETECTORS,
                frequencies;
                num_segments,
                segment_duration = seconds / num_segments,
            )
            for num_segments in (1, 100, 1000)
        ]
        reference = first(segmentations)
        X = expected_cross_correlation(_family(reference, model), _Λ) .*
            [1.1 0.9; 0.8 1.2; 1.3 0.7]
        spectrum = _strain_psd(model, frequencies, _Λ)
        for e in segmentations
            @test e.observation_time ≈ reference.observation_time rtol = 1.0e-14
            @test pair_correlation_uncertainty(e) ≈
                pair_correlation_uncertainty(reference) rtol = 1.0e-14
            for shot_noise in (ShotNoise.None(), ShotNoise.Full())
                family = _family(e, model; shot_noise)
                family_ref = _family(reference, model; shot_noise)
                @test covariance(family, _Λ) ≈ covariance(family_ref, _Λ) rtol = 1.0e-12
                @test loglikelihood(likelihood(family, X), _Λ) ≈
                    loglikelihood(likelihood(family_ref, X), _Λ) rtol = 1.0e-12
            end
            noise_free = rand(Xoshiro(5), SyntheticMeasurement(e, spectrum))
            reference_draw = rand(Xoshiro(6), SyntheticMeasurement(reference, spectrum))
            @test length(noise_free.segment_counts) == e.num_segments
            @test noise_free.X == reference_draw.X
        end
    end

    @testset "CBC-only grid restrictions leave inference and fixed spectra unrestricted" begin
        network = Network([:H1, :L1])
        empty_segments = split_events_into_segments(NamedTuple[], [0, 0])
        toy_Λ = (; A = 1.0e-46, α = -2 / 3)
        restricted = (
            # Fractional Fourier modes per bin (0.15 s × 10 Hz = 1.5 modes)
            CrossCorrelationEstimator(
                network,
                30.0:10.0:50.0;
                num_segments = 2,
                segment_duration = 0.15,
            ),
            # Fewer than one Fourier mode per bin
            CrossCorrelationEstimator(
                network,
                30.0:10.0:50.0;
                num_segments = 2,
                segment_duration = 0.05,
            ),
        )
        for e in restricted
            @test_throws ArgumentError project_background(
                Xoshiro(1),
                e,
                empty_segments,
                TaylorF2(),
            )
            family = _family(e, _POWER_LAW)
            spectrum = _strain_psd(_POWER_LAW, GWBackground.frequencies(e), toy_Λ)
            measurement = rand(Xoshiro(1), SyntheticMeasurement(e, spectrum))
            X = measurement.X
            @test cross_correlation_vector(family, X) ≈ mean(family(toy_Λ)) rtol = 1.0e-12
            @test isfinite(loglikelihood(likelihood(family, measurement), toy_Λ))
        end
        whole = CrossCorrelationEstimator(
            network,
            30.0:10.0:50.0;
            num_segments = 2,
            segment_duration = 0.2,
        )
        @test project_background(
            Xoshiro(1),
            whole,
            empty_segments,
            TaylorF2(),
        ).segment_counts ==
            [0, 0]
    end

    @testset "simulation and inference share one estimator" begin
        model = _likelihood_model()
        frequencies = [30.0, 60.0]
        mask = Bool[1 0; 1 1; 0 1]
        estimator = CrossCorrelationEstimator(
            _DETECTORS,
            frequencies;
            num_segments = 50,
            segment_duration = 2.0e5,
        )
        spectrum = _strain_psd(model, frequencies, _Λ)
        injection = spectrum
        family = _family(estimator, model; mask)
        gaussian = family(_Λ)

        # Noise-free fixed power is the family mean on counted entries and Γ Sₕ on the full grid.
        noise_free = rand(MersenneTwister(7), SyntheticMeasurement(estimator, injection))
        @test GWBackground.frequencies(noise_free) == frequencies
        @test noise_free.X ≈ expected_cross_correlation(family, _Λ) rtol = 1.0e-13
        @test cross_correlation_vector(family, noise_free.X) ≈ mean(gaussian) rtol = 1.0e-13

        # Squared detector standard deviations are the counted detector variance.
        sigma = pair_correlation_uncertainty(estimator)
        counted_sigma = vec(permutedims(sigma))[findall(vec(permutedims(mask)))]
        @test diag(covariance_components(family, _Λ).detector) ≈
            counted_sigma.^2 rtol = 1.0e-14
        @test var(gaussian) ≈ counted_sigma.^2 rtol = 1.0e-14

        # Noisy fixed draws scatter about the family mean with the family's detector variance.
        noisy = SyntheticMeasurement(estimator, injection; detector_noise = true)
        rng = Xoshiro(2024)
        num_draws = 4000
        residuals = reduce(
            hcat,
            (
                cross_correlation_vector(family, rand(rng, noisy).X) .- mean(gaussian)
                for _ in 1:num_draws
            )
        )
        @test all(abs.(vec(sum(residuals; dims = 2)) ./ num_draws ./ counted_sigma) .< 0.1)
        @test vec(sum(abs2, residuals; dims = 2)) ./ num_draws ≈ counted_sigma.^2 rtol = 0.1

        # Measurements and their matrices bind to the same likelihood, which matches the family.
        measurement = rand(MersenneTwister(8), noisy)
        X = measurement.X
        for Λ in (_Λ, merge(_Λ, (; R₀ = 45.0)), merge(_Λ, (; H₀ = 72.0)))
            @test loglikelihood(likelihood(family, measurement), Λ) ==
                loglikelihood(likelihood(family, X), Λ)
            @test loglikelihood(likelihood(family, measurement), Λ) ≈
                logpdf(
                    family(Λ),
                    cross_correlation_vector(family, X),
                ) atol = 1.0e-12 rtol = 0
        end
        @test length(rand(MersenneTwister(9), gaussian)) == count(mask)

        # A shifted grid, other pairs and mismatched matrix shapes are rejected.
        shifted_estimator = CrossCorrelationEstimator(
            _DETECTORS,
            frequencies .+ 1.0;
            num_segments = 50,
            segment_duration = 2.0e5,
        )
        shifted = CrossCorrelationMeasurement(
            shifted_estimator,
            X,
            measurement.segment_counts,
        )
        @test_throws ArgumentError likelihood(family, shifted)
        @test_throws ArgumentError likelihood(
            family,
            select_network(measurement, Network([:H1, :L1])),
        )
        reordered = CrossCorrelationMeasurement(
            measurement.bands,
            reverse(detector_pairs(measurement)),
            X,
            copy(measurement.segment_counts),
        )
        @test_throws ArgumentError likelihood(family, reordered)
        @test_throws DimensionMismatch likelihood(family, X[1:2, :])
        @test_throws DimensionMismatch CrossCorrelationMeasurement(
            estimator,
            X[:, 1:1],
            [0],
        )

        # A CBC draw from the shared estimator binds to a family on the same grid.
        network = Network([:H1, :L1])
        grid = range(30.0; step = 10.0, length = 4)
        cbc_estimator = CrossCorrelationEstimator(
            network,
            grid;
            num_segments = 3,
            segment_duration = 4.0,
        )
        draw = simulate(
            Xoshiro(3),
            cbc_estimator,
            _likelihood_population(),
            TaylorF2();
            detector_noise = true,
        )
        cbc_family = _family(cbc_estimator, _POWER_LAW)
        toy_Λ = (; A = 1.0e-46, α = -2 / 3)
        @test GWBackground.frequencies(draw) == cbc_family.frequencies
        @test length(draw.segment_counts) == cbc_estimator.num_segments
        x = cross_correlation_vector(cbc_family, draw.X)
        @test loglikelihood(likelihood(cbc_family, draw), toy_Λ) ≈
            logpdf(cbc_family(toy_Λ), x) atol = 1.0e-12 rtol = 0
    end
end

@testitem "Gaussian family" setup = [
    SyntheticMeasurements,
    BackgroundModels,
    StokesReference,
    LikelihoodsSetup,
] begin
    @testset "Gaussian family expected signal, covariance components, and callables" begin
        model = _likelihood_model()
        frequencies = [30.0, 60.0]
        observation_time = 0.4
        none = _family(
            _likelihood_estimator(_DETECTORS, frequencies, observation_time),
            model,
        )
        full = _family(
            _likelihood_estimator(_DETECTORS, frequencies, observation_time),
            model;
            shot_noise = ShotNoise.Full(),
        )

        expected_fn = expected_cross_correlation(none)
        cov_fn = covariance(full)
        expected_mat = expected_cross_correlation(none, _Λ)
        @test size(expected_mat) == (3, 2)
        @test expected_fn(_Λ) == expected_mat
        @test expected_cross_correlation(full, _Λ) ≈ expected_mat

        spectrum = _strain_psd(model, frequencies, _Λ)
        signal = cross_correlation_vector(none, expected_mat)
        @test length(signal) == 6
        @test network_spectral_density_estimator(expected_mat, _DETECTORS, frequencies) ≈
            spectrum rtol = 1.0e-8

        none_comp = covariance_components(none, _Λ)
        @test keys(none_comp) == (:detector, :shot)
        @test iszero(none_comp.shot)
        @test none_comp.detector == covariance(none, _Λ)
        @test none_comp.detector + none_comp.shot == covariance(none, _Λ)

        full_comp = covariance_components(full, _Λ)
        @test keys(full_comp) == (:detector, :shot)
        @test full_comp.detector == none_comp.detector
        @test full_comp.detector + full_comp.shot ≈ covariance(full, _Λ) rtol = 1.0e-13
        @test cov_fn(_Λ) == covariance(full, _Λ)

        seconds = observation_time * JULIAN_YEAR_SEC
        overlaps = gl_stokes(_DETECTORS, frequencies, 64)
        moment = _second_moment(model, frequencies, _Λ)
        indices = [(pair, bin) for pair in 1:3 for bin in 1:2]
        connected = connected_stokes(overlaps)
        expected_shot = [
            NORMALIZED_ORF_SCALE^2 /
                seconds *
                connected[pair, bin, other, other_bin] *
                moment[bin, other_bin]
            for (pair, bin) in indices, (other, other_bin) in indices
        ]
        @test Matrix(full_comp.shot) ≈ expected_shot rtol = 1.0e-13

        no_mergers = covariance_components(full, merge(_Λ, (; R₀ = 0.0)))
        @test iszero(no_mergers.shot)
        @test no_mergers.detector + no_mergers.shot == no_mergers.detector
    end

    @testset "Gaussian family at Λ, amplitude weights, and ForwardDiff" begin
        model = _likelihood_model()
        frequencies = [30.0, 60.0]
        none = _family(_likelihood_estimator(_DETECTORS, frequencies, 1.0), model)
        full = _family(
            _likelihood_estimator(_DETECTORS, frequencies, 1.0),
            model;
            shot_noise = ShotNoise.Full(),
        )
        signal = cross_correlation_vector(none, expected_cross_correlation(none, _Λ))

        for corr in (none, full)
            d = corr(_Λ)
            @test d isa MvNormal
            @test mean(d) ≈ signal
            @test cov(d) ≈ covariance(corr, _Λ)
            draw = rand(MersenneTwister(42), d)
            @test length(draw) == 6
            @test isfinite(logpdf(d, draw))
        end

        weights = amplitude_weights(none, _Λ)
        @test amplitude_estimate(weights, signal) ≈ 1
        @test amplitude_variance(weights, covariance(none, _Λ)) ≈
            1 / sum(signal.^2 ./ diag(covariance(none, _Λ)))

        # Shot-noise dominance at high rate
        Λ_high = merge(_Λ, (; R₀ = 3.0e6))
        μ_high = cross_correlation_vector(full, expected_cross_correlation(full, Λ_high))
        observed = 1.3 .* μ_high
        @test !isapprox(
            logpdf(full(Λ_high), observed),
            logpdf(none(Λ_high), observed);
            rtol = 1.0e-3,
        )

        # ForwardDiff gradients on MonteCarlo and ImportanceSampling
        score(corr, Λ) = logpdf(corr(Λ), signal)
        for corr in (none, full)
            dR0 = ForwardDiff.derivative(r -> score(corr, merge(_Λ, (; R₀ = r))), 40.0)
            @test isfinite(dR0) && !iszero(dR0)
            dH₀ = ForwardDiff.derivative(h -> score(corr, merge(_Λ, (; H₀ = h))), 70.0)
            @test isfinite(dH₀) && !iszero(dH₀)
        end

        reweighted = _reweighted_model()
        for shot_noise in (ShotNoise.None(), ShotNoise.Full())
            corr = _family(
                _likelihood_estimator(_DETECTORS, frequencies, 1.0),
                reweighted;
                shot_noise,
            )
            obs_vec = 0.8 .*
                cross_correlation_vector(
                    corr,
                    expected_cross_correlation(corr, merge(_Λ, (; μ = 30.0))),
                )
            rscore(μ) = logpdf(corr(merge(_Λ, (; μ))), obs_vec)
            grad = ForwardDiff.derivative(rscore, 32.0)
            step = 1.0e-4
            finite = (rscore(32.0 + step) - rscore(32.0 - step)) / (2 * step)
            @test isfinite(grad)
            @test grad ≈ finite rtol = 1.0e-4
        end

        # The inspiral and a custom algorithm work with ShotNoise.None()
        inspiral = _inspiral_background(
            (z, Λ) -> Λ.R₀;
            minimum_redshift = 0.0,
            maximum_redshift = 1.0,
            minimum_component_mass = 10.0,
            maximum_component_mass = 30.0,
            num_redshift_nodes = 8,
        )
        insp_corr = _family(_likelihood_estimator(_DETECTORS, frequencies, 1.0), inspiral)
        @test isfinite(logpdf(insp_corr(_Λ), signal))

        toy_corr = _family(_likelihood_estimator(_DETECTORS, frequencies, 1.0), _POWER_LAW)
        @test isfinite(logpdf(toy_corr((; A = 1.0e-47, α = -2 / 3)), signal))
    end

    @testset "masks, out-of-band bins, and irregular pair selections" begin
        model = _likelihood_model()
        frequencies = [30.0, 60.0]
        mask = Bool[1 0; 1 1; 0 1]
        counted = findall(vec(permutedims(mask)))

        full_none = _family(_likelihood_estimator(_DETECTORS, frequencies, 1.0), model)
        full_shot = _family(
            _likelihood_estimator(_DETECTORS, frequencies, 1.0),
            model;
            shot_noise = ShotNoise.Full(),
        )
        masked_none = _family(
            _likelihood_estimator(_DETECTORS, frequencies, 1.0),
            model;
            mask,
        )
        masked_shot = _family(
            _likelihood_estimator(_DETECTORS, frequencies, 1.0),
            model;
            mask,
            shot_noise = ShotNoise.Full(),
        )

        @test analysis_mask(masked_none) == mask
        @test analysis_mask(masked_shot) == mask
        @test cross_correlation_vector(
            masked_none,
            expected_cross_correlation(masked_none, _Λ),
        ) ==
            cross_correlation_vector(
                full_none,
                expected_cross_correlation(full_none, _Λ),
            )[counted]
        @test diag(covariance(masked_none, _Λ)) == diag(covariance(full_none, _Λ))[counted]
        @test Matrix(covariance(masked_shot, _Λ)) ≈
            Matrix(covariance(full_shot, _Λ))[counted, counted] rtol = 1.0e-13

        matrix = [1.0 2.0; 3.0 4.0; 5.0 6.0]
        @test cross_correlation_vector(masked_none, matrix) == [1.0, 3.0, 4.0, 6.0]
        @test cross_correlation_vector(masked_shot, matrix) == [1.0, 3.0, 4.0, 6.0]
        @test_throws DimensionMismatch cross_correlation_vector(masked_none, ones(2, 3))

        # Vector mask
        band = _family(
            _likelihood_estimator(_DETECTORS, frequencies, 1.0),
            model;
            mask = [true, false],
        )
        @test analysis_mask(band) == Bool[1 0; 1 0; 1 0]
        @test analysis_mask(full_none) == trues(3, 2)

        # Out-of-band (infinite PSD) bins are dropped automatically
        oob_freqs = [1.0, 2.0, 3.0, 4.0, 5.0]
        sigma = pair_correlation_uncertainty(
            _DETECTORS,
            oob_freqs;
            observation_time = JULIAN_YEAR_SEC,
        )
        in_band = isfinite.(sigma)
        @test any(in_band) && !all(in_band)
        oob_corr = _family(_likelihood_estimator(_DETECTORS, oob_freqs, 1.0), _POWER_LAW)
        @test analysis_mask(oob_corr) == in_band
        @test diag(oob_corr.variance) ==
            vec(permutedims(sigma))[findall(vec(permutedims(in_band)))].^2
        @test all(isfinite, diag(oob_corr.variance))
    end

    @testset "distribution invalid preparation rejections" begin
        model = _likelihood_model()
        reweighted = _reweighted_model()
        inspiral = _inspiral_background(
            (z, Λ) -> Λ.R₀;
            minimum_redshift = 0.0,
            maximum_redshift = 1.0,
            minimum_component_mass = 10.0,
            maximum_component_mass = 30.0,
            num_redshift_nodes = 8,
        )
        frequencies = [30.0, 60.0]
        estimator = _likelihood_estimator(_DETECTORS, frequencies, 1.0)

        # Invalid mask (invalid networks and timing are rejected by CrossCorrelationEstimator)
        @test_throws DimensionMismatch _family(estimator, model; mask = [true])
        @test_throws DimensionMismatch _family(estimator, model; mask = trues(2, 2))
        @test_throws ArgumentError _family(estimator, model; mask = falses(2))

        # Spectrum-only algorithm + shot noise
        for shot_noise in (
                ShotNoise.Full(),
                ShotNoise.Fixed(_Λ),
                ShotNoise.Projected(_Λ; rank = 2),
            )
            @test_throws ArgumentError _family(estimator, inspiral; shot_noise)
            @test_throws ArgumentError _family(estimator, _POWER_LAW; shot_noise)
        end

        # ImportanceSampling + ShotNoise.Projected
        @test_throws ArgumentError _family(
            estimator,
            reweighted;
            shot_noise = ShotNoise.Projected(_Λ; rank = 2),
        )

        # Invalid rank (< 1, > N, non-integer)
        @test_throws ArgumentError ShotNoise.Projected(_Λ; rank = 1.5)
        @test_throws ArgumentError _family(
            estimator,
            model;
            shot_noise = ShotNoise.Projected(_Λ; rank = 0),
        )
        @test_throws ArgumentError _family(
            estimator,
            model;
            shot_noise = ShotNoise.Projected(_Λ; rank = 7),
        )
    end

    @testset "reusing one Gaussian family across multiple simulated datasets" begin
        model = _likelihood_model()
        frequencies = [30.0, 60.0]
        estimator = _likelihood_estimator(_DETECTORS, frequencies, 1.0)
        corr = _family(estimator, model; shot_noise = ShotNoise.Fixed(_Λ))
        spectrum_1 = _strain_psd(model, frequencies, _Λ)
        spectrum_2 = _strain_psd(model, frequencies, merge(_Λ, (; R₀ = 60.0)))
        m1 = rand(
            MersenneTwister(11),
            SyntheticMeasurement(estimator, spectrum_1; detector_noise = true),
        )
        m2 = rand(
            MersenneTwister(12),
            SyntheticMeasurement(estimator, spectrum_2; detector_noise = true),
        )
        v1 = cross_correlation_vector(corr, m1.X)
        v2 = cross_correlation_vector(corr, m2.X)
        @test v1 != v2
        @test isfinite(logpdf(corr(_Λ), v1))
        @test isfinite(logpdf(corr(_Λ), v2))
    end

    @testset "single-pass population evaluation per proposal" begin
        frequencies = [20.0, 40.0, 60.0]
        observation_time = 0.5
        num_nodes = 6
        rate_calls = Ref(0)
        factory_calls = Ref(0)
        scored_draws = Ref(0)

        catalog = ReferenceIntensityCatalog(;
            frequencies = [10.0, 30.0, 60.0, 120.0],
            intensity = hcat(fill(1.0e-46, 4), fill(4.0e-46, 4)),
            intrinsic = (mass_1 = [30.0, 36.0], mass_2 = [20.0, 29.0]),
            proposal = _flat_proposal(:mass_1, :mass_2),
            inclination = QuadrupolarInclination(),
            reference_redshift = 0.05,
            reference_distance = luminosity_distance(FlatLCDM(67.66, 0.3), 0.05),
        )
        counted_reweighted = _catalog_background(
            catalog;
            num_redshift_nodes = num_nodes,
            merger_rate = (z, Λ) -> (rate_calls[] += 1; Λ.R₀),
            minimum_redshift = 0.05,
            maximum_redshift = 1.0,
            intrinsic = function (Λ)
                factory_calls[] += 1
                score(m) = (scored_draws[] += 1; -0.5 * ((m - Λ.μ) / 2.0)^2)
                return Population(; mass_1 = _LogDensity(score), mass_2 = _FLAT)
            end,
        )
        counted_uniform = _catalog_background(
            catalog;
            num_redshift_nodes = num_nodes,
            merger_rate = (z, Λ) -> (rate_calls[] += 1; Λ.R₀),
            minimum_redshift = 0.05,
            maximum_redshift = 1.0,
        )
        Λ_rew = (; H₀ = 67.66, Ωₘ = 0.3, R₀ = 30.0, μ = 33.0)
        X = zeros(3, 3)

        for shot_noise in (ShotNoise.None(), ShotNoise.Full(), ShotNoise.Fixed(Λ_rew))
            corr = _family(
                _likelihood_estimator(_DETECTORS, frequencies, observation_time),
                counted_reweighted;
                shot_noise,
            )
            ℒ = likelihood(corr, X)

            rate_calls[] = 0
            factory_calls[] = 0
            scored_draws[] = 0
            loglikelihood(ℒ, Λ_rew)
            @test rate_calls[] == num_nodes
            @test factory_calls[] == 1
            @test scored_draws[] == 2

            rate_calls[] = 0
            factory_calls[] = 0
            scored_draws[] = 0
            GWBackground._evaluate_likelihood(ℒ, Λ_rew)
            @test rate_calls[] == num_nodes
            @test factory_calls[] == 1
            @test scored_draws[] == 2
        end

        corr_proj = _family(
            _likelihood_estimator(_DETECTORS, frequencies, observation_time),
            counted_uniform;
            shot_noise = ShotNoise.Projected(_Λ; rank = 2),
        )
        ℒ_proj = likelihood(corr_proj, X)
        rate_calls[] = 0
        loglikelihood(ℒ_proj, _Λ)
        @test rate_calls[] == num_nodes
        rate_calls[] = 0
        GWBackground._evaluate_likelihood(ℒ_proj, _Λ)
        @test rate_calls[] == num_nodes
    end
end

@testitem "shot-noise strategies" setup = [
    BackgroundModels,
    StokesReference,
    LikelihoodsSetup,
] begin
    @testset "ShotNoise.Fixed agrees with Full at Λ₀ while varying mean at Λ ≠ Λ₀" begin
        model = _likelihood_model()
        frequencies = [30.0, 60.0]
        mask = Bool[1 0; 1 1; 0 1]
        Λ₀ = merge(_Λ, (; R₀ = 3.0e6))
        variable = _family(
            _likelihood_estimator(_DETECTORS, frequencies, 1.0),
            model;
            mask,
            shot_noise = ShotNoise.Full(),
        )
        fixed = _family(
            _likelihood_estimator(_DETECTORS, frequencies, 1.0),
            model;
            mask,
            shot_noise = ShotNoise.Fixed(Λ₀),
        )
        @test analysis_mask(fixed) == mask
        @test cross_correlation_vector(fixed, [1.0 2.0; 3.0 4.0; 5.0 6.0]) ==
            [1.0, 3.0, 4.0, 6.0]

        μ₀ = cross_correlation_vector(variable, expected_cross_correlation(variable, Λ₀))
        data = 1.3 .* μ₀
        @test logpdf(fixed(Λ₀), data) ≈ logpdf(variable(Λ₀), data) rtol = 1.0e-12
        Σ₀ = covariance(fixed, Λ₀)
        @test Σ₀ ≈ covariance(variable, Λ₀) rtol = 1.0e-13

        Λ₁ = merge(Λ₀, (; R₀ = Λ₀.R₀ / 2))
        @test cross_correlation_vector(fixed, expected_cross_correlation(fixed, Λ₁)) ≈
            μ₀ / 2 rtol = 1.0e-13
        @test covariance(fixed, Λ₁) == Σ₀
        d₁ = fixed(Λ₁)
        @test mean(d₁) ≈ μ₀ / 2 rtol = 1.0e-13
        @test cov(d₁) ≈ Σ₀ rtol = 1.0e-13
        @test isfinite(logpdf(d₁, rand(MersenneTwister(1), d₁)))

        var_comp = covariance_components(variable, Λ₀)
        fix_comp = covariance_components(fixed, Λ₁)
        @test fix_comp.detector == var_comp.detector
        @test fix_comp.shot ≈ var_comp.shot rtol = 1.0e-13
        @test fix_comp.detector + fix_comp.shot ≈ Σ₀ rtol = 1.0e-13
        @test fixed.background isa GWBackground.BackgroundSpectrum
        @test variable.background isa GWBackground.BackgroundMoments

        # Dual-safe MvNormal at Λ ≠ Λ₀
        grad = ForwardDiff.derivative(
            r -> logpdf(fixed(merge(Λ₀, (; R₀ = r))), data),
            Λ₁.R₀,
        )
        @test isfinite(grad) && !iszero(grad)

        X = expected_cross_correlation(variable, Λ₁)
        ℒ = likelihood(fixed, X)
        ℒ_direct = GWBackground._direct_likelihood(fixed, X)
        score = logpdf(d₁, cross_correlation_vector(fixed, X))
        covariance(fixed, Λ₁)[1, 1] *= 2
        fix_comp.detector[1, 1] *= 2
        cov(d₁).mat[1, 1] *= 2
        cov(d₁).chol.factors[1, 1] *= 2
        @test covariance(fixed, Λ₁) == Σ₀
        @test covariance_components(fixed, Λ₁).detector == var_comp.detector
        @test loglikelihood(ℒ, Λ₁) ≈ score atol = 1.0e-12 rtol = 0
        @test loglikelihood(ℒ_direct, Λ₁) ≈ score atol = 1.0e-12 rtol = 0
    end

    @testset "ShotNoise.Projected on a pair-specific mask and full-rank equivalence" begin
        frequencies = [30.0, 60.0, 90.0]
        model = _projection_catalog(; distance_ratio = _modified_propagation)
        mask = Bool[1 0 1; 0 1 1; 1 1 0]
        Λ₀ = merge(_Λ, (; γ = 1.6, Ξ₀ = 1.0, n = 2.0))
        Λ = merge(Λ₀, (; H₀ = 72.0, R₀ = 35.0, γ = 2.3, Ξ₀ = 0.92))

        full = _family(
            _likelihood_estimator(_DETECTORS, frequencies, 1.0),
            model;
            mask,
            shot_noise = ShotNoise.Full(),
        )
        projected(rank) = _family(
            _likelihood_estimator(_DETECTORS, frequencies, 1.0),
            model;
            mask,
            shot_noise = ShotNoise.Projected(Λ₀; rank),
        )
        corr = projected(2)
        @test corr.background isa GWBackground.BackgroundSpectrum
        @test analysis_mask(corr) == mask
        @test cross_correlation_vector(corr, [1 2 3; 4 5 6; 7 8 9]) == [1, 3, 5, 6, 7, 8]

        N_mat = Diagonal(diag(covariance_components(full, Λ₀).detector))
        std = sqrt.(diag(N_mat))
        D = Diagonal(inv.(std))
        A₀ = D * (covariance(full, Λ₀) - N_mat) * D
        A = D * (covariance(full, Λ) - N_mat) * D
        U = eigen(Symmetric(A₀)).vectors[:, end:-1:(end - 1)]
        P = U * U'
        expected_cov = Symmetric(N_mat + Diagonal(std) * P * A * P * Diagonal(std))

        μ = cross_correlation_vector(corr, expected_cross_correlation(corr, Λ))
        data = μ + std .* [0.3, -0.6, 1.0, 1.4, -1.5, 0.7]
        @test μ ≈
            cross_correlation_vector(
                full,
                expected_cross_correlation(full, Λ),
            ) rtol = 1.0e-13
        @test covariance(corr, Λ) ≈ expected_cov rtol = 1.0e-12
        comp = covariance_components(corr, Λ)
        @test comp.detector + comp.shot ≈ expected_cov rtol = 1.0e-12
        comp.detector[1, 1] *= 2
        @test covariance_components(corr, Λ).detector == N_mat
        @test !isapprox(covariance(corr, Λ), covariance(corr, Λ₀); rtol = 1.0e-3)

        d = corr(Λ)
        reference = MvNormal(μ, expected_cov)
        @test cov(d) ≈ expected_cov rtol = 1.0e-12
        @test var(d) ≈ diag(expected_cov) rtol = 1.0e-12
        @test mean(d) ≈ μ rtol = 1.0e-13
        @test logpdf(d, data) ≈ logpdf(reference, data) atol = 1.0e-12 rtol = 0
        @test logpdf(d, μ) ≈
            -0.5 * (length(μ) * log(2π) + sum(log, diag(N_mat)) + logdet(I + U' * A * U))
        @test logpdf(d, hcat(μ, data)) ≈ logpdf(reference, hcat(μ, data))
        @test isfinite(logpdf(d, rand(MersenneTwister(3), d)))
        @test size(rand(MersenneTwister(3), d, 4)) == (length(data), 4)

        full_rank = projected(count(mask))
        @test covariance(full_rank, Λ) ≈ covariance(full, Λ) rtol = 1.0e-12
        parameters(x) = merge(Λ, (; H₀ = x[1], γ = x[2], Ξ₀ = x[3]))
        score(c, x) = logpdf(c(parameters(x)), data)
        x = [Λ.H₀, Λ.γ, Λ.Ξ₀]
        @test score(full_rank, x) ≈ score(full, x) atol = 1.0e-12 rtol = 0
        @test ForwardDiff.gradient(y -> score(full_rank, y), x) ≈
            ForwardDiff.gradient(y -> score(full, y), x) rtol = 1.0e-10
    end

    @testset "physical shot-noise components" begin
        model = _projection_catalog(; distance_ratio = _modified_propagation)
        Λ = merge(_Λ, (; γ = 2.3, Ξ₀ = 0.92, n = 2.0))
        kwargs = (; num_segments = 1, segment_duration = 0.4 * JULIAN_YEAR_SEC)
        wide = vcat(
            CrossCorrelationEstimator(_DETECTORS, [30.0, 40.0]; kwargs...),
            CrossCorrelationEstimator(_DETECTORS, [60.0, 80.0]; kwargs...),
        )
        mask = Bool[1 0 1 1; 1 1 0 1; 0 1 1 1]
        for mask_choice in (nothing, mask)
            full = _family(wide, model; mask = mask_choice, shot_noise = ShotNoise.Full())
            parts = _shot_noise_components(wide, model, Λ; mask = mask_choice)
            @test keys(parts) == (:count, :intensity, :linear, :circular)
            shot = Matrix(covariance_components(full, Λ).shot)
            total = Matrix(parts.count) +
                Matrix(parts.intensity) +
                Matrix(parts.linear) +
                Matrix(parts.circular)
            @test total ≈ shot rtol = 1.0e-10
            @test all(p -> size(p) == size(shot), parts)
            @test keys(covariance_components(full, Λ)) == (:detector, :shot)
            @test Matrix(covariance(full, Λ)) ≈
                Matrix(covariance_components(full, Λ).detector) + shot

            # Analytic terms for a cross-band entry.
            freqs = GWBackground.frequencies(wide)
            T = kwargs.segment_duration
            stokes = gl_stokes(_DETECTORS, freqs, 64)
            M = _second_moment(model, freqs, Λ)
            rate = _total_rate(model, Λ)
            μ = cross_correlation_vector(full, expected_cross_correlation(full, Λ))
            # Build an independent dense Gaussian from direct angular integration.
            entries = [fldmod1(i, length(freqs)) for i in full.index]
            K = connected_stokes(stokes)
            direct = [
                NORMALIZED_ORF_SCALE^2 / T * K[p, i, r, j] * M[i, j]
                for (p, i) in entries, (r, j) in entries
            ]
            @test shot ≈ direct rtol = 1.0e-11
            reference = MvNormal(
                μ,
                Symmetric(covariance_components(full, Λ).detector + direct),
            )
            data = rand(MersenneTwister(190), reference)
            @test logpdf(full(Λ), data) ≈ logpdf(reference, data) atol = 1.0e-10 rtol = 0
            flat_index = full.index
            row = findfirst(==(6), flat_index)     # pair 2, frequency 2
            column = findfirst(==(11), flat_index) # pair 3, frequency 3 (second band)
            @test row !== nothing && column !== nothing
            scale = NORMALIZED_ORF_SCALE^2 / T
            @test parts.count[row, column] ≈ μ[row] * μ[column] / (rate * T) rtol = 1.0e-10
            direct_ii = scale * stokes.II[2, 2, 3, 3] * M[2, 3]
            @test parts.intensity[row, column] ≈
                direct_ii - μ[row] * μ[column] / (rate * T) rtol = 1.0e-8
            @test parts.linear[row, column] ≈
                scale * stokes.linear[2, 2, 3, 3] / 71 * M[2, 3] rtol = 1.0e-10
            @test parts.circular[row, column] ≈
                scale * (69 / 71) * stokes.VV[2, 2, 3, 3] * M[2, 3] rtol = 1.0e-10
            @test parts.count[row, column] != 0
        end

        none = _shot_noise_components(wide, model, merge(Λ, (; R₀ = 0.0)); mask)
        @test all(iszero, Matrix(none.count)) && all(iszero, Matrix(none.intensity))
        @test all(iszero, Matrix(none.linear)) && all(iszero, Matrix(none.circular))
        @test size(none.count) == (count(mask), count(mask))
    end
end

@testitem "inclination model in predictions and shot noise" setup = [
    SyntheticMeasurements,
    BackgroundModels,
    LikelihoodsSetup,
] begin
    @testset "every inclination factor comes from the catalog model" begin
        Λ = merge(_Λ, (; γ = 2.3, μ = 33.0))
        frequencies = [30.0, 45.0, 60.0]
        estimator = _likelihood_estimator(_DETECTORS, frequencies, 0.4)
        new = GWBackground.inclination_moments(_DistinctInclination())
        mean_ratio = new.mean / (2 / 5)
        square_ratio = new.mean_square / (71 / 315)

        for intrinsic in (nothing, _gaussian_target(5.0))
            quadrupolar = _projection_catalog(; intrinsic)
            distinct = _projection_catalog(;
                intrinsic,
                inclination = _DistinctInclination(),
            )
            @test GWBackground.inclination(distinct.algorithm) === _DistinctInclination()
            @test _strain_psd(distinct, frequencies, Λ) ≈
                mean_ratio .* _strain_psd(quadrupolar, frequencies, Λ)
            @test _second_moment(distinct, frequencies, Λ) ≈
                square_ratio .* _second_moment(quadrupolar, frequencies, Λ)

            old = _shot_noise_components(estimator, quadrupolar, Λ)
            parts = _shot_noise_components(estimator, distinct, Λ)
            @test parts.count ≈ mean_ratio^2 .* old.count
            @test parts.count + parts.intensity ≈
                square_ratio .* (old.count + old.intensity)
            @test parts.linear ≈ square_ratio * new.linear_weight * 71 .* old.linear
            @test parts.circular ≈
                square_ratio * new.circular_weight * (71 / 69) .* old.circular

            shot = sum(Matrix, values(parts))
            family(shot_noise) = _family(estimator, distinct; shot_noise)
            full = family(ShotNoise.Full())
            fixed = family(ShotNoise.Fixed(Λ))
            @test covariance_components(full, Λ).shot ≈ shot
            @test covariance_components(fixed, Λ).shot ≈ shot
            isnothing(intrinsic) || continue
            projected = family(ShotNoise.Projected(Λ; rank = length(full.index)))
            @test covariance_components(projected, Λ).shot ≈ shot
            @test mean(projected(Λ)) ≈ mean(full(Λ))
        end
    end
end

@testitem "bound likelihoods" setup = [
    SyntheticMeasurements,
    BackgroundModels,
    LikelihoodsSetup,
] begin
    @testset "QR mean compression resolves a small residual near a large signal" begin
        W = 1.0e8 .* [1.0 0.0; 0.0 1.0; 1.0 1.0; 1.0 -1.0]
        a = [2.0, 3.0]
        b = W * a + [0.002, -0.003, 0.005, -0.004]
        mean = GWBackground._compress_mean(W, b)
        @test GWBackground._residual_norm2(mean, a) ≈ sum(abs2, b - W * a) rtol = 1.0e-4
    end

    @testset "likelihood and loglikelihood match family logpdf and gradients" begin
        frequencies = [20.0, 45.0, 70.0]
        observation_time = 0.5
        mask = [true, false, true]
        pair_mask = Bool[true false true; true true false; false true true]

        uniform_bg = _projection_catalog()
        reweighted_bg = _reweighted_model()
        inspiral_bg = _inspiral_background(
            (z, Λ) -> Λ.R₀;
            minimum_redshift = 0.05,
            maximum_redshift = 1.0,
            minimum_component_mass = 5.0,
            maximum_component_mass = 50.0,
            num_redshift_nodes = 16,
        )
        toy_bg = _POWER_LAW

        Λ_uniform = (; H₀ = 67.66, Ωₘ = 0.3, R₀ = 30.0, γ = 2.0)
        Λ_reweighted = (; H₀ = 67.66, Ωₘ = 0.3, R₀ = 30.0, μ = 33.0)
        Λ_inspiral = (; H₀ = 67.66, Ωₘ = 0.3, R₀ = 30.0)
        Λ_toy = (; A = 1.0e-46, α = -2.3)

        # MonteCarlo × all 4 ShotNoise strategies, including masked data
        for (label, shot_noise, active_mask) in (
                ("None", ShotNoise.None(), nothing),
                ("None masked", ShotNoise.None(), pair_mask),
                ("Full", ShotNoise.Full(), nothing),
                ("Full masked", ShotNoise.Full(), mask),
                ("Fixed", ShotNoise.Fixed(Λ_uniform), pair_mask),
                ("Projected", ShotNoise.Projected(Λ_uniform; rank = 2), pair_mask),
            )
            estimator = _likelihood_estimator(_DETECTORS, frequencies, observation_time)
            corr = _family(estimator, uniform_bg; mask = active_mask, shot_noise)
            injection = _strain_psd(uniform_bg, frequencies, Λ_uniform)
            sim = rand(
                MersenneTwister(101),
                SyntheticMeasurement(estimator, injection; detector_noise = true),
            )
            X = sim.X
            x = cross_correlation_vector(corr, X)

            ℒ = likelihood(corr, X)
            ℒ_ref = GWBackground._direct_likelihood(corr, X)
            eval = GWBackground._evaluate_likelihood(ℒ, Λ_uniform)
            ref_score = logpdf(corr(Λ_uniform), x)

            @test loglikelihood(ℒ, Λ_uniform) ≈ ref_score rtol = 1.0e-13
            @test loglikelihood(likelihood(corr, sim), Λ_uniform) ==
                loglikelihood(ℒ, Λ_uniform)
            @test loglikelihood(ℒ_ref, Λ_uniform) ≈ ref_score rtol = 1.0e-13
            @test eval.loglikelihood ≈ ref_score rtol = 1.0e-13
            @test eval.observer_merger_rate ≈ _total_rate(uniform_bg, Λ_uniform)
            @test eval.importance_relative_ess == 1.0

            grad_ll = ForwardDiff.gradient(
                θ -> loglikelihood(ℒ, (; H₀ = θ[1], Ωₘ = 0.3, R₀ = θ[2], γ = θ[3])),
                [Λ_uniform.H₀, Λ_uniform.R₀, Λ_uniform.γ],
            )
            grad_ref = ForwardDiff.gradient(
                θ -> logpdf(corr((; H₀ = θ[1], Ωₘ = 0.3, R₀ = θ[2], γ = θ[3])), x),
                [Λ_uniform.H₀, Λ_uniform.R₀, Λ_uniform.γ],
            )
            @test grad_ll ≈ grad_ref rtol = 1.0e-11
        end

        # ImportanceSampling × supported ShotNoise (None, Full, Fixed)
        rew_freqs = [20.0, 40.0, 60.0]
        for shot_noise in (
                ShotNoise.None(),
                ShotNoise.Full(),
                ShotNoise.Fixed(Λ_reweighted),
            )
            estimator = _likelihood_estimator(_DETECTORS, rew_freqs, observation_time)
            corr = _family(estimator, reweighted_bg; mask = pair_mask, shot_noise)
            injection = _strain_psd(reweighted_bg, rew_freqs, Λ_reweighted)
            sim = rand(
                MersenneTwister(102),
                SyntheticMeasurement(estimator, injection; detector_noise = true),
            )
            X = sim.X
            x = cross_correlation_vector(corr, X)
            ℒ = likelihood(corr, X)
            eval = GWBackground._evaluate_likelihood(ℒ, Λ_reweighted)
            ref_score = logpdf(corr(Λ_reweighted), x)

            @test loglikelihood(ℒ, Λ_reweighted) ≈ ref_score rtol = 1.0e-13
            @test loglikelihood(likelihood(corr, sim), Λ_reweighted) ==
                loglikelihood(ℒ, Λ_reweighted)
            @test eval.observer_merger_rate ≈ _total_rate(reweighted_bg, Λ_reweighted)
            @test eval.importance_relative_ess ≈ _expected_ess(reweighted_bg, Λ_reweighted)

            grad_ll = ForwardDiff.gradient(
                θ -> loglikelihood(ℒ, (; H₀ = θ[1], Ωₘ = 0.3, R₀ = θ[2], μ = θ[3])),
                [Λ_reweighted.H₀, Λ_reweighted.R₀, Λ_reweighted.μ],
            )
            grad_ref = ForwardDiff.gradient(
                θ -> logpdf(corr((; H₀ = θ[1], Ωₘ = 0.3, R₀ = θ[2], μ = θ[3])), x),
                [Λ_reweighted.H₀, Λ_reweighted.R₀, Λ_reweighted.μ],
            )
            @test grad_ll ≈ grad_ref rtol = 1.0e-11
        end

        # InspiralApproximation and a minimal custom algorithm (ShotNoise.None)
        for (bg, Λ_bg, extract, θ0) in (
                (
                    inspiral_bg,
                    Λ_inspiral,
                    θ -> (; H₀ = θ[1], Ωₘ = θ[2], R₀ = θ[3]),
                    [67.66, 0.3, 30.0],
                ),
                (toy_bg, Λ_toy, θ -> (; A = θ[1], α = θ[2]), [1.0e-46, -2.3]),
            )
            estimator = _likelihood_estimator(_DETECTORS, frequencies, observation_time)
            corr = _family(estimator, bg; mask = pair_mask)
            injection = _strain_psd(bg, frequencies, Λ_bg)
            sim = rand(
                MersenneTwister(103),
                SyntheticMeasurement(estimator, injection; detector_noise = true),
            )
            X = sim.X
            x = cross_correlation_vector(corr, X)
            ℒ = likelihood(corr, X)
            eval = GWBackground._evaluate_likelihood(ℒ, Λ_bg)
            ref_score = logpdf(corr(Λ_bg), x)

            @test loglikelihood(ℒ, Λ_bg) ≈ ref_score rtol = 1.0e-13
            @test loglikelihood(likelihood(corr, sim), Λ_bg) == loglikelihood(ℒ, Λ_bg)
            @test eval.observer_merger_rate === nothing
            @test eval.importance_relative_ess === nothing
            @test ForwardDiff.gradient(θ -> loglikelihood(ℒ, extract(θ)), θ0) ≈
                ForwardDiff.gradient(θ -> logpdf(corr(extract(θ)), x), θ0) rtol = 1.0e-12
        end
    end

    @testset "likelihood rejection semantics, error propagation, and data validation" begin
        frequencies = [20.0, 45.0, 70.0]
        observation_time = 0.5
        X = zeros(3, 3)

        # Nonfinite merger rate -> -Inf
        uniform_bg = _projection_catalog()
        corr_none = _family(
            _likelihood_estimator(_DETECTORS, frequencies, observation_time),
            uniform_bg,
        )
        ℒ_none = likelihood(corr_none, X)
        @test loglikelihood(ℒ_none, (; H₀ = 67.66, Ωₘ = 0.3, R₀ = NaN, γ = 2.0)) == -Inf
        @test loglikelihood(ℒ_none, (; H₀ = 67.66, Ωₘ = 0.3, R₀ = Inf, γ = 2.0)) == -Inf

        # Non-PD covariance -> -Inf without throwing PosDefException
        Λ_base = (; H₀ = 67.66, Ωₘ = 0.3, R₀ = 30.0, γ = 2.0)
        for shot_noise in (ShotNoise.Full(), ShotNoise.Projected(Λ_base; rank = 2))
            corr = _family(
                _likelihood_estimator(_DETECTORS, frequencies, observation_time),
                uniform_bg;
                shot_noise,
            )
            ℒ = likelihood(corr, X)
            @test loglikelihood(ℒ, (; H₀ = 67.66, Ωₘ = 0.3, R₀ = -1.0e30, γ = 2.0)) == -Inf
        end

        # ImportanceSampling: NaN/+Inf log weights -> -Inf, all -Inf log weights -> finite score with ESS == 0.0
        catalog = ReferenceIntensityCatalog(;
            frequencies = [10.0, 30.0, 60.0, 120.0],
            intensity = hcat(fill(1.0e-46, 4), fill(4.0e-46, 4)),
            intrinsic = (mass_1 = [30.0, 36.0], mass_2 = [20.0, 29.0]),
            proposal = _flat_proposal(:mass_1, :mass_2),
            inclination = QuadrupolarInclination(),
            reference_redshift = 0.05,
            reference_distance = luminosity_distance(FlatLCDM(67.66, 0.3), 0.05),
        )
        flagged_bg = _catalog_background(
            catalog;
            num_redshift_nodes = 6,
            merger_rate = (z, Λ) -> Λ.R₀,
            minimum_redshift = 0.05,
            maximum_redshift = 1.0,
            intrinsic = Λ -> Population(; mass_1 = _LogDensity(_ -> Λ.w), mass_2 = _FLAT),
        )
        rew_freqs = [20.0, 40.0, 60.0]
        for shot_noise in (
                ShotNoise.None(),
                ShotNoise.Full(),
                ShotNoise.Fixed((; H₀ = 67.66, Ωₘ = 0.3, R₀ = 30.0, w = 0.0)),
            )
            corr = _family(
                _likelihood_estimator(_DETECTORS, rew_freqs, observation_time),
                flagged_bg;
                shot_noise,
            )
            ℒ = likelihood(corr, X)
            @test loglikelihood(ℒ, (; H₀ = 67.66, Ωₘ = 0.3, R₀ = 30.0, w = NaN)) == -Inf
            @test loglikelihood(ℒ, (; H₀ = 67.66, Ωₘ = 0.3, R₀ = 30.0, w = Inf)) == -Inf
            zero_ess = GWBackground._evaluate_likelihood(
                ℒ,
                (; H₀ = 67.66, Ωₘ = 0.3, R₀ = 30.0, w = -Inf),
            )
            @test isfinite(zero_ess.loglikelihood)
            @test zero_ess.importance_relative_ess == 0.0
        end

        # Programming errors inside merger_rate or a target density propagate untouched
        bad_rate_bg = _catalog_background(
            catalog;
            num_redshift_nodes = 6,
            merger_rate = (z, Λ) -> Λ.missing_field,
            minimum_redshift = 0.05,
            maximum_redshift = 1.0,
        )
        ℒ_bad_rate = likelihood(
            _family(
                _likelihood_estimator(_DETECTORS, rew_freqs, observation_time),
                bad_rate_bg,
            ),
            X,
        )
        @test_throws FieldError loglikelihood(ℒ_bad_rate, _Λ)

        bounds_rate_bg = _catalog_background(
            catalog;
            num_redshift_nodes = 6,
            merger_rate = (z, Λ) -> [1.0][2],
            minimum_redshift = 0.05,
            maximum_redshift = 1.0,
        )
        ℒ_bounds = likelihood(
            _family(
                _likelihood_estimator(_DETECTORS, rew_freqs, observation_time),
                bounds_rate_bg,
            ),
            X,
        )
        @test_throws BoundsError loglikelihood(ℒ_bounds, _Λ)

        bad_logprob_bg = _catalog_background(
            catalog;
            num_redshift_nodes = 6,
            merger_rate = (z, Λ) -> Λ.R₀,
            minimum_redshift = 0.05,
            maximum_redshift = 1.0,
            intrinsic = Λ -> Population(;
                mass_1 = _LogDensity(_ -> [1.0][2]),
                mass_2 = _FLAT,
            ),
        )
        ℒ_bad_lp = likelihood(
            _family(
                _likelihood_estimator(_DETECTORS, rew_freqs, observation_time),
                bad_logprob_bg,
            ),
            X,
        )
        @test_throws BoundsError loglikelihood(ℒ_bad_lp, _Λ)

        # Reuse one Gaussian family across X₁, X₂, and reject nonfinite counted data
        corr_reuse = _family(
            _likelihood_estimator(_DETECTORS, frequencies, observation_time),
            uniform_bg;
            mask = [true, false, true],
        )
        X1 = ones(3, 3)
        X2 = 2.0 .* ones(3, 3)
        ℒ1 = likelihood(corr_reuse, X1)
        ℒ2 = likelihood(corr_reuse, X2)
        @test loglikelihood(ℒ1, Λ_base) != loglikelihood(ℒ2, Λ_base)

        X_nan_counted = copy(X1)
        X_nan_counted[1, 1] = NaN
        @test_throws ArgumentError likelihood(corr_reuse, X_nan_counted)
        @test_throws ArgumentError GWBackground._direct_likelihood(
            corr_reuse,
            X_nan_counted,
        )

        X_inf_counted = copy(X1)
        X_inf_counted[2, 3] = Inf
        @test_throws ArgumentError likelihood(corr_reuse, X_inf_counted)

        # Nonfinite uncounted (masked-out) entries do not throw and do not affect loglikelihood
        X_nan_masked = copy(X1)
        X_nan_masked[:, 2] .= NaN
        @test loglikelihood(likelihood(corr_reuse, X_nan_masked), Λ_base) ==
            loglikelihood(ℒ1, Λ_base)
    end
end

@testitem "custom spectra, amplitude weights and composed bands" setup = [
    BackgroundModels,
    StokesReference,
    LikelihoodsSetup,
] begin
    @testset "Custom spectra are validated against counted cross-power bins" begin
        frequencies = [30.0, 60.0]
        family = _family(
            _likelihood_estimator(_DETECTORS, frequencies, 1.0),
            _custom_background(_SpectrumToy());
            mask = [true, false],
        )
        X = zeros(3, 2)
        x = cross_correlation_vector(family, X)
        ℒ = likelihood(family, X)
        Λ_masked = (; spectrum = [1.0e-48, NaN])
        Λ_counted = (; spectrum = [NaN, 1.0e-48])
        Λ_short = (; spectrum = [1.0e-48])
        d = family(Λ_masked)

        @test isfinite(loglikelihood(ℒ, Λ_masked))
        @test loglikelihood(ℒ, Λ_masked) ≈ logpdf(d, x) rtol = 1.0e-13
        @test loglikelihood(ℒ, Λ_counted) == -Inf
        @test_throws DimensionMismatch expected_cross_correlation(family, Λ_short)
        @test_throws DimensionMismatch family(Λ_short)
        @test_throws DimensionMismatch loglikelihood(ℒ, Λ_short)

        Σ = covariance(family, Λ_masked)
        covariance(family, Λ_masked)[1, 1] *= 2
        covariance_components(family, Λ_masked).detector[1, 1] *= 2
        cov(d).diag[1] *= 2
        @test covariance(family, Λ_masked) == Σ
    end

    @testset "amplitude weights solve the dense system for every strategy" begin
        frequencies = [30.0, 60.0, 90.0]
        model = _projection_catalog(; distance_ratio = _modified_propagation)
        mask = Bool[1 0 1; 0 1 1; 1 1 0]
        Λ₀ = merge(_Λ, (; γ = 1.6, Ξ₀ = 1.0, n = 2.0))
        Λ = merge(Λ₀, (; H₀ = 72.0, R₀ = 35.0, γ = 2.3, Ξ₀ = 0.92))
        strategies = (
            ShotNoise.None(),
            ShotNoise.Full(),
            ShotNoise.Fixed(Λ₀),
            ShotNoise.Projected(Λ₀; rank = 3),
        )
        for shot_noise in strategies
            family = _family(
                _likelihood_estimator(_DETECTORS, frequencies, 1.0),
                model;
                mask,
                shot_noise,
            )
            μ = cross_correlation_vector(family, expected_cross_correlation(family, Λ))
            Σ = Matrix(covariance(family, Λ))
            w = amplitude_weights(family, Λ)
            reference = Σ \ μ / (μ' * (Σ \ μ))
            @test w ≈ reference rtol = 1.0e-8
            @test amplitude_estimate(w, μ) ≈ 1
            @test amplitude_variance(w, Σ) ≈ 1 / (μ' * (Σ \ μ)) rtol = 1.0e-8
            @test amplitude_weights(μ, Σ) ≈ reference rtol = 1.0e-8
            @test amplitude_weights(μ, Symmetric(Σ)) ≈ reference rtol = 1.0e-8
            @test amplitude_weights(μ, Diagonal(diag(Σ))) ≈
                (μ ./ diag(Σ)) ./ sum(abs2, μ ./ sqrt.(diag(Σ))) rtol = 1.0e-8
        end

        @test_throws DimensionMismatch amplitude_weights(ones(3), ones(2, 2))
        @test_throws ArgumentError amplitude_weights(zeros(2), Matrix(1.0I, 2, 2))
        @test_throws ArgumentError amplitude_weights([1.0, 1.0], [1.0 0.0; 0.0 -1.0])
    end

    @testset "joint Gaussian over composed bands" begin
        model = _projection_catalog(; distance_ratio = _modified_propagation)
        Λ₀ = merge(_Λ, (; γ = 1.6, Ξ₀ = 1.0, n = 2.0))
        Λ = merge(Λ₀, (; H₀ = 72.0, R₀ = 35.0, γ = 2.3, Ξ₀ = 0.92))
        kwargs = (; num_segments = 1, segment_duration = 0.4 * JULIAN_YEAR_SEC)
        whole = CrossCorrelationEstimator(_DETECTORS, [30.0, 40.0, 50.0, 60.0]; kwargs...)
        split = vcat(
            CrossCorrelationEstimator(_DETECTORS, [30.0, 40.0]; kwargs...),
            CrossCorrelationEstimator(_DETECTORS, [50.0, 60.0]; kwargs...),
        )
        mask = Bool[1 0 1 1; 1 1 0 1; 0 1 1 1]
        strategies = (
            ShotNoise.None(),
            ShotNoise.Full(),
            ShotNoise.Fixed(Λ₀),
            ShotNoise.Projected(Λ₀; rank = 3),
        )
        for shot_noise in strategies
            a = _family(whole, model; mask, shot_noise)
            b = _family(split, model; mask, shot_noise)
            @test mean(a(Λ)) ≈ mean(b(Λ)) rtol = 1.0e-12
            @test Matrix(covariance(a, Λ)) ≈ Matrix(covariance(b, Λ)) rtol = 1.0e-10
            x = mean(a(Λ)) .+ 1.0e-48 .* collect(1.0:count(mask))
            flat = zeros(12)
            flat[a.index] .= x
            matrix = permutedims(reshape(flat, 4, 3))
            @test loglikelihood(likelihood(a, matrix), Λ) ≈
                loglikelihood(likelihood(b, matrix), Λ) rtol = 1.0e-10
        end

        # Unequal widths: detector variance scales with each band's own width and the
        # cross-band block is the connected Stokes kernel times the raw second moment.
        wide = vcat(
            CrossCorrelationEstimator(_DETECTORS, [30.0, 40.0]; kwargs...),
            CrossCorrelationEstimator(_DETECTORS, [60.0, 80.0]; kwargs...),
        )
        freqs = GWBackground.frequencies(wide)
        family = _family(wide, model; shot_noise = ShotNoise.Full())
        T = kwargs.segment_duration
        components = covariance_components(family, Λ)
        widths = [10.0, 10.0, 20.0, 20.0]
        for (p, (first, second)) in enumerate(detector_pairs(_DETECTORS)), i in 1:4
            Sa = _DETECTORS[first].psd(freqs[i]; outside = :inf)
            Sb = _DETECTORS[second].psd(freqs[i]; outside = :inf)
            expected = NORMALIZED_ORF_SCALE^2 * Sa * Sb / (2 * T * widths[i])
            @test components.detector[(p - 1) * 4 + i, (p - 1) * 4 + i] ≈
                expected rtol = 1.0e-10
        end
        stokes = gl_stokes(_DETECTORS, freqs, 64)
        K = connected_stokes(stokes)
        M = _second_moment(model, freqs, Λ)
        # pair 1 at the first band's bin 2 versus pair 2 at the second band's bin 3
        row, column = (1 - 1) * 4 + 2, (2 - 1) * 4 + 3
        direct = NORMALIZED_ORF_SCALE^2 * K[1, 2, 2, 3] * M[2, 3] / T
        @test direct != 0
        @test Matrix(components.shot)[row, column] ≈ direct rtol = 1.0e-10
        @test Matrix(covariance(family, Λ))[row, column] ≈ direct rtol = 1.0e-10
    end
end

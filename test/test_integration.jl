using TestItems

@testsnippet IntegrationSetup begin
    using Hubble: FlatLCDM, luminosity_distance
    using Distributions: Uniform, logpdf
    using LinearAlgebra: Symmetric, dot, logdet
    using Random: Xoshiro
    using ForwardDiff: ForwardDiff
    using GWBackground:
        CrossCorrelationEstimator,
        CrossCorrelationMeasurement,
        GWBackground,
        Network,
        QuadrupolarInclination,
        ReferenceIntensityCatalog,
        ShotNoise,
        _direct_likelihood,
        amplitude_estimate,
        amplitude_weights,
        covariance,
        covariance_components,
        cross_correlation_vector,
        detector_pairs,
        expected_cross_correlation,
        gwbackground_turing_model,
        likelihood,
        loglikelihood,
        select_network,
        simulate
    using JLD2: JLD2
    using PhenomWaveforms: TaylorF2
    using GWDistributions: JULIAN_YEAR_SEC

    const _Λ = (; H₀ = 67.66, Ωₘ = 0.3, R₀ = 30.0)

    # One effective segment spanning `observation_time` Julian years.
    function _integration_estimator(network, frequencies, observation_time)
        return CrossCorrelationEstimator(
            network,
            frequencies;
            num_segments = 1,
            segment_duration = observation_time * JULIAN_YEAR_SEC,
        )
    end
    using Turing
    using Turing: DynamicPPL
end

@testitem "end-to-end inference from a stored measurement" setup = [
    BackgroundModels,
    IntegrationSetup,
] begin
    @testset "End-to-end JLD2 measurement, masked likelihoods, and conditioned Turing model" begin
        # Build two frequency-grid-independent backgrounds and evaluate them on a small grid.
        grid = [10.0, 20.0, 30.0, 60.0, 80.0]
        cosmology = FlatLCDM(67.66, 0.3096)
        ref_freqs = collect(range(5.0; step = 5.0, length = 80))
        intensity = hcat(fill(1.0e-43, length(ref_freqs)), fill(2.0e-43, length(ref_freqs)))
        catalog = ReferenceIntensityCatalog(;
            frequencies = ref_freqs,
            intensity,
            intrinsic = (mass_1 = [30.0, 36.0], mass_2 = [20.0, 29.0]),
            proposal = _flat_proposal(:mass_1, :mass_2),
            inclination = QuadrupolarInclination(),
            reference_redshift = 0.05,
            reference_distance = luminosity_distance(cosmology, 0.05),
        )
        merger_rate = (z, Λ) -> Λ.R₀ * (1 + z)^Λ.Ωₘ

        cbc = _catalog_background(
            catalog;
            num_redshift_nodes = 6,
            merger_rate,
            minimum_redshift = 0.05,
            maximum_redshift = 1.0,
        )
        inspiral = _inspiral_background(
            merger_rate;
            minimum_redshift = 0.05,
            maximum_redshift = 1.0,
            minimum_component_mass = 1.0,
            maximum_component_mass = 2.5,
            num_redshift_nodes = 6,
        )

        Λ = (; H₀ = 67.66, Ωₘ = 0.3096, R₀ = 30.0)
        @test length(_strain_psd(cbc, grid, Λ)) == 5
        @test length(_strain_psd(inspiral, grid, Λ)) == 5
        @test _spectrum_solver(cbc, grid)(Λ) ≈ _strain_psd(cbc, grid, Λ)
        @test _spectrum_solver(inspiral, grid)(Λ) ≈ _strain_psd(inspiral, grid, Λ)

        # Round-trip a uniformly-spaced CrossCorrelationMeasurement through JLD2 for likelihood scoring.
        network = Network([:H1, :L1, :V1])
        uniform_freqs = collect(range(20.0; step = 20.0, length = 5))
        mask = Bool[
            true true false true true
            true false true true true
            true true true true false
        ]
        tmp_h5 = tempname() * ".jld2"
        try
            template_corr = _family(
                _integration_estimator(network, uniform_freqs, 1.0),
                cbc;
                mask,
                shot_noise = ShotNoise.None(),
            )
            X_expected = expected_cross_correlation(template_corr, Λ)
            JLD2.save_object(
                tmp_h5,
                CrossCorrelationMeasurement(
                    _integration_estimator(network, uniform_freqs, 1.0),
                    X_expected,
                    [4, 4],
                ),
            )
            measurement = JLD2.load_object(tmp_h5)
            X = measurement.X
            x = [70.0, 0.31, 35.0]
            params(v) = (; H₀ = v[1], Ωₘ = v[2], R₀ = v[3])

            for (label, bg) in (("MonteCarlo", cbc), ("InspiralApproximation", inspiral))
                @testset "$label masked likelihood and gradients" begin
                    corr = _family(
                        _integration_estimator(
                            network,
                            GWBackground.frequencies(measurement),
                            1.0,
                        ),
                        bg;
                        mask,
                        shot_noise = ShotNoise.None(),
                    )
                    ℒ = likelihood(corr, X)
                    ℒ_dir = _direct_likelihood(corr, X)

                    @test loglikelihood(ℒ, params(x)) ≈
                        loglikelihood(ℒ_dir, params(x)) atol = 1.0e-10 rtol = 0
                    g_comp = ForwardDiff.gradient(v -> loglikelihood(ℒ, params(v)), x)
                    g_dir = ForwardDiff.gradient(v -> loglikelihood(ℒ_dir, params(v)), x)
                    @test g_comp ≈ g_dir atol = 1.0e-8 rtol = 1.0e-8
                end
            end

            # Construct and score a conditioned Turing model on the masked reloaded measurement.
            corr = _family(
                _integration_estimator(network, GWBackground.frequencies(measurement), 1.0),
                cbc;
                mask,
                shot_noise = ShotNoise.None(),
            )
            ℒ = likelihood(corr, X)

            @model function _integration_prior()
                H₀ ~ Uniform(40.0, 100.0)
                Ωₘ ~ Uniform(0.1, 0.5)
                R₀ ~ Uniform(10.0, 80.0)
                return (; H₀, Ωₘ, R₀)
            end

            unconditioned = gwbackground_turing_model(ℒ, _integration_prior())
            tm = unconditioned | (; Ωₘ = Λ.Ωₘ, R₀ = Λ.R₀)
            proposal_H₀ = 71.2
            full_proposal = (; H₀ = proposal_H₀, Ωₘ = Λ.Ωₘ, R₀ = Λ.R₀)
            full_prior = logpdf(Uniform(40.0, 100.0), proposal_H₀) +
                logpdf(Uniform(0.1, 0.5), Λ.Ωₘ) +
                logpdf(Uniform(10.0, 80.0), Λ.R₀)
            expected_ll = loglikelihood(ℒ, full_proposal)

            @test Turing.logprior(unconditioned, full_proposal) ≈ full_prior
            @test Turing.loglikelihood(unconditioned, full_proposal) ≈
                expected_ll atol = 1.0e-10 rtol = 0
            @test Turing.logjoint(tm, (; H₀ = proposal_H₀)) ≈
                full_prior + expected_ll atol = 1.0e-10 rtol = 0

            recorded = DynamicPPL.ParamsWithStats(
                DynamicPPL.InitFromParams((; H₀ = proposal_H₀)),
                tm,
            ).params
            @test recorded[@varname(observer_merger_rate)] ≈ _total_rate(cbc, full_proposal)
            @test recorded[@varname(importance_relative_ess)] ≈
                _expected_ess(cbc, full_proposal)
        finally
            isfile(tmp_h5) && rm(tmp_h5)
        end
    end
end

@testitem "combined-network workflow" setup = [BackgroundModels, IntegrationSetup] begin
    @testset "combined-network workflow: simulate, reload, select and score" begin
        model = _projection_catalog(; distance_ratio = _modified_propagation)
        Λ₀ = merge(_Λ, (; γ = 1.6, Ξ₀ = 1.0, n = 2.0))
        Λ = merge(Λ₀, (; H₀ = 72.0, R₀ = 35.0, γ = 2.3, Ξ₀ = 0.92))
        network = Network([:H1, :L1, :V1])
        sub = Network([:H1, :L1])
        kwargs = (; num_segments = 4, segment_duration = 4.0)
        bands(net) = vcat(
            CrossCorrelationEstimator(net, 30.0:10.0:50.0; kwargs...),
            CrossCorrelationEstimator(net, 70.0:20.0:110.0; kwargs...),
        )
        union_estimator, sub_estimator = bands(network), bands(sub)

        drawn = simulate(
            Xoshiro(11),
            union_estimator,
            _likelihood_population(),
            TaylorF2();
            detector_noise = true,
        )
        @test sum(drawn.segment_counts) > 0
        @test size(drawn.X) == (3, 6)

        # A JLD2 reload keeps the bands, labels and data.
        path = tempname() * ".jld2"
        JLD2.save_object(path, drawn)
        reloaded = JLD2.load_object(path)
        rm(path)
        @test reloaded.bands == drawn.bands
        @test detector_pairs(reloaded) == detector_pairs(drawn)
        @test reloaded.X == drawn.X

        # The combined draw scores on the full network and, after selection, on a subnetwork.
        selected = select_network(reloaded, sub)
        @test detector_pairs(selected) == [(:H1, :L1)]
        @test selected.X == reloaded.X[1:1, :]
        @test_throws ArgumentError likelihood(_family(sub_estimator, model), reloaded)
        @test_throws ArgumentError likelihood(_family(union_estimator, model), selected)

        masks = (
            union = Bool[1 0 1 1 1 1; 1 1 0 1 1 1; 1 1 1 1 0 1],
            sub = Bool[1, 1, 0, 1, 1, 1],
        )
        strategies = (
            ShotNoise.None(),
            ShotNoise.Full(),
            ShotNoise.Fixed(Λ₀),
            ShotNoise.Projected(Λ₀; rank = 3),
        )
        scored = (
            (union_estimator, masks.union, reloaded),
            (sub_estimator, masks.sub, selected),
        )
        for (estimator, mask, data) in scored, shot_noise in strategies
            family = _family(estimator, model; mask, shot_noise)
            x = cross_correlation_vector(family, data.X)
            μ = cross_correlation_vector(family, expected_cross_correlation(family, Λ))
            Σ = Matrix(covariance(family, Λ))
            direct = -(
                length(x) * log(2π) + logdet(Symmetric(Σ)) + dot(x - μ, Σ \ (x - μ))
            ) /
                2
            ℒ = likelihood(family, data)
            @test loglikelihood(ℒ, Λ) ≈ direct rtol = 1.0e-8
            @test loglikelihood(ℒ, Λ) ≈
                loglikelihood(_direct_likelihood(family, data.X), Λ) rtol = 1.0e-8
            @test loglikelihood(ℒ, Λ) ≈
                loglikelihood(likelihood(family, data.X), Λ) rtol = 1.0e-12

            # Optimal amplitude weights agree with the dense solve.
            w = amplitude_weights(family, Λ)
            @test w ≈ (Σ \ μ) / dot(μ, Σ \ μ) rtol = 1.0e-8
            @test amplitude_estimate(w, μ) ≈ 1
        end

        # The physical shot-noise budget reconstructs the Full shot covariance on both networks.
        for (estimator, mask, _) in scored
            full = _family(estimator, model; mask, shot_noise = ShotNoise.Full())
            parts = _shot_noise_components(estimator, model, Λ; mask)
            total = sum(Matrix, values(parts))
            @test total ≈ Matrix(covariance_components(full, Λ).shot) rtol = 1.0e-10
        end
    end
end

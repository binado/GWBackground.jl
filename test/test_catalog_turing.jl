using TestItems

@testsnippet TuringModelsSetup begin
    using Distributions: Uniform, logpdf
    using ForwardDiff: ForwardDiff
    using Hubble: FlatLCDM, luminosity_distance
    using GWBackground:
        CrossCorrelationEstimator,
        GWBackground,
        Network,
        QuadrupolarInclination,
        ReferenceIntensityCatalog,
        ShotNoise,
        expected_cross_correlation,
        gwbackground_turing_model,
        likelihood,
        loglikelihood
    using LinearAlgebra: diag
    using GWDistributions: JULIAN_YEAR_SEC, Population
    using DynamicPPL: DynamicPPL

    using Turing

    @model function _full_prior()
        H₀ ~ Uniform(40.0, 100.0)
        Ωₘ ~ Uniform(0.1, 0.5)
        R₀ ~ Uniform(10.0, 80.0)
        return (; H₀, Ωₘ, R₀)
    end

    @model function _power_law_prior()
        A ~ Uniform(1.0e-48, 1.0e-46)
        α ~ Uniform(-2.0, 1.0)
        return (; A, α)
    end

    const _BAND = range(30.0; step = 30.0, length = 3)
    const _DETECTORS = Network([:H1, :L1, :V1])
    const _Λ = (; H₀ = 67.66, Ωₘ = 0.3, R₀ = 30.0)

    # One effective segment spanning `observation_time` Julian years.
    function _turing_estimator(network, frequencies, observation_time)
        return CrossCorrelationEstimator(
            network,
            frequencies;
            num_segments = 1,
            segment_duration = observation_time * JULIAN_YEAR_SEC,
        )
    end

    function _prior_density(Λ)
        return logpdf(Uniform(40.0, 100.0), Λ.H₀) +
            logpdf(Uniform(0.1, 0.5), Λ.Ωₘ) +
            logpdf(Uniform(10.0, 80.0), Λ.R₀)
    end

    function _turing_catalog(intrinsic = nothing; merger_rate = (z, Λ) -> Λ.R₀)
        cosmology = FlatLCDM(67.66, 0.3)
        reference_frequencies = range(20.0; step = 20.0, length = 6)
        intensity = hcat(
            fill(1.0e-43, length(reference_frequencies)),
            fill(2.0e-43, length(reference_frequencies)),
        )
        catalog = ReferenceIntensityCatalog(;
            frequencies = reference_frequencies,
            intensity,
            intrinsic = (mass_1 = [30.0, 36.0], mass_2 = [20.0, 29.0]),
            proposal = _flat_proposal(:mass_1, :mass_2),
            inclination = QuadrupolarInclination(),
            reference_redshift = 0.05,
            reference_distance = luminosity_distance(cosmology, 0.05),
        )
        return _catalog_background(
            catalog;
            intrinsic,
            num_redshift_nodes = 6,
            merger_rate,
            minimum_redshift = 0.05,
            maximum_redshift = 1.0,
        )
    end

    function _observed_matrix(family, Λ = _Λ)
        expected = expected_cross_correlation(family, Λ)
        σ = sqrt.(diag(GWBackground.covariance(family, Λ)))
        # Perturb counted entries deterministically so residuals are non-zero.
        perturbation = similar(expected, Float64)
        fill!(perturbation, 0.0)
        mask = GWBackground.analysis_mask(family)
        k = 0
        for pair in axes(mask, 1), bin in axes(mask, 2)
            if mask[pair, bin]
                k += 1
                perturbation[pair, bin] = 0.25 * sin(k) * σ[k]
            end
        end
        return expected .+ perturbation
    end
end

@testitem "Turing model" tags = [:turing] setup = [
    BackgroundModels,
    TuringModelsSetup,
] begin
    # DynamicPPL is enough to activate the extension.
    @test Base.get_extension(GWBackground, :GWBackgroundDynamicPPLExt) !== nothing

    @testset "Turing model matches bound likelihood across noise strategies and backgrounds" begin
        frequencies = collect(range(25.0; step = 5.0, length = 8))
        mask = [!iszero(mod(pair + bin, 3)) for pair in 1:3, bin in eachindex(frequencies)]

        uniform_cbc = _turing_catalog(; merger_rate = (z, Λ) -> Λ.R₀ * (1 + z)^(5 * Λ.Ωₘ))
        reweighted_cbc = _turing_catalog(
            # Only the second draw, with mass_1 = 36, is reweighted.
            Λ -> Population(;
            mass_1 = _LogDensity(m -> m > 33 ? (Λ.H₀ - 67.66) / 3.0 + Λ.Ωₘ : zero(Λ.H₀)),
            mass_2 = _FLAT,
        );
            merger_rate = (z, Λ) -> Λ.R₀ * (1 + z)^Λ.Ωₘ,
        )

        configs = [
            ("uniform + None", uniform_cbc, ShotNoise.None()),
            ("uniform + Full", uniform_cbc, ShotNoise.Full()),
            ("uniform + Fixed", uniform_cbc, ShotNoise.Fixed(_Λ)),
            ("uniform + Projected", uniform_cbc, ShotNoise.Projected(_Λ; rank = 3)),
            ("reweighted + None", reweighted_cbc, ShotNoise.None()),
            ("reweighted + Full", reweighted_cbc, ShotNoise.Full()),
            ("reweighted + Fixed", reweighted_cbc, ShotNoise.Fixed(_Λ)),
        ]

        x = [71.3, 0.33, 36.0]
        params(v) = (; H₀ = v[1], Ωₘ = v[2], R₀ = v[3])
        proposal = params(x)
        prior_val = _prior_density(proposal)

        for (label, bg, shot_noise) in configs
            @testset "$label (masked)" begin
                corr = _family(
                    _turing_estimator(_DETECTORS, frequencies, 1.0),
                    bg;
                    mask,
                    shot_noise,
                )
                X = _observed_matrix(corr, _Λ)
                ℒ = likelihood(corr, X)
                tm = gwbackground_turing_model(ℒ, _full_prior())

                ll_ref = loglikelihood(ℒ, proposal)
                @test Turing.logprior(tm, proposal) ≈ prior_val
                @test Turing.loglikelihood(tm, proposal) ≈ ll_ref atol = 1.0e-10 rtol = 0
                @test Turing.logjoint(tm, proposal) ≈
                    prior_val + ll_ref atol = 1.0e-10 rtol = 0

                # Derived sites are recorded for catalog algorithms.
                recorded = DynamicPPL.ParamsWithStats(
                    DynamicPPL.InitFromParams(proposal),
                    tm,
                ).params
                @test recorded[@varname(observer_merger_rate)] ≈ _total_rate(bg, proposal)
                @test recorded[@varname(importance_relative_ess)] ≈
                    _expected_ess(bg, proposal)

                # ForwardDiff gradients through Turing.loglikelihood and Turing.logjoint.
                ll_turing(v) = Turing.loglikelihood(tm, params(v))
                lj_turing(v) = Turing.logjoint(tm, params(v))
                ll_bound(v) = loglikelihood(ℒ, params(v))
                g_ll = ForwardDiff.gradient(ll_turing, x)
                g_lj = ForwardDiff.gradient(lj_turing, x)
                g_ref = ForwardDiff.gradient(ll_bound, x)
                @test all(isfinite, g_ll) && !iszero(g_ll)
                @test g_ll ≈ g_ref rtol = 1.0e-10
                @test g_lj ≈
                    ForwardDiff.gradient(
                        v -> _prior_density(params(v)) + ll_bound(v),
                        x,
                    ) rtol = 1.0e-10

                # Caller conditioning preserves logjoint and derivatives.
                conditioned = tm | (; Ωₘ = x[2], R₀ = x[3])
                @test Turing.logjoint(conditioned, (; H₀ = x[1])) ≈
                    prior_val + ll_ref atol = 1.0e-10 rtol = 0
                @test ForwardDiff.derivative(
                    h -> Turing.logjoint(conditioned, (; H₀ = h)),
                    x[1],
                ) ≈
                    g_lj[1] rtol = 1.0e-10
            end
        end
    end

    @testset "the inspiral and a custom algorithm omit catalog derived sites" begin
        inspiral = _inspiral_background(
            (z, Λ) -> Λ.R₀;
            minimum_redshift = 0.0,
            maximum_redshift = 1.0,
            minimum_component_mass = 10.0,
            maximum_component_mass = 30.0,
            num_redshift_nodes = 8,
        )
        insp_corr = _family(_turing_estimator(_DETECTORS, _BAND, 1.0), inspiral)
        insp_X = _observed_matrix(insp_corr, _Λ)
        insp_ℒ = likelihood(insp_corr, insp_X)
        insp_tm = gwbackground_turing_model(insp_ℒ, _full_prior())

        @test Turing.loglikelihood(insp_tm, _Λ) ≈ loglikelihood(insp_ℒ, _Λ)
        @test Turing.logjoint(insp_tm, _Λ) ≈ _prior_density(_Λ) + loglikelihood(insp_ℒ, _Λ)
        conditioned = insp_tm | (; Ωₘ = _Λ.Ωₘ, R₀ = _Λ.R₀)
        g_conditioned = ForwardDiff.derivative(
            h -> Turing.logjoint(conditioned, (; H₀ = h)),
            _Λ.H₀,
        )
        g_bound = ForwardDiff.derivative(
            h -> loglikelihood(insp_ℒ, merge(_Λ, (; H₀ = h))),
            _Λ.H₀,
        )
        @test isfinite(g_conditioned) && !iszero(g_conditioned)
        @test g_conditioned ≈ g_bound rtol = 1.0e-10

        insp_recorded = DynamicPPL.ParamsWithStats(
            DynamicPPL.InitFromParams(_Λ),
            insp_tm,
        ).params
        @test !haskey(insp_recorded, @varname(observer_merger_rate))
        @test !haskey(insp_recorded, @varname(importance_relative_ess))

        toy = _POWER_LAW
        toy_Λ = (; A = 2.0e-47, α = -0.6)
        toy_corr = _family(_turing_estimator(_DETECTORS, _BAND, 1.0), toy)
        toy_X = _observed_matrix(toy_corr, toy_Λ)
        toy_ℒ = likelihood(toy_corr, toy_X)
        toy_tm = gwbackground_turing_model(toy_ℒ, _power_law_prior())

        toy_prior = logpdf(Uniform(1.0e-48, 1.0e-46), toy_Λ.A) +
            logpdf(Uniform(-2.0, 1.0), toy_Λ.α)
        @test Turing.loglikelihood(toy_tm, toy_Λ) ≈ loglikelihood(toy_ℒ, toy_Λ)
        @test Turing.logjoint(toy_tm, toy_Λ) ≈ toy_prior + loglikelihood(toy_ℒ, toy_Λ)
        toy_recorded = DynamicPPL.ParamsWithStats(
            DynamicPPL.InitFromParams(toy_Λ),
            toy_tm,
        ).params
        @test !haskey(toy_recorded, @varname(observer_merger_rate))
        @test !haskey(toy_recorded, @varname(importance_relative_ess))
    end

    @testset "nonfinite proposals reject with -Inf and programming errors propagate" begin
        bad_reweighting = _turing_catalog(
            Λ -> Population(;
                mass_1 = _LogDensity(m -> Λ.R₀ > 40 && m < 33 ? NaN : 0.0),
                mass_2 = _FLAT,
            ),
        )
        for shot_noise in (ShotNoise.None(), ShotNoise.Full(), ShotNoise.Fixed(_Λ))
            corr = _family(
                _turing_estimator(_DETECTORS, _BAND, 1.0),
                bad_reweighting;
                shot_noise,
            )
            X = _observed_matrix(corr, _Λ)
            ℒ = likelihood(corr, X)
            tm = gwbackground_turing_model(ℒ, _full_prior())
            bad_Λ = merge(_Λ, (; R₀ = 50.0))
            @test Turing.loglikelihood(tm, bad_Λ) == -Inf
            @test Turing.logjoint(tm, bad_Λ) == -Inf
        end

        # Negative rate / NaN rate in Projected mode also rejects cleanly with -Inf.
        function rate(z, Λ)
            Λ.R₀ > 60 && return -1.0e12
            Λ.R₀ > 40 && return NaN
            return Λ.R₀ * (1 + z)^Λ.Ωₘ
        end
        proj_bg = _turing_catalog(; merger_rate = rate)
        proj_corr = _family(
            _turing_estimator(_DETECTORS, _BAND, 1.0),
            proj_bg;
            shot_noise = ShotNoise.Projected(_Λ; rank = 2),
        )
        proj_tm = gwbackground_turing_model(
            likelihood(proj_corr, _observed_matrix(proj_corr, _Λ)),
            _full_prior(),
        )
        @test Turing.logjoint(proj_tm, merge(_Λ, (; R₀ = 50.0))) == -Inf
        @test Turing.loglikelihood(proj_tm, merge(_Λ, (; R₀ = 70.0))) == -Inf

        # Unrelated programming errors in user-supplied callables propagate rather than returning -Inf.
        struct _BoomError <: Exception end
        boom_bg = _turing_catalog(; merger_rate = (z, Λ) -> throw(_BoomError()))
        boom_corr = _family(_turing_estimator(_DETECTORS, _BAND, 1.0), boom_bg)
        boom_tm = gwbackground_turing_model(
            likelihood(boom_corr, zeros(3, length(_BAND))),
            _full_prior(),
        )
        @test_throws _BoomError Turing.logjoint(boom_tm, _Λ)
    end
end

@testitem "NUTS smoke sample" tags = [:turing] setup = [
    BackgroundModels,
    TuringModelsSetup,
] begin
    @testset "NUTS smoke sample on conditioned bound likelihood" begin
        bg = _turing_catalog()
        corr = _family(
            _turing_estimator(_DETECTORS, _BAND, 1.0),
            bg;
            shot_noise = ShotNoise.Full(),
        )
        X = _observed_matrix(corr, _Λ)
        tm = gwbackground_turing_model(likelihood(corr, X), _full_prior()) | (; R₀ = _Λ.R₀)
        chain = sample(
            tm,
            Turing.NUTS(2, 0.8),
            2;
            progress = false,
            initial_params = InitFromParams((; H₀ = _Λ.H₀, Ωₘ = _Λ.Ωₘ)),
        )
        @test size(chain, 1) == 2
    end
end

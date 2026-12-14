using BackgroundCosmology: FlatLCDM, luminosity_distance
using Distributions: Uniform, logpdf
using ForwardDiff: ForwardDiff
using GWBackground:
    GWBackground,
    CompactBinaryBackground,
    CrossCorrelationMeasurement,
    CrossCorrelationModel,
    InspiralBackground,
    Network,
    ReferenceIntensityCatalog,
    ShotNoise,
    UniformWeights,
    _direct_likelihood,
    expected_cross_correlation,
    gwbackground_turing_model,
    importance_relative_ess,
    likelihood,
    loglikelihood,
    spectral_density,
    total_merger_rate
using HDF5: HDF5
using Test
using Turing
using Turing: DynamicPPL

@testset "End-to-end v2 HDF5 measurement, masked likelihoods, and conditioned Turing model" begin
    fixture_path = joinpath(@__DIR__, "fixtures", "astrogwb_background.h5")
    fixture_measurement = read(fixture_path, CrossCorrelationMeasurement)
    @test fixture_measurement.frequencies == [10.0, 20.0, 40.0, 80.0, 160.0]
    @test size(fixture_measurement.cross_correlation_estimator) == (3, 5)

    # Build two frequency-grid-independent backgrounds and bind them to the fixture's grid.
    cosmology = FlatLCDM(67.66, 0.3096)
    ref_freqs = collect(range(5.0; step = 5.0, length = 80))
    intensity = hcat(fill(1.0e-43, length(ref_freqs)), fill(2.0e-43, length(ref_freqs)))
    catalog = ReferenceIntensityCatalog(;
        frequencies = ref_freqs,
        intensity,
        intrinsic = (mass_1 = [30.0, 36.0], mass_2 = [20.0, 29.0]),
        proposal_log_prob = zeros(2),
        reference_redshift = 0.05,
        reference_distance = luminosity_distance(cosmology, 0.05),
    )
    merger_rate = (z, Λ) -> Λ.R₀ * (1 + z)^Λ.Ωm

    cbc = CompactBinaryBackground(
        catalog;
        weighting = UniformWeights(),
        num_redshift_nodes = 6,
        merger_rate,
        minimum_redshift = 0.05,
        maximum_redshift = 1.0,
    )
    inspiral = InspiralBackground(
        merger_rate;
        minimum_redshift = 0.05,
        maximum_redshift = 1.0,
        minimum_component_mass = 1.0,
        maximum_component_mass = 2.5,
        redshift_quadrature_order = 6,
    )

    Λ = (; H0 = 67.66, Ωm = 0.3096, R₀ = 30.0)
    @test length(spectral_density(cbc, fixture_measurement.frequencies, Λ)) == 5
    @test length(spectral_density(inspiral, fixture_measurement.frequencies, Λ)) == 5
    @test spectral_density(cbc, fixture_measurement.frequencies)(Λ) ≈
        spectral_density(cbc, fixture_measurement.frequencies, Λ)
    @test spectral_density(inspiral, fixture_measurement.frequencies)(Λ) ≈
        spectral_density(inspiral, fixture_measurement.frequencies, Λ)

    # Round-trip a uniformly-spaced v2 HDF5 CrossCorrelationMeasurement for likelihood scoring.
    network = Network([:H1, :L1, :V1])
    uniform_freqs = collect(range(20.0; step = 20.0, length = 5))
    mask = Bool[
        true true false true true
        true false true true true
        true true true true false
    ]
    tmp_h5 = tempname() * ".h5"
    try
        template_corr = CrossCorrelationModel(
            cbc, network, uniform_freqs;
            observation_time = 1.0,
            mask,
            shot_noise = ShotNoise.None(),
        )
        X_expected = expected_cross_correlation(template_corr, Λ)
        write(tmp_h5, CrossCorrelationMeasurement(uniform_freqs, X_expected, [4, 4]))
        measurement = read(tmp_h5, CrossCorrelationMeasurement)
        X = measurement.cross_correlation_estimator

        for (label, bg) in (("CompactBinaryBackground", cbc), ("InspiralBackground", inspiral))
            @testset "$label masked likelihood and gradients" begin
                corr = CrossCorrelationModel(
                    bg, network, measurement.frequencies;
                    observation_time = 1.0,
                    mask,
                    shot_noise = ShotNoise.None(),
                )
                ℒ = likelihood(corr, X)
                ℒ_dir = _direct_likelihood(corr, X)

                if bg isa CompactBinaryBackground
                    x = [70.0, 0.31, 35.0]
                    params = v -> (; H0 = v[1], Ωm = v[2], R₀ = v[3])
                else
                    # InspiralBackground calls BackgroundCosmology.hubble_constant_si(::Float64) on H0.
                    x = [0.31, 35.0]
                    params = v -> (; H0 = Λ.H0, Ωm = v[1], R₀ = v[2])
                end

                @test loglikelihood(ℒ, params(x)) ≈ loglikelihood(ℒ_dir, params(x)) atol = 1.0e-10 rtol = 0
                g_comp = ForwardDiff.gradient(v -> loglikelihood(ℒ, params(v)), x)
                g_dir = ForwardDiff.gradient(v -> loglikelihood(ℒ_dir, params(v)), x)
                @test g_comp ≈ g_dir atol = 1.0e-8 rtol = 1.0e-8
            end
        end

        # Construct and score a conditioned Turing model on the masked v2 measurement.
        corr = CrossCorrelationModel(
            cbc, network, measurement.frequencies;
            observation_time = 1.0,
            mask,
            shot_noise = ShotNoise.None(),
        )
        ℒ = likelihood(corr, X)

        @model function _integration_prior()
            H0 ~ Uniform(40.0, 100.0)
            Ωm ~ Uniform(0.1, 0.5)
            R₀ ~ Uniform(10.0, 80.0)
            return (; H0, Ωm, R₀)
        end

        unconditioned = gwbackground_turing_model(ℒ, _integration_prior())
        tm = unconditioned | (; Ωm = Λ.Ωm, R₀ = Λ.R₀)
        proposal_H0 = 71.2
        full_proposal = (; H0 = proposal_H0, Ωm = Λ.Ωm, R₀ = Λ.R₀)
        full_prior = logpdf(Uniform(40.0, 100.0), proposal_H0) +
            logpdf(Uniform(0.1, 0.5), Λ.Ωm) +
            logpdf(Uniform(10.0, 80.0), Λ.R₀)
        expected_ll = loglikelihood(ℒ, full_proposal)

        @test Turing.logprior(unconditioned, full_proposal) ≈ full_prior
        @test Turing.loglikelihood(unconditioned, full_proposal) ≈ expected_ll atol = 1.0e-10 rtol = 0
        @test Turing.logjoint(tm, (; H0 = proposal_H0)) ≈ full_prior + expected_ll atol = 1.0e-10 rtol = 0

        recorded = DynamicPPL.ParamsWithStats(
            DynamicPPL.InitFromParams((; H0 = proposal_H0)), tm
        ).params
        @test recorded[@varname(total_merger_rate)] ≈ total_merger_rate(cbc, full_proposal)
        @test recorded[@varname(importance_relative_ess)] ≈ importance_relative_ess(cbc, full_proposal)
    finally
        isfile(tmp_h5) && rm(tmp_h5)
    end
end

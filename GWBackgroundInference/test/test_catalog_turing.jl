using Distributions: MvNormal, Uniform, logpdf
using ForwardDiff: ForwardDiff
using LinearAlgebra: diag
using BackgroundCosmology: FlatLCDM, luminosity_distance
using GWBackground:
    CatalogModel,
    InspiralBackground,
    Network,
    ReferenceCatalog, Reweighting, UniformWeights,
    SkySample,
    importance_relative_ess,
    spectral_density,
    total_merger_rate
using GWBackgroundInference:
    GWBackgroundInference,
    DetectorAndShotNoise,
    DetectorNoise,
    ShotNoise,
    covariance,
    fix_shot_noise,
    gwbackground_turing_model,
    background_moments, distribution,
    mean_cross_power
using Test
using Turing
using Turing: DynamicPPL

@test Base.get_extension(GWBackgroundInference, :GWBackgroundInferenceTuringExt) !== nothing

@model function _full_prior()
    H0 ~ Uniform(40.0, 100.0)
    Ωm ~ Uniform(0.1, 0.5)
    R₀ ~ Uniform(10.0, 80.0)
    return (; H0, Ωm, R₀)
end

const _BAND = range(30.0; step = 30.0, length = 3)

function _catalog(weighting = UniformWeights(); frequencies = _BAND, merger_rate = (z, Λ) -> Λ.R₀)
    cosmology = FlatLCDM(67.66, 0.3)
    reference_frequencies = range(20.0; step = 20.0, length = 6)
    intensity = fill(1.0e-43, length(reference_frequencies), 2)
    catalog = ReferenceCatalog(;
        frequencies = reference_frequencies,
        intensity,
        intrinsic = (mass_1 = [30.0, 36.0], mass_2 = [20.0, 29.0]),
        proposal_log_prob = zeros(2),
        reference_redshift = 0.05,
        reference_distance = luminosity_distance(cosmology, 0.05)
    )
    return CatalogModel(
        catalog;
        weighting, frequencies,
        num_redshift_nodes = 6,
        merger_rate,
        minimum_redshift = 0.05,
        maximum_redshift = 1.0
    )
end

const _Λ = (; H0 = 67.66, Ωm = 0.3, R₀ = 30.0)

const _DETECTORS = Network([:H1, :L1])

function _diagonal_setup()
    catalog = _catalog()
    obs = DetectorNoise(_DETECTORS, _BAND; observation_time = 1.0)
    signal = mean_cross_power(obs, background_moments(catalog, _Λ, obs))
    return catalog, signal, obs
end

_score(model, obs, data) = logpdf(distribution(obs, background_moments(model, _Λ, obs)), data)

const _PRIOR_DENSITY = logpdf(Uniform(40.0, 100.0), _Λ.H0) +
    logpdf(Uniform(0.1, 0.5), _Λ.Ωm) +
    logpdf(Uniform(10.0, 80.0), _Λ.R₀)

@testset "catalog spectrum scales in R₀ and 1/H0" begin
    catalog = _catalog()
    spectrum = spectral_density(catalog, _Λ)
    @test spectral_density(catalog, merge(_Λ, (; R₀ = 2 * _Λ.R₀))) ≈ 2 .* spectrum
    @test spectral_density(catalog, merge(_Λ, (; H0 = 2 * _Λ.H0))) ≈ spectrum ./ 2
end

@testset "diagonal catalog logjoint is prior plus likelihood" begin
    catalog, signal, obs = _diagonal_setup()
    general = gwbackground_turing_model(catalog, obs, signal, _full_prior())
    @test Turing.logjoint(general, _Λ) ≈ _PRIOR_DENSITY + _score(catalog, obs, signal)
    @test isfinite(Turing.logjoint(general | (; R₀ = _Λ.R₀), (; H0 = _Λ.H0, Ωm = _Λ.Ωm)))
    recorded = DynamicPPL.ParamsWithStats(DynamicPPL.InitFromParams(_Λ), general).params
    @test recorded[@varname(total_merger_rate)] ≈ total_merger_rate(catalog, _Λ)
    @test recorded[@varname(importance_relative_ess)] ≈ importance_relative_ess(catalog, _Λ)
end

@testset "invalid importance weights reject a proposal" begin
    _, signal, obs = _diagonal_setup()
    catalog = _catalog(Reweighting((intrinsic, Λ) -> [NaN, 0.0]))
    @test_throws ArgumentError background_moments(catalog, _Λ, obs)
    @test Turing.logjoint(gwbackground_turing_model(catalog, obs, signal, _full_prior()), _Λ) == -Inf
end

@testset "dense catalog likelihood scores and samples" begin
    catalog, signal, _ = _diagonal_setup()
    sky = SkySample([0.2, 1.4, 2.6, 4.0], [0.3, -0.4, 0.8, -0.2], fill(0.25, 4))
    dense = DetectorAndShotNoise(
        _DETECTORS, _BAND, sky; observation_time = 1.0
    )
    @test Turing.logjoint(gwbackground_turing_model(catalog, dense, signal, _full_prior()), _Λ) ≈
        _PRIOR_DENSITY + _score(catalog, dense, signal)
    dense_turing = gwbackground_turing_model(catalog, dense, signal, _full_prior()) | (; R₀ = _Λ.R₀)
    chain = sample(
        dense_turing, Turing.NUTS(2, 0.8), 2;
        progress = false, initial_params = InitFromParams((; H0 = _Λ.H0, Ωm = _Λ.Ωm))
    )
    @test size(chain, 1) == 2
end

@testset "Turing fixed shot noise follows the proposal mean and catalog diagnostics" begin
    weighting = Reweighting((intrinsic, Λ) -> [0.0, (Λ.H0 - 67.66) / 3])
    catalog = _catalog(weighting)
    sky = SkySample([0.2, 1.4, 2.6, 4.0], [0.3, -0.4, 0.8, -0.2], fill(0.25, 4))
    variable = DetectorAndShotNoise(_DETECTORS, _BAND, sky; observation_time = 1.0)
    fixed = fix_shot_noise(variable, catalog, _Λ)
    m₀ = background_moments(catalog, _Λ, variable)
    Σ₀ = covariance(variable, m₀)
    data = mean_cross_power(variable, m₀) + 0.4 .* sqrt.(diag(Σ₀))
    tm = gwbackground_turing_model(catalog, fixed, data, _full_prior())
    x = [72.0, 0.34, 33.0]
    parameters(x) = (; H0 = x[1], Ωm = x[2], R₀ = x[3])
    score(x) = Turing.logjoint(tm, parameters(x))
    function reference(x)
        m = background_moments(catalog, parameters(x), fixed.detector)
        d = MvNormal(mean_cross_power(fixed.detector, m), Σ₀)
        return _PRIOR_DENSITY + logpdf(d, data)
    end
    @test score(x) ≈ reference(x) rtol = 1.0e-12
    gradient = ForwardDiff.gradient(score, x)
    @test all(isfinite, gradient) && !iszero(gradient)
    @test gradient ≈ ForwardDiff.gradient(reference, x) rtol = 1.0e-11

    # The distribution holds the same covariance even with a dual-valued proposal mean.
    fixed_cov = covariance(fixed, m₀)
    function dual_score(x)
        m = background_moments(catalog, parameters(x), fixed)
        d = distribution(fixed, m)
        @test cov(d) === fixed_cov
        return logpdf(d, data)
    end
    @test ForwardDiff.gradient(dual_score, x) ≈ gradient rtol = 1.0e-11
    proposal = parameters(x)
    recorded = DynamicPPL.ParamsWithStats(DynamicPPL.InitFromParams(proposal), tm).params
    @test recorded[@varname(total_merger_rate)] ≈ total_merger_rate(catalog, proposal)
    @test recorded[@varname(importance_relative_ess)] ≈ importance_relative_ess(catalog, proposal)

    invalid_catalog = _catalog(Reweighting((intrinsic, Λ) -> Λ.R₀ > 40 ? [NaN, 0.0] : zeros(2)))
    invalid_fixed = fix_shot_noise(variable, invalid_catalog, _Λ)
    invalid_proposal = merge(_Λ, (; R₀ = 50.0))
    @test_throws ArgumentError background_moments(invalid_catalog, invalid_proposal, invalid_fixed)
    @test Turing.logjoint(gwbackground_turing_model(invalid_catalog, invalid_fixed, data, _full_prior()), invalid_proposal) == -Inf
end

@testset "compressed catalog likelihoods preserve scores and gradients" begin
    frequencies = range(25.0; step = 5.0, length = 12)
    catalog = _catalog(; frequencies, merger_rate = (z, Λ) -> Λ.R₀ * (1 + z)^(5Λ.Ωm))
    network = Network([:H1, :L1, :V1])
    sky = SkySample([0.2, 1.4, 2.6, 4.0], [0.3, -0.4, 0.8, -0.2], fill(0.25, 4))
    mask = [!iszero(mod(pair + bin, 3)) for pair in 1:3, bin in eachindex(frequencies)]
    detector = DetectorNoise(network, frequencies; observation_time = 1.0, mask)
    fixed = DetectorAndShotNoise(
        network, frequencies, sky; observation_time = 1.0, mask,
        shot_noise = ShotNoise.Fixed(catalog, _Λ)
    )
    projected = DetectorAndShotNoise(
        network, frequencies, sky; observation_time = 1.0, mask,
        shot_noise = ShotNoise.Projected(catalog, _Λ; rank = 3)
    )
    full = DetectorAndShotNoise(network, frequencies, sky; observation_time = 1.0, mask)
    @test GWBackgroundInference._prepare_likelihood(catalog, full, zeros(count(mask))) === nothing
    reweighted = _catalog(Reweighting((intrinsic, Λ) -> [0.0, Λ.Ωm]); frequencies)
    @test GWBackgroundInference._prepare_likelihood(reweighted, fixed, zeros(count(mask))) === nothing

    parameters(x) = (; H0 = x[1], Ωm = x[2], R₀ = x[3])
    x = [71.3, 0.33, 36.0]
    for obs in (detector, fixed, projected)
        m₀ = background_moments(catalog, _Λ, obs)
        data = mean_cross_power(obs, m₀) + 0.3 .* sin.(1:count(mask)) .* sqrt.(diag(covariance(obs, m₀)))
        tm = gwbackground_turing_model(catalog, obs, data, _full_prior())
        @test tm.args.likelihood !== nothing
        function reference(x)
            m = background_moments(catalog, parameters(x), obs)
            return logpdf(distribution(obs, m), data)
        end
        score(x) = Turing.loglikelihood(tm, parameters(x))
        @test score(x) ≈ reference(x) atol = 1.0e-10 rtol = 0
        @test Turing.logprior(tm, parameters(x)) ≈ _PRIOR_DENSITY
        @test Turing.logjoint(tm, parameters(x)) ≈ _PRIOR_DENSITY + reference(x) atol = 1.0e-10 rtol = 0
        @test ForwardDiff.gradient(score, x) ≈ ForwardDiff.gradient(reference, x) rtol = 1.0e-10

        conditions = (; Ωm = x[2], R₀ = x[3])
        conditioned = tm | conditions
        conditioned_score(h) = Turing.loglikelihood(conditioned, (; H0 = h))
        conditioned_prior = logpdf(Uniform(0.1, 0.5), x[2]) + logpdf(Uniform(10.0, 80.0), x[3])
        @test conditioned_score(x[1]) ≈ reference(x) + conditioned_prior atol = 1.0e-10 rtol = 0
        @test ForwardDiff.derivative(conditioned_score, x[1]) ≈
            ForwardDiff.derivative(h -> reference([h, x[2], x[3]]), x[1]) rtol = 1.0e-10
    end
end

@testset "Turing projected shot noise scores the same Gaussian and rejects invalid proposals" begin
    function rate(z, Λ)
        Λ.R₀ > 60 && return -1.0e12
        Λ.R₀ > 40 && return NaN
        return Λ.R₀ * (1 + z)^Λ.Ωm
    end
    catalog = _catalog(; merger_rate = rate)
    sky = SkySample([0.2, 1.4, 2.6, 4.0], [0.3, -0.4, 0.8, -0.2], fill(0.25, 4))
    obs = DetectorAndShotNoise(
        _DETECTORS, _BAND, sky; observation_time = 1.0,
        shot_noise = ShotNoise.Projected(catalog, _Λ; rank = 2)
    )
    m₀ = background_moments(catalog, _Λ, obs)
    data = mean_cross_power(obs, m₀) + [0.4, -0.5, 0.7] .* sqrt.(diag(covariance(obs, m₀)))
    tm = gwbackground_turing_model(catalog, obs, data, _full_prior())
    parameters(x) = (; H0 = x[1], Ωm = x[2], R₀ = x[3])
    score(x) = Turing.logjoint(tm, parameters(x))
    function reference(x)
        m = background_moments(catalog, parameters(x), obs)
        return _PRIOR_DENSITY + logpdf(distribution(obs, m), data)
    end
    x = [72.0, 0.34, 33.0]
    @test score(x) ≈ reference(x) atol = 1.0e-12 rtol = 0
    @test ForwardDiff.gradient(score, x) ≈ ForwardDiff.gradient(reference, x) rtol = 1.0e-11
    proposal = parameters(x)
    recorded = DynamicPPL.ParamsWithStats(DynamicPPL.InitFromParams(proposal), tm).params
    @test recorded[@varname(total_merger_rate)] ≈ total_merger_rate(catalog, proposal)
    @test recorded[@varname(importance_relative_ess)] == 1.0
    @test Turing.logjoint(tm, merge(proposal, (; R₀ = 50.0))) == -Inf
    @test Turing.loglikelihood(tm, merge(proposal, (; R₀ = 70.0))) == -Inf
end

@testset "InspiralBackground also works in gwbackground_turing_model" begin
    _, signal, obs = _diagonal_setup()
    inspiral = InspiralBackground(
        (z, Λ) -> Λ.R₀;
        frequencies = _BAND,
        minimum_redshift = 0.0,
        maximum_redshift = 1.0,
        minimum_component_mass = 10.0,
        maximum_component_mass = 30.0,
        redshift_quadrature_order = 8
    )
    @test Turing.logjoint(gwbackground_turing_model(inspiral, obs, signal, _full_prior()), _Λ) ≈
        _PRIOR_DENSITY + _score(inspiral, obs, signal)
end

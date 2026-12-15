using ForwardDiff
using BackgroundCosmology: FlatLCDM, luminosity_distance
using GWBackground:
    GWBackground,
    AbstractBackground,
    CompactBinaryBackground,
    CrossCorrelationModel,
    InspiralBackground,
    NORMALIZED_ORF_SCALE,
    Network,
    ReferenceIntensityCatalog,
    Reweighting,
    ShotNoise,
    SkySample,
    amplitude_estimate,
    amplitude_variance,
    amplitude_weights,
    analysis_mask,
    covariance,
    covariance_components,
    cross_correlation_standard_deviation,
    cross_correlation_vector,
    distribution,
    expected_cross_correlation,
    intensity_second_moment,
    likelihood,
    loglikelihood,
    network_spectral_density_estimator,
    simulate_cross_correlation,
    spectral_density,
    stokes_overlap_reduction_functions,
    total_merger_rate
using GWDistributions: year_to_second
using Distributions: MvNormal, logpdf, mean, cov, var
using LinearAlgebra: Diagonal, Symmetric, I, diag, eigen, logdet
using Random: MersenneTwister
using Test

function _likelihood_model()
    cosmology = FlatLCDM(67.66, 0.3)
    frequencies = [10.0, 30.0, 60.0, 120.0]
    intensity = hcat(fill(1.0e-46, 4), fill(2.0e-46, 4))
    catalog = ReferenceIntensityCatalog(;
        frequencies,
        intensity,
        intrinsic = (mass_1 = [30.0, 36.0], mass_2 = [20.0, 29.0]),
        proposal_log_prob = zeros(2),
        reference_redshift = 0.05,
        reference_distance = luminosity_distance(cosmology, 0.05)
    )
    return CompactBinaryBackground(
        catalog;
        num_redshift_nodes = 6,
        merger_rate = (z, Λ) -> Λ.R₀,
        minimum_redshift = 0.05,
        maximum_redshift = 1.0
    )
end

function _reweighted_model()
    catalog = ReferenceIntensityCatalog(;
        frequencies = [10.0, 30.0, 60.0, 120.0],
        intensity = hcat(fill(1.0e-46, 4), fill(4.0e-46, 4)),
        intrinsic = (mass_1 = [30.0, 36.0], mass_2 = [20.0, 29.0]),
        proposal_log_prob = zeros(2),
        reference_redshift = 0.05,
        reference_distance = luminosity_distance(FlatLCDM(67.66, 0.3), 0.05)
    )
    function log_prob(intrinsic, Λ)
        return [-0.5 * ((intrinsic.mass_1[i] - Λ.μ) / 2.0)^2 for i in 1:2]
    end
    return CompactBinaryBackground(
        catalog;
        num_redshift_nodes = 6,
        merger_rate = (z, Λ) -> Λ.R₀,
        minimum_redshift = 0.05,
        maximum_redshift = 1.0,
        weighting = Reweighting(log_prob)
    )
end

function _projection_catalog()
    reference = ReferenceIntensityCatalog(;
        frequencies = [10.0, 20.0, 45.0, 65.0, 85.0, 120.0],
        intensity = 1.0e-42 .* [4 2; 2 4; 3 2; 2 1; 1 2; 0.1 1],
        intrinsic = (mass_1 = [30.0, 36.0], mass_2 = [20.0, 29.0]),
        proposal_log_prob = zeros(2),
        reference_redshift = 0.05,
        reference_distance = luminosity_distance(FlatLCDM(67.66, 0.3), 0.05)
    )
    return CompactBinaryBackground(
        reference; num_redshift_nodes = 6,
        merger_rate = (z, Λ) -> Λ.R₀ * (1 + z)^Λ.γ,
        minimum_redshift = 0.05, maximum_redshift = 1.4
    )
end

struct _PowerLawToy <: AbstractBackground end
GWBackground.spectral_density(::_PowerLawToy, frequencies::AbstractVector{<:Real}, Λ::NamedTuple) =
    Λ.A .* (frequencies ./ 30.0) .^ Λ.α

struct _SpectrumToy <: AbstractBackground end
GWBackground.spectral_density(::_SpectrumToy, ::AbstractVector{<:Real}, Λ::NamedTuple) = Λ.spectrum

const _DETECTORS = Network([:H1, :L1, :V1])
const _Λ = (; H0 = 67.66, Ωm = 0.3, R₀ = 30.0)

function _sky(shift = 0.0)
    return SkySample(
        [0.2 + shift, 1.4, 2.6, 4.0],
        [0.3, -0.4, 0.8, -0.2],
        fill(0.25, 4)
    )
end

@testset "CrossCorrelationModel expected signal, covariance components, and callables" begin
    model = _likelihood_model()
    frequencies = [30.0, 60.0]
    observation_time = 0.4
    sky = _sky()
    none = CrossCorrelationModel(model, _DETECTORS, frequencies; observation_time)
    full = CrossCorrelationModel(
        model, _DETECTORS, frequencies; observation_time, shot_noise = ShotNoise.Full(), sky
    )

    expected_fn = expected_cross_correlation(none)
    cov_fn = covariance(full)
    expected_mat = expected_cross_correlation(none, _Λ)
    @test size(expected_mat) == (3, 2)
    @test expected_fn(_Λ) == expected_mat
    @test expected_cross_correlation(full, _Λ) ≈ expected_mat

    spectrum = spectral_density(model, frequencies, _Λ)
    signal = cross_correlation_vector(none, expected_mat)
    @test length(signal) == 6
    @test network_spectral_density_estimator(expected_mat, _DETECTORS, frequencies) ≈ spectrum rtol = 1.0e-8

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

    seconds = year_to_second(observation_time)
    overlaps = stokes_overlap_reduction_functions(_DETECTORS, frequencies, sky)
    moment = intensity_second_moment(model, frequencies, _Λ)
    indices = [(pair, bin) for pair in 1:3 for bin in 1:2]
    connected = overlaps.II .+ (overlaps.QQ .+ overlaps.UU) ./ 71 .+ (69 / 71) .* overlaps.VV
    expected_shot = [
        NORMALIZED_ORF_SCALE^2 / seconds * connected[pair, bin, other, other_bin] *
            moment[bin, other_bin] for (pair, bin) in indices, (other, other_bin) in indices
    ]
    @test Matrix(full_comp.shot) ≈ expected_shot rtol = 1.0e-13

    no_mergers = covariance_components(full, merge(_Λ, (; R₀ = 0.0)))
    @test iszero(no_mergers.shot)
    @test no_mergers.detector + no_mergers.shot == no_mergers.detector
end

@testset "CrossCorrelationModel distribution, amplitude weights, and ForwardDiff" begin
    model = _likelihood_model()
    frequencies = [30.0, 60.0]
    sky = _sky()
    none = CrossCorrelationModel(model, _DETECTORS, frequencies; observation_time = 1.0)
    full = CrossCorrelationModel(
        model, _DETECTORS, frequencies; observation_time = 1.0, shot_noise = ShotNoise.Full(), sky
    )
    signal = cross_correlation_vector(none, expected_cross_correlation(none, _Λ))

    for corr in (none, full)
        d = distribution(corr, _Λ)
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
        1 / sum(signal .^ 2 ./ diag(covariance(none, _Λ)))
    @test_throws MethodError amplitude_weights(full, _Λ)

    # Shot-noise dominance at high rate
    Λ_high = merge(_Λ, (; R₀ = 3.0e6))
    μ_high = cross_correlation_vector(full, expected_cross_correlation(full, Λ_high))
    observed = 1.3 .* μ_high
    @test !isapprox(
        logpdf(distribution(full, Λ_high), observed),
        logpdf(distribution(none, Λ_high), observed);
        rtol = 1.0e-3
    )

    # ForwardDiff gradients on Uniform and Reweighting models
    score(corr, Λ) = logpdf(distribution(corr, Λ), signal)
    for corr in (none, full)
        dR0 = ForwardDiff.derivative(r -> score(corr, merge(_Λ, (; R₀ = r))), 40.0)
        @test isfinite(dR0) && !iszero(dR0)
        dH0 = ForwardDiff.derivative(h -> score(corr, merge(_Λ, (; H0 = h))), 70.0)
        @test isfinite(dH0) && !iszero(dH0)
    end

    reweighted = _reweighted_model()
    for shot_noise in (ShotNoise.None(), ShotNoise.Full())
        corr = CrossCorrelationModel(
            reweighted, _DETECTORS, frequencies; observation_time = 1.0, shot_noise, sky
        )
        obs_vec = 0.8 .* cross_correlation_vector(corr, expected_cross_correlation(corr, merge(_Λ, (; μ = 30.0))))
        rscore(μ) = logpdf(distribution(corr, merge(_Λ, (; μ))), obs_vec)
        grad = ForwardDiff.derivative(rscore, 32.0)
        step = 1.0e-4
        finite = (rscore(32.0 + step) - rscore(32.0 - step)) / (2 * step)
        @test isfinite(grad)
        @test grad ≈ finite rtol = 1.0e-4
    end

    # InspiralBackground and custom AbstractBackground work with ShotNoise.None()
    inspiral = InspiralBackground(
        (z, Λ) -> Λ.R₀;
        minimum_redshift = 0.0,
        maximum_redshift = 1.0,
        minimum_component_mass = 10.0,
        maximum_component_mass = 30.0,
        redshift_quadrature_order = 8
    )
    insp_corr = CrossCorrelationModel(inspiral, _DETECTORS, frequencies; observation_time = 1.0)
    @test isfinite(logpdf(distribution(insp_corr, _Λ), signal))

    toy_corr = CrossCorrelationModel(_PowerLawToy(), _DETECTORS, frequencies; observation_time = 1.0)
    @test isfinite(logpdf(distribution(toy_corr, (; A = 1.0e-47, α = -2 / 3)), signal))
end

@testset "masks, out-of-band bins, and irregular pair selections" begin
    model = _likelihood_model()
    frequencies = [30.0, 60.0]
    sky = _sky()
    mask = Bool[1 0; 1 1; 0 1]
    counted = findall(vec(permutedims(mask)))

    full_none = CrossCorrelationModel(model, _DETECTORS, frequencies; observation_time = 1.0)
    full_shot = CrossCorrelationModel(
        model, _DETECTORS, frequencies; observation_time = 1.0, shot_noise = ShotNoise.Full(), sky
    )
    masked_none = CrossCorrelationModel(model, _DETECTORS, frequencies; observation_time = 1.0, mask)
    masked_shot = CrossCorrelationModel(
        model, _DETECTORS, frequencies; observation_time = 1.0, mask, shot_noise = ShotNoise.Full(), sky
    )

    @test analysis_mask(masked_none) == mask
    @test analysis_mask(masked_shot) == mask
    @test cross_correlation_vector(masked_none, expected_cross_correlation(masked_none, _Λ)) ==
        cross_correlation_vector(full_none, expected_cross_correlation(full_none, _Λ))[counted]
    @test diag(covariance(masked_none, _Λ)) == diag(covariance(full_none, _Λ))[counted]
    @test Matrix(covariance(masked_shot, _Λ)) ≈ Matrix(covariance(full_shot, _Λ))[counted, counted] rtol = 1.0e-13

    matrix = [1.0 2.0; 3.0 4.0; 5.0 6.0]
    @test cross_correlation_vector(masked_none, matrix) == [1.0, 3.0, 4.0, 6.0]
    @test cross_correlation_vector(masked_shot, matrix) == [1.0, 3.0, 4.0, 6.0]
    @test_throws DimensionMismatch cross_correlation_vector(masked_none, ones(2, 3))

    # Vector mask
    band = CrossCorrelationModel(
        model, _DETECTORS, frequencies; observation_time = 1.0, mask = [true, false]
    )
    @test analysis_mask(band) == Bool[1 0; 1 0; 1 0]
    @test analysis_mask(full_none) == trues(3, 2)

    # Out-of-band (infinite PSD) bins are dropped automatically
    oob_freqs = [1.0, 2.0, 3.0, 4.0, 5.0]
    sigma = cross_correlation_standard_deviation(_DETECTORS, oob_freqs; observation_time = 1.0)
    in_band = isfinite.(sigma)
    @test any(in_band) && !all(in_band)
    oob_corr = CrossCorrelationModel(_PowerLawToy(), _DETECTORS, oob_freqs; observation_time = 1.0)
    @test analysis_mask(oob_corr) == in_band
    @test diag(oob_corr.variance) == vec(permutedims(sigma))[findall(vec(permutedims(in_band)))] .^ 2
    @test all(isfinite, diag(oob_corr.variance))
end

@testset "ShotNoise.Fixed agrees with Full at Λ₀ while varying mean at Λ ≠ Λ₀" begin
    model = _likelihood_model()
    frequencies = [30.0, 60.0]
    mask = Bool[1 0; 1 1; 0 1]
    sky = _sky()
    Λ₀ = merge(_Λ, (; R₀ = 3.0e6))
    variable = CrossCorrelationModel(
        model, _DETECTORS, frequencies; observation_time = 1.0, mask, shot_noise = ShotNoise.Full(), sky
    )
    fixed = CrossCorrelationModel(
        model, _DETECTORS, frequencies; observation_time = 1.0, mask, shot_noise = ShotNoise.Fixed(Λ₀), sky
    )
    @test analysis_mask(fixed) == mask
    @test cross_correlation_vector(fixed, [1.0 2.0; 3.0 4.0; 5.0 6.0]) == [1.0, 3.0, 4.0, 6.0]

    μ₀ = cross_correlation_vector(variable, expected_cross_correlation(variable, Λ₀))
    data = 1.3 .* μ₀
    @test logpdf(distribution(fixed, Λ₀), data) ≈ logpdf(distribution(variable, Λ₀), data) rtol = 1.0e-12
    Σ₀ = covariance(fixed, Λ₀)
    @test Σ₀ ≈ covariance(variable, Λ₀) rtol = 1.0e-13

    Λ₁ = merge(Λ₀, (; R₀ = Λ₀.R₀ / 2))
    @test cross_correlation_vector(fixed, expected_cross_correlation(fixed, Λ₁)) ≈ μ₀ / 2 rtol = 1.0e-13
    @test covariance(fixed, Λ₁) == Σ₀
    d₁ = distribution(fixed, Λ₁)
    @test mean(d₁) ≈ μ₀ / 2 rtol = 1.0e-13
    @test cov(d₁) ≈ Σ₀ rtol = 1.0e-13
    @test isfinite(logpdf(d₁, rand(MersenneTwister(1), d₁)))

    var_comp = covariance_components(variable, Λ₀)
    fix_comp = covariance_components(fixed, Λ₁)
    @test fix_comp.detector == var_comp.detector
    @test fix_comp.shot ≈ var_comp.shot rtol = 1.0e-13
    @test fix_comp.detector + fix_comp.shot ≈ Σ₀ rtol = 1.0e-13
    @test fixed.background.gram === nothing
    @test variable.background.gram isa Matrix

    # Dual-safe MvNormal at Λ ≠ Λ₀
    grad = ForwardDiff.derivative(r -> logpdf(distribution(fixed, merge(Λ₀, (; R₀ = r))), data), Λ₁.R₀)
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
    model = _projection_catalog()
    sky = _sky()
    mask = Bool[1 0 1; 0 1 1; 1 1 0]
    Λ₀ = merge(_Λ, (; γ = 1.6, Ξ₀ = 1.0, Ξₙ = 2.0))
    Λ = merge(Λ₀, (; H0 = 72.0, R₀ = 35.0, γ = 2.3, Ξ₀ = 0.92))

    full = CrossCorrelationModel(
        model, _DETECTORS, frequencies; observation_time = 1.0, mask, shot_noise = ShotNoise.Full(), sky
    )
    projected(rank) = CrossCorrelationModel(
        model, _DETECTORS, frequencies; observation_time = 1.0, mask,
        shot_noise = ShotNoise.Projected(Λ₀; rank), sky
    )
    corr = projected(2)
    @test corr.background.gram === nothing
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
    @test μ ≈ cross_correlation_vector(full, expected_cross_correlation(full, Λ)) rtol = 1.0e-13
    @test covariance(corr, Λ) ≈ expected_cov rtol = 1.0e-12
    comp = covariance_components(corr, Λ)
    @test comp.detector + comp.shot ≈ expected_cov rtol = 1.0e-12
    comp.detector[1, 1] *= 2
    @test covariance_components(corr, Λ).detector == N_mat
    @test !isapprox(covariance(corr, Λ), covariance(corr, Λ₀); rtol = 1.0e-3)

    d = distribution(corr, Λ)
    reference = MvNormal(μ, expected_cov)
    @test cov(d) ≈ expected_cov rtol = 1.0e-12
    @test var(d) ≈ diag(expected_cov) rtol = 1.0e-12
    @test mean(d) ≈ μ rtol = 1.0e-13
    @test logpdf(d, data) ≈ logpdf(reference, data) atol = 1.0e-12 rtol = 0
    @test logpdf(d, μ) ≈ -0.5 * (length(μ) * log(2π) + sum(log, diag(N_mat)) + logdet(I + U' * A * U))
    @test logpdf(d, hcat(μ, data)) ≈ logpdf(reference, hcat(μ, data))
    @test isfinite(logpdf(d, rand(MersenneTwister(3), d)))
    @test size(rand(MersenneTwister(3), d, 4)) == (length(data), 4)

    full_rank = projected(count(mask))
    @test covariance(full_rank, Λ) ≈ covariance(full, Λ) rtol = 1.0e-12
    parameters(x) = merge(Λ, (; H0 = x[1], γ = x[2], Ξ₀ = x[3]))
    score(c, x) = logpdf(distribution(c, parameters(x)), data)
    x = [Λ.H0, Λ.γ, Λ.Ξ₀]
    @test score(full_rank, x) ≈ score(full, x) atol = 1.0e-12 rtol = 0
    @test ForwardDiff.gradient(y -> score(full_rank, y), x) ≈
        ForwardDiff.gradient(y -> score(full, y), x) rtol = 1.0e-10
end

@testset "CrossCorrelationModel invalid construction rejections" begin
    model = _likelihood_model()
    reweighted = _reweighted_model()
    inspiral = InspiralBackground(
        (z, Λ) -> Λ.R₀;
        minimum_redshift = 0.0,
        maximum_redshift = 1.0,
        minimum_component_mass = 10.0,
        maximum_component_mass = 30.0,
        redshift_quadrature_order = 8
    )
    frequencies = [30.0, 60.0]
    sky = _sky()

    # Invalid network / observation_time / mask
    @test_throws ArgumentError CrossCorrelationModel(
        model, Network([:H1]), frequencies; observation_time = 1.0
    )
    @test_throws ArgumentError CrossCorrelationModel(
        model, _DETECTORS, frequencies; observation_time = 0.0
    )
    @test_throws DimensionMismatch CrossCorrelationModel(
        model, _DETECTORS, frequencies; observation_time = 1.0, mask = [true]
    )
    @test_throws DimensionMismatch CrossCorrelationModel(
        model, _DETECTORS, frequencies; observation_time = 1.0, mask = trues(2, 2)
    )
    @test_throws ArgumentError CrossCorrelationModel(
        model, _DETECTORS, frequencies; observation_time = 1.0, mask = falses(2)
    )

    # Missing sky
    for shot_noise in (ShotNoise.Full(), ShotNoise.Fixed(_Λ), ShotNoise.Projected(_Λ; rank = 2))
        @test_throws ArgumentError CrossCorrelationModel(
            model, _DETECTORS, frequencies; observation_time = 1.0, shot_noise
        )
    end

    # Spectrum-only background + shot noise
    for shot_noise in (ShotNoise.Full(), ShotNoise.Fixed(_Λ), ShotNoise.Projected(_Λ; rank = 2))
        @test_throws ArgumentError CrossCorrelationModel(
            inspiral, _DETECTORS, frequencies; observation_time = 1.0, shot_noise, sky
        )
        @test_throws ArgumentError CrossCorrelationModel(
            _PowerLawToy(), _DETECTORS, frequencies; observation_time = 1.0, shot_noise, sky
        )
    end

    # Reweighted catalog + ShotNoise.Projected
    @test_throws ArgumentError CrossCorrelationModel(
        reweighted, _DETECTORS, frequencies;
        observation_time = 1.0, shot_noise = ShotNoise.Projected(_Λ; rank = 2), sky
    )

    # Invalid rank (< 1, > N, non-integer)
    @test_throws ArgumentError ShotNoise.Projected(_Λ; rank = 1.5)
    @test_throws ArgumentError CrossCorrelationModel(
        model, _DETECTORS, frequencies;
        observation_time = 1.0, shot_noise = ShotNoise.Projected(_Λ; rank = 0), sky
    )
    @test_throws ArgumentError CrossCorrelationModel(
        model, _DETECTORS, frequencies;
        observation_time = 1.0, shot_noise = ShotNoise.Projected(_Λ; rank = 7), sky
    )
end

@testset "reusing one CrossCorrelationModel across multiple datasets" begin
    model = _likelihood_model()
    frequencies = [30.0, 60.0]
    sky = _sky()
    corr = CrossCorrelationModel(
        model, _DETECTORS, frequencies;
        observation_time = 1.0, shot_noise = ShotNoise.Fixed(_Λ), sky
    )
    spectrum_1 = spectral_density(model, frequencies, _Λ)
    spectrum_2 = spectral_density(model, frequencies, merge(_Λ, (; R₀ = 60.0)))
    m1 = simulate_cross_correlation(
        MersenneTwister(11), spectrum_1, _DETECTORS, frequencies;
        observation_time = 1.0, simulate_detector_noise = true
    )
    m2 = simulate_cross_correlation(
        MersenneTwister(12), spectrum_2, _DETECTORS, frequencies;
        observation_time = 1.0, simulate_detector_noise = true
    )
    v1 = cross_correlation_vector(corr, m1.cross_correlation_estimator)
    v2 = cross_correlation_vector(corr, m2.cross_correlation_estimator)
    @test v1 != v2
    @test isfinite(logpdf(distribution(corr, _Λ), v1))
    @test isfinite(logpdf(distribution(corr, _Λ), v2))
end

@testset "QR mean compression resolves a small residual near a large signal" begin
    W = 1.0e8 .* [1.0 0.0; 0.0 1.0; 1.0 1.0; 1.0 -1.0]
    a = [2.0, 3.0]
    b = W * a + [0.002, -0.003, 0.005, -0.004]
    mean = GWBackground._compress_mean(W, b)
    @test GWBackground._residual_norm2(mean, a) ≈ sum(abs2, b - W * a) rtol = 1.0e-4
end

@testset "likelihood and loglikelihood match distribution logpdf and gradients" begin
    frequencies = [20.0, 45.0, 70.0]
    sky = _sky()
    observation_time = 0.5
    mask = [true, false, true]
    pair_mask = Bool[true false true; true true false; false true true]

    uniform_bg = _projection_catalog()
    reweighted_bg = _reweighted_model()
    inspiral_bg = InspiralBackground(
        (z, Λ) -> Λ.R₀;
        minimum_redshift = 0.05,
        maximum_redshift = 1.0,
        minimum_component_mass = 5.0,
        maximum_component_mass = 50.0,
        redshift_quadrature_order = 16,
    )
    toy_bg = _PowerLawToy()

    Λ_uniform = (; H0 = 67.66, Ωm = 0.3, R₀ = 30.0, γ = 2.0)
    Λ_reweighted = (; H0 = 67.66, Ωm = 0.3, R₀ = 30.0, μ = 33.0)
    Λ_inspiral = (; H0 = 67.66, Ωm = 0.3, R₀ = 30.0)
    Λ_toy = (; A = 1.0e-46, α = -2.3)

    # CompactBinaryBackground (uniform) × all 4 ShotNoise strategies, including masked data
    for (label, shot_noise, active_mask) in (
            ("None", ShotNoise.None(), nothing),
            ("None masked", ShotNoise.None(), pair_mask),
            ("Full", ShotNoise.Full(), nothing),
            ("Full masked", ShotNoise.Full(), mask),
            ("Fixed", ShotNoise.Fixed(Λ_uniform), pair_mask),
            ("Projected", ShotNoise.Projected(Λ_uniform; rank = 2), pair_mask),
        )
        corr = CrossCorrelationModel(
            uniform_bg, _DETECTORS, frequencies;
            observation_time, mask = active_mask, shot_noise, sky,
        )
        sim = simulate_cross_correlation(
            MersenneTwister(101), spectral_density(uniform_bg, frequencies, Λ_uniform),
            _DETECTORS, frequencies; observation_time, simulate_detector_noise = true,
        )
        X = sim.cross_correlation_estimator
        x = cross_correlation_vector(corr, X)

        ℒ = likelihood(corr, X)
        ℒ_ref = GWBackground._direct_likelihood(corr, X)
        eval = GWBackground._evaluate_likelihood(ℒ, Λ_uniform)
        ref_score = logpdf(distribution(corr, Λ_uniform), x)

        @test loglikelihood(ℒ, Λ_uniform) ≈ ref_score atol = 1.0e-12 rtol = 0
        @test loglikelihood(ℒ_ref, Λ_uniform) ≈ ref_score atol = 1.0e-12 rtol = 0
        @test eval.loglikelihood ≈ ref_score atol = 1.0e-12 rtol = 0
        @test eval.total_merger_rate ≈ total_merger_rate(uniform_bg, Λ_uniform)
        @test eval.importance_relative_ess == 1.0

        grad_ll = ForwardDiff.gradient(
            θ -> loglikelihood(ℒ, (; H0 = θ[1], Ωm = 0.3, R₀ = θ[2], γ = θ[3])),
            [Λ_uniform.H0, Λ_uniform.R₀, Λ_uniform.γ],
        )
        grad_ref = ForwardDiff.gradient(
            θ -> logpdf(distribution(corr, (; H0 = θ[1], Ωm = 0.3, R₀ = θ[2], γ = θ[3])), x),
            [Λ_uniform.H0, Λ_uniform.R₀, Λ_uniform.γ],
        )
        @test grad_ll ≈ grad_ref rtol = 1.0e-11
    end

    # CompactBinaryBackground (reweighted) × supported ShotNoise (None, Full, Fixed)
    rew_freqs = [20.0, 40.0, 60.0]
    for shot_noise in (ShotNoise.None(), ShotNoise.Full(), ShotNoise.Fixed(Λ_reweighted))
        corr = CrossCorrelationModel(
            reweighted_bg, _DETECTORS, rew_freqs;
            observation_time, mask = pair_mask, shot_noise, sky,
        )
        sim = simulate_cross_correlation(
            MersenneTwister(102), spectral_density(reweighted_bg, rew_freqs, Λ_reweighted),
            _DETECTORS, rew_freqs; observation_time, simulate_detector_noise = true,
        )
        X = sim.cross_correlation_estimator
        x = cross_correlation_vector(corr, X)
        ℒ = likelihood(corr, X)
        eval = GWBackground._evaluate_likelihood(ℒ, Λ_reweighted)
        ref_score = logpdf(distribution(corr, Λ_reweighted), x)

        @test loglikelihood(ℒ, Λ_reweighted) ≈ ref_score atol = 1.0e-12 rtol = 0
        @test eval.total_merger_rate ≈ total_merger_rate(reweighted_bg, Λ_reweighted)
        @test eval.importance_relative_ess ≈ GWBackground.importance_relative_ess(reweighted_bg, Λ_reweighted)

        grad_ll = ForwardDiff.gradient(
            θ -> loglikelihood(ℒ, (; H0 = θ[1], Ωm = 0.3, R₀ = θ[2], μ = θ[3])),
            [Λ_reweighted.H0, Λ_reweighted.R₀, Λ_reweighted.μ],
        )
        grad_ref = ForwardDiff.gradient(
            θ -> logpdf(distribution(corr, (; H0 = θ[1], Ωm = 0.3, R₀ = θ[2], μ = θ[3])), x),
            [Λ_reweighted.H0, Λ_reweighted.R₀, Λ_reweighted.μ],
        )
        @test grad_ll ≈ grad_ref rtol = 1.0e-11
    end

    # InspiralBackground and minimal custom AbstractBackground (ShotNoise.None)
    for (bg, Λ_bg, extract, θ0) in (
            (inspiral_bg, Λ_inspiral, θ -> (; H0 = θ[1], Ωm = θ[2], R₀ = θ[3]), [67.66, 0.3, 30.0]),
            (toy_bg, Λ_toy, θ -> (; A = θ[1], α = θ[2]), [1.0e-46, -2.3]),
        )
        corr = CrossCorrelationModel(bg, _DETECTORS, frequencies; observation_time, mask = pair_mask)
        sim = simulate_cross_correlation(
            MersenneTwister(103), spectral_density(bg, frequencies, Λ_bg),
            _DETECTORS, frequencies; observation_time, simulate_detector_noise = true,
        )
        X = sim.cross_correlation_estimator
        x = cross_correlation_vector(corr, X)
        ℒ = likelihood(corr, X)
        eval = GWBackground._evaluate_likelihood(ℒ, Λ_bg)
        ref_score = logpdf(distribution(corr, Λ_bg), x)

        @test loglikelihood(ℒ, Λ_bg) ≈ ref_score atol = 1.0e-12 rtol = 0
        @test eval.total_merger_rate === nothing
        @test eval.importance_relative_ess === nothing
        @test ForwardDiff.gradient(θ -> loglikelihood(ℒ, extract(θ)), θ0) ≈
            ForwardDiff.gradient(θ -> logpdf(distribution(corr, extract(θ)), x), θ0) rtol = 1.0e-12
    end
end

@testset "single-pass population evaluation per proposal" begin
    frequencies = [20.0, 40.0, 60.0]
    sky = _sky()
    observation_time = 0.5
    num_nodes = 6
    rate_calls = Ref(0)
    log_prob_calls = Ref(0)

    catalog = ReferenceIntensityCatalog(;
        frequencies = [10.0, 30.0, 60.0, 120.0],
        intensity = hcat(fill(1.0e-46, 4), fill(4.0e-46, 4)),
        intrinsic = (mass_1 = [30.0, 36.0], mass_2 = [20.0, 29.0]),
        proposal_log_prob = zeros(2),
        reference_redshift = 0.05,
        reference_distance = luminosity_distance(FlatLCDM(67.66, 0.3), 0.05),
    )
    counted_reweighted = CompactBinaryBackground(
        catalog;
        num_redshift_nodes = num_nodes,
        merger_rate = (z, Λ) -> (rate_calls[] += 1; Λ.R₀),
        minimum_redshift = 0.05,
        maximum_redshift = 1.0,
        weighting = Reweighting(
            (intrinsic, Λ) -> (
                log_prob_calls[] += 1;
                [-0.5 * ((intrinsic.mass_1[i] - Λ.μ) / 2.0)^2 for i in 1:2]
            ),
        ),
    )
    counted_uniform = CompactBinaryBackground(
        catalog;
        num_redshift_nodes = num_nodes,
        merger_rate = (z, Λ) -> (rate_calls[] += 1; Λ.R₀),
        minimum_redshift = 0.05,
        maximum_redshift = 1.0,
    )
    Λ_rew = (; H0 = 67.66, Ωm = 0.3, R₀ = 30.0, μ = 33.0)
    X = zeros(3, 3)

    for shot_noise in (ShotNoise.None(), ShotNoise.Full(), ShotNoise.Fixed(Λ_rew))
        corr = CrossCorrelationModel(counted_reweighted, _DETECTORS, frequencies; observation_time, shot_noise, sky)
        ℒ = likelihood(corr, X)

        rate_calls[] = 0
        log_prob_calls[] = 0
        loglikelihood(ℒ, Λ_rew)
        @test rate_calls[] == num_nodes
        @test log_prob_calls[] == 1

        rate_calls[] = 0
        log_prob_calls[] = 0
        GWBackground._evaluate_likelihood(ℒ, Λ_rew)
        @test rate_calls[] == num_nodes
        @test log_prob_calls[] == 1
    end

    corr_proj = CrossCorrelationModel(
        counted_uniform, _DETECTORS, frequencies;
        observation_time, shot_noise = ShotNoise.Projected(_Λ; rank = 2), sky,
    )
    ℒ_proj = likelihood(corr_proj, X)
    rate_calls[] = 0
    loglikelihood(ℒ_proj, _Λ)
    @test rate_calls[] == num_nodes
    rate_calls[] = 0
    GWBackground._evaluate_likelihood(ℒ_proj, _Λ)
    @test rate_calls[] == num_nodes
end

@testset "likelihood rejection semantics, error propagation, and data validation" begin
    frequencies = [20.0, 45.0, 70.0]
    sky = _sky()
    observation_time = 0.5
    X = zeros(3, 3)

    # Nonfinite merger rate -> -Inf
    uniform_bg = _projection_catalog()
    corr_none = CrossCorrelationModel(uniform_bg, _DETECTORS, frequencies; observation_time)
    ℒ_none = likelihood(corr_none, X)
    @test loglikelihood(ℒ_none, (; H0 = 67.66, Ωm = 0.3, R₀ = NaN, γ = 2.0)) == -Inf
    @test loglikelihood(ℒ_none, (; H0 = 67.66, Ωm = 0.3, R₀ = Inf, γ = 2.0)) == -Inf

    # Non-PD covariance -> -Inf without throwing PosDefException
    Λ_base = (; H0 = 67.66, Ωm = 0.3, R₀ = 30.0, γ = 2.0)
    for shot_noise in (ShotNoise.Full(), ShotNoise.Projected(Λ_base; rank = 2))
        corr = CrossCorrelationModel(uniform_bg, _DETECTORS, frequencies; observation_time, shot_noise, sky)
        ℒ = likelihood(corr, X)
        @test loglikelihood(ℒ, (; H0 = 67.66, Ωm = 0.3, R₀ = -1.0e30, γ = 2.0)) == -Inf
    end

    # Reweighting: NaN/+Inf log weights -> -Inf, all -Inf log weights -> finite score with ESS == 0.0
    catalog = ReferenceIntensityCatalog(;
        frequencies = [10.0, 30.0, 60.0, 120.0],
        intensity = hcat(fill(1.0e-46, 4), fill(4.0e-46, 4)),
        intrinsic = (mass_1 = [30.0, 36.0], mass_2 = [20.0, 29.0]),
        proposal_log_prob = zeros(2),
        reference_redshift = 0.05,
        reference_distance = luminosity_distance(FlatLCDM(67.66, 0.3), 0.05),
    )
    flagged_bg = CompactBinaryBackground(
        catalog;
        num_redshift_nodes = 6,
        merger_rate = (z, Λ) -> Λ.R₀,
        minimum_redshift = 0.05,
        maximum_redshift = 1.0,
        weighting = Reweighting((intrinsic, Λ) -> fill(Λ.w, 2)),
    )
    rew_freqs = [20.0, 40.0, 60.0]
    for shot_noise in (ShotNoise.None(), ShotNoise.Full(), ShotNoise.Fixed((; H0 = 67.66, Ωm = 0.3, R₀ = 30.0, w = 0.0)))
        corr = CrossCorrelationModel(flagged_bg, _DETECTORS, rew_freqs; observation_time, shot_noise, sky)
        ℒ = likelihood(corr, X)
        @test loglikelihood(ℒ, (; H0 = 67.66, Ωm = 0.3, R₀ = 30.0, w = NaN)) == -Inf
        @test loglikelihood(ℒ, (; H0 = 67.66, Ωm = 0.3, R₀ = 30.0, w = Inf)) == -Inf
        zero_ess = GWBackground._evaluate_likelihood(ℒ, (; H0 = 67.66, Ωm = 0.3, R₀ = 30.0, w = -Inf))
        @test isfinite(zero_ess.loglikelihood)
        @test zero_ess.importance_relative_ess == 0.0
    end

    # Programming errors inside merger_rate or log_prob propagate untouched
    bad_rate_bg = CompactBinaryBackground(
        catalog;
        num_redshift_nodes = 6,
        merger_rate = (z, Λ) -> Λ.missing_field,
        minimum_redshift = 0.05,
        maximum_redshift = 1.0,
    )
    ℒ_bad_rate = likelihood(CrossCorrelationModel(bad_rate_bg, _DETECTORS, rew_freqs; observation_time), X)
    @test_throws FieldError loglikelihood(ℒ_bad_rate, _Λ)

    bounds_rate_bg = CompactBinaryBackground(
        catalog;
        num_redshift_nodes = 6,
        merger_rate = (z, Λ) -> [1.0][2],
        minimum_redshift = 0.05,
        maximum_redshift = 1.0,
    )
    ℒ_bounds = likelihood(CrossCorrelationModel(bounds_rate_bg, _DETECTORS, rew_freqs; observation_time), X)
    @test_throws BoundsError loglikelihood(ℒ_bounds, _Λ)

    bad_logprob_bg = CompactBinaryBackground(
        catalog;
        num_redshift_nodes = 6,
        merger_rate = (z, Λ) -> Λ.R₀,
        minimum_redshift = 0.05,
        maximum_redshift = 1.0,
        weighting = Reweighting((intrinsic, Λ) -> [1.0][2] .+ zeros(2)),
    )
    ℒ_bad_lp = likelihood(CrossCorrelationModel(bad_logprob_bg, _DETECTORS, rew_freqs; observation_time), X)
    @test_throws BoundsError loglikelihood(ℒ_bad_lp, _Λ)

    # Reuse one CrossCorrelationModel across X₁, X₂, and reject nonfinite counted data
    corr_reuse = CrossCorrelationModel(
        uniform_bg, _DETECTORS, frequencies;
        observation_time, mask = [true, false, true],
    )
    X1 = ones(3, 3)
    X2 = 2.0 .* ones(3, 3)
    ℒ1 = likelihood(corr_reuse, X1)
    ℒ2 = likelihood(corr_reuse, X2)
    @test loglikelihood(ℒ1, Λ_base) != loglikelihood(ℒ2, Λ_base)

    X_nan_counted = copy(X1)
    X_nan_counted[1, 1] = NaN
    @test_throws ArgumentError likelihood(corr_reuse, X_nan_counted)
    @test_throws ArgumentError GWBackground._direct_likelihood(corr_reuse, X_nan_counted)

    X_inf_counted = copy(X1)
    X_inf_counted[2, 3] = Inf
    @test_throws ArgumentError likelihood(corr_reuse, X_inf_counted)

    # Nonfinite uncounted (masked-out) entries do not throw and do not affect loglikelihood
    X_nan_masked = copy(X1)
    X_nan_masked[:, 2] .= NaN
    @test loglikelihood(likelihood(corr_reuse, X_nan_masked), Λ_base) == loglikelihood(ℒ1, Λ_base)
end

@testset "Custom spectra are validated against counted cross-power bins" begin
    frequencies = [30.0, 60.0]
    correlation = CrossCorrelationModel(
        _SpectrumToy(), _DETECTORS, frequencies; observation_time = 1.0, mask = [true, false]
    )
    X = zeros(3, 2)
    x = cross_correlation_vector(correlation, X)
    ℒ = likelihood(correlation, X)
    Λ_masked = (; spectrum = [1.0e-48, NaN])
    Λ_counted = (; spectrum = [NaN, 1.0e-48])
    Λ_short = (; spectrum = [1.0e-48])
    d = distribution(correlation, Λ_masked)

    @test isfinite(loglikelihood(ℒ, Λ_masked))
    @test loglikelihood(ℒ, Λ_masked) ≈ logpdf(d, x) atol = 1.0e-12 rtol = 0
    @test loglikelihood(ℒ, Λ_counted) == -Inf
    @test_throws DimensionMismatch expected_cross_correlation(correlation, Λ_short)
    @test_throws DimensionMismatch distribution(correlation, Λ_short)
    @test_throws DimensionMismatch loglikelihood(ℒ, Λ_short)

    Σ = covariance(correlation, Λ_masked)
    covariance(correlation, Λ_masked)[1, 1] *= 2
    covariance_components(correlation, Λ_masked).detector[1, 1] *= 2
    cov(d).diag[1] *= 2
    @test covariance(correlation, Λ_masked) == Σ
end

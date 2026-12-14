using ForwardDiff
using BackgroundCosmology: FlatLCDM, luminosity_distance
using GWBackground:
    GWBackground,
    AbstractNoiseModel,
    BackgroundMoments,
    CompactBinaryBackground,
    DetectorAndShotNoise,
    DetectorNoise,
    FixedShotNoise,
    InspiralBackground,
    NORMALIZED_ORF_SCALE,
    Network,
    PopulationDependentShotNoise,
    ReferenceIntensityCatalog,
    Reweighting,
    ShotNoise,
    SkySample,
    amplitude_estimate,
    amplitude_variance,
    amplitude_weights,
    analysis_mask,
    background_moments,
    covariance,
    covariance_components,
    network_spectral_density_estimator,
    distribution,
    fix_shot_noise,
    mean_cross_power,
    observation_vector,
    cross_correlation_standard_deviation,
    spectral_density,
    stokes_overlap_reduction_functions
using GWDistributions: year_to_second
using Distributions: MvNormal, logpdf, mean, cov, var
using LinearAlgebra: Diagonal, Symmetric, I, diag, dot, eigen, logdet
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

const _DETECTORS = Network([:H1, :L1, :V1])
const _Λ = (; H0 = 67.66, Ωm = 0.3, R₀ = 30.0)

function _sky(shift)
    return SkySample(
        [0.2 + shift, 1.4, 2.6, 4.0],
        [0.3, -0.4, 0.8, -0.2],
        fill(0.25, 4)
    )
end

@testset "dense covariance includes count, intensity and polarization" begin
    model = _likelihood_model()
    frequencies = [30.0, 60.0]
    observation_time = 0.4
    sky = _sky(0.0)
    diagonal = DetectorNoise(_DETECTORS, frequencies; observation_time)
    dense = DetectorAndShotNoise(_DETECTORS, frequencies, sky; observation_time)
    m = background_moments(model, _Λ, dense)
    components = covariance_components(dense, m)
    @test keys(components) == (:detector, :count, :intensity, :linear, :circular)
    @test components == covariance_components(dense, background_moments(model, frequencies, _Λ))
    @test components.detector == covariance(diagonal, m)
    @test sum(components) ≈ covariance(dense, m) rtol = 1.0e-13

    seconds = year_to_second(observation_time)
    mean = mean_cross_power(dense, m)
    expected_count = m.total_merger_rate * seconds
    @test components.count ≈ mean * transpose(mean) / expected_count rtol = 1.0e-13

    overlaps = stokes_overlap_reduction_functions(_DETECTORS, frequencies, sky)
    indices = [(pair, bin) for pair in 1:3 for bin in 1:2]
    term(overlap) = [
        NORMALIZED_ORF_SCALE^2 / seconds * overlap[pair, bin, other, other_bin] *
            m.intensity_second_moment[bin, other_bin] for
            (pair, bin) in indices, (other, other_bin) in indices
    ]
    @test components.count + components.intensity ≈ term(overlaps.II) rtol = 1.0e-13
    @test components.linear ≈ term((overlaps.QQ + overlaps.UU) / 71) rtol = 1.0e-13
    @test components.circular ≈ term((69 / 71) * overlaps.VV) rtol = 1.0e-13

    no_mergers = covariance_components(dense, background_moments(model, frequencies, merge(_Λ, (; R₀ = 0.0))))
    @test sum(no_mergers) == no_mergers.detector
    @test all(iszero, (no_mergers.count, no_mergers.intensity, no_mergers.linear, no_mergers.circular))
end

@testset "three-detector Gaussian likelihoods" begin
    model = _likelihood_model()
    frequencies = [30.0, 60.0]
    spectrum = spectral_density(model, frequencies, _Λ)
    diagonal = DetectorNoise(_DETECTORS, frequencies; observation_time = 1.0)
    dense = DetectorAndShotNoise(_DETECTORS, frequencies, _sky(0.0); observation_time = 1.0)
    m = background_moments(model, frequencies, _Λ)
    signal = mean_cross_power(diagonal, m)
    @test length(signal) == 6
    @test mean_cross_power(dense, m) ≈ signal
    @test network_spectral_density_estimator(permutedims(reshape(signal, 2, 3)), _DETECTORS, frequencies) ≈ spectrum rtol = 1.0e-8
    single_bin = BackgroundMoments(spectrum[1:1], nothing, nothing)
    for obs in (diagonal, dense)
        @test_throws DimensionMismatch mean_cross_power(obs, single_bin)
        @test obs isa AbstractNoiseModel
        d = distribution(obs, m)
        @test d isa MvNormal
        @test mean(d) ≈ signal
        @test cov(d) ≈ sum(covariance_components(obs, m))
        @test isfinite(logpdf(d, rand(d)))
    end
    diagonal_covariance = covariance(diagonal, m)
    @test diagonal_covariance isa Diagonal
    variance = diag(diagonal_covariance)
    expected = -0.5 * (sum(log, variance) + length(variance) * log(2π))
    @test logpdf(distribution(diagonal, m), signal) ≈ expected
    dense_covariance = covariance(dense, m)
    @test !iszero(dense_covariance - Diagonal(diag(dense_covariance)))
    @test expected > logpdf(distribution(diagonal, background_moments(model, frequencies, merge(_Λ, (; R₀ = 90.0)))), signal)
    weights = amplitude_weights(diagonal, m)
    @test amplitude_estimate(weights, signal) ≈ 1
    @test amplitude_variance(weights, diagonal_covariance) ≈ 1 / sum(signal .^ 2 ./ variance)
    @test_throws MethodError amplitude_weights(dense, m)

    score(Λ) = logpdf(distribution(dense, background_moments(model, frequencies, Λ)), signal)
    dR0 = ForwardDiff.derivative(r -> score(merge(_Λ, (; R₀ = r))), 40.0)
    @test isfinite(dR0) && !iszero(dR0)
    dH0 = ForwardDiff.derivative(h -> score(merge(_Λ, (; H0 = h))), 70.0)
    @test isfinite(dH0) && !iszero(dH0)

    inspiral = InspiralBackground(
        (z, Λ) -> Λ.R₀;
        minimum_redshift = 0.0,
        maximum_redshift = 1.0,
        minimum_component_mass = 10.0,
        maximum_component_mass = 30.0,
        redshift_quadrature_order = 8
    )
    @test isfinite(logpdf(distribution(diagonal, background_moments(inspiral, frequencies, _Λ)), signal))
    @test_throws MethodError background_moments(inspiral, _Λ, dense)
    @test background_moments(model, _Λ, diagonal).intensity_second_moment === nothing
    @test background_moments(inspiral, frequencies, _Λ).total_merger_rate === nothing
    @test_throws ArgumentError DetectorNoise(Network([:H1]), frequencies; observation_time = 1.0)
end

@testset "dense log likelihood is the Gaussian density of its mean and covariance" begin
    model = _likelihood_model()
    # Detector and shot noise both scale as 1/T, so only the rate can make shot noise dominate.
    Λ = merge(_Λ, (; R₀ = 3.0e6))
    frequencies = [30.0, 60.0]
    dense = DetectorAndShotNoise(_DETECTORS, frequencies, _sky(0.0); observation_time = 1.0)
    m = background_moments(model, frequencies, Λ)
    μ = mean_cross_power(dense, m)
    observed = 1.3 .* μ
    components = covariance_components(dense, m)
    full = logpdf(MvNormal(μ, Symmetric(sum(components))), observed)
    @test !isapprox(full, logpdf(MvNormal(μ, components.detector), observed); rtol = 1.0e-3)
    @test logpdf(distribution(dense, m), observed) ≈ full rtol = 1.0e-10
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

# The ForwardDiff derivative of the log likelihood in `μ` matches a central finite difference.
function _test_μ_gradient(obs)
    model = _reweighted_model()
    observed = 0.8 .* mean_cross_power(obs, background_moments(model, merge(_Λ, (; μ = 30.0)), obs))
    score(μ) = logpdf(distribution(obs, background_moments(model, merge(_Λ, (; μ)), obs)), observed)
    μ0 = 32.0
    gradient = ForwardDiff.derivative(score, μ0)
    step = 1.0e-4
    finite = (score(μ0 + step) - score(μ0 - step)) / (2 * step)
    @test isfinite(gradient)
    return @test gradient ≈ finite rtol = 1.0e-4
end

@testset "likelihood gradients follow the importance weights" begin
    band = [30.0, 60.0]
    _test_μ_gradient(DetectorNoise(_DETECTORS, band; observation_time = 1.0))
    _test_μ_gradient(DetectorAndShotNoise(_DETECTORS, band, _sky(0.0); observation_time = 1.0))
end

@testset "pair-specific analysis masks" begin
    model = _likelihood_model()
    frequencies = [30.0, 60.0]
    m = background_moments(model, frequencies, _Λ)
    sky = _sky(0.0)
    mask = Bool[1 0; 1 1; 0 1]
    full_diagonal = DetectorNoise(_DETECTORS, frequencies; observation_time = 1.0)
    full_dense = DetectorAndShotNoise(_DETECTORS, frequencies, sky; observation_time = 1.0)
    full_m = background_moments(model, _Λ, full_dense)
    # Pair-major position of each counted entry in the flattened (npair, nfreq) matrix.
    counted = findall(vec(permutedims(mask)))

    diagonal = DetectorNoise(_DETECTORS, frequencies; observation_time = 1.0, mask)
    dense = DetectorAndShotNoise(_DETECTORS, frequencies, sky; observation_time = 1.0, mask)
    @test analysis_mask(diagonal) == mask
    @test analysis_mask(dense) == mask
    @test mean_cross_power(diagonal, m) == mean_cross_power(full_diagonal, m)[counted]
    @test diag(covariance(diagonal, m)) == diag(covariance(full_diagonal, m))[counted]
    @test Matrix(covariance(dense, background_moments(model, _Λ, dense))) ≈
        Matrix(covariance(full_dense, full_m))[counted, counted] rtol = 1.0e-13
    components = covariance_components(dense, background_moments(model, _Λ, dense))
    @test sum(components) ≈ covariance(dense, background_moments(model, _Λ, dense)) rtol = 1.0e-13

    matrix = [1.0 2.0; 3.0 4.0; 5.0 6.0]
    @test observation_vector(diagonal, matrix) == [1.0, 3.0, 4.0, 6.0]
    @test observation_vector(dense, matrix) == [1.0, 3.0, 4.0, 6.0]
    @test_throws DimensionMismatch observation_vector(diagonal, ones(2, 3))
    d = distribution(dense, background_moments(model, _Λ, dense))
    @test length(d) == 4
    @test isfinite(logpdf(d, observation_vector(dense, matrix)))

    # A frequency vector applies to every pair; unmasked entries reproduce the full model.
    band = DetectorNoise(_DETECTORS, frequencies; observation_time = 1.0, mask = [true, false])
    @test analysis_mask(band) == Bool[1 0; 1 0; 1 0]
    @test analysis_mask(DetectorNoise(_DETECTORS, frequencies; observation_time = 1.0)) == trues(3, 2)
    @test_throws DimensionMismatch DetectorNoise(_DETECTORS, frequencies; observation_time = 1.0, mask = [true])
    @test_throws DimensionMismatch DetectorNoise(_DETECTORS, frequencies; observation_time = 1.0, mask = trues(2, 2))
    @test_throws ArgumentError DetectorNoise(_DETECTORS, frequencies; observation_time = 1.0, mask = falses(2))
end

@testset "fixed shot noise preserves the masked fiducial Gaussian" begin
    model = _likelihood_model()
    frequencies = [30.0, 60.0]
    mask = Bool[1 0; 1 1; 0 1]
    variable = DetectorAndShotNoise(_DETECTORS, frequencies, _sky(0.0); observation_time = 1.0, mask)
    Λ₀ = merge(_Λ, (; R₀ = 3.0e6))
    fixed = fix_shot_noise(variable, model, Λ₀)
    named_fixed = DetectorAndShotNoise(
        _DETECTORS, frequencies, _sky(0.0); observation_time = 1.0, mask,
        shot_noise = ShotNoise.Fixed(model, Λ₀)
    )
    @test variable.shot isa PopulationDependentShotNoise
    @test fixed.shot isa FixedShotNoise
    @test fixed.detector === variable.detector
    @test analysis_mask(fixed) == mask
    @test observation_vector(fixed, [1.0 2.0; 3.0 4.0; 5.0 6.0]) == [1.0, 3.0, 4.0, 6.0]

    m₀ = background_moments(model, Λ₀, variable)
    fixed_m₀ = background_moments(model, Λ₀, fixed)
    @test fixed_m₀.intensity_second_moment === nothing
    @test fixed_m₀.total_merger_rate == m₀.total_merger_rate
    μ₀ = mean_cross_power(variable, m₀)
    data = 1.3 .* μ₀
    @test logpdf(distribution(fixed, fixed_m₀), data) ≈ logpdf(distribution(variable, m₀), data) rtol = 1.0e-12

    Σ₀ = covariance(fixed, fixed_m₀)
    @test Σ₀ ≈ covariance(variable, m₀) rtol = 1.0e-13
    @test covariance(named_fixed, fixed_m₀) == Σ₀
    @test !iszero(Σ₀[1, 3])
    m = background_moments(model, merge(Λ₀, (; R₀ = Λ₀.R₀ / 2)), fixed)
    @test m.intensity_second_moment === nothing
    @test mean_cross_power(fixed, m) ≈ μ₀ / 2 rtol = 1.0e-13
    @test covariance(fixed, m) === Σ₀
    d = distribution(fixed, m)
    @test cov(d) ≈ Σ₀ rtol = 1.0e-13
    @test isfinite(logpdf(d, rand(d)))

    variable_components = covariance_components(variable, m₀)
    components = covariance_components(fixed, m)
    @test components.detector == variable_components.detector
    @test components.shot ≈ sum(Base.tail(values(variable_components))) rtol = 1.0e-13
    @test sum(components) ≈ Σ₀ rtol = 1.0e-13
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

@testset "projected shot noise on a pair-specific mask" begin
    frequencies = [30.0, 60.0, 90.0]
    model = _projection_catalog()
    sky = _sky(0.0)
    mask = Bool[1 0 1; 0 1 1; 1 1 0]
    Λ₀ = merge(_Λ, (; γ = 1.6, Ξ₀ = 1.0, Ξₙ = 2.0))
    Λ = merge(Λ₀, (; H0 = 72.0, R₀ = 35.0, γ = 2.3, Ξ₀ = 0.92))
    full = DetectorAndShotNoise(_DETECTORS, frequencies, sky; observation_time = 1.0, mask, shot_noise = ShotNoise.Full())
    projected(rank) = DetectorAndShotNoise(
        _DETECTORS, frequencies, sky; observation_time = 1.0, mask,
        shot_noise = ShotNoise.Projected(model, Λ₀; rank)
    )
    obs = projected(2)
    @test analysis_mask(obs) == mask
    @test observation_vector(obs, [1 2 3; 4 5 6; 7 8 9]) == [1, 3, 5, 6, 7, 8]

    full_m₀ = background_moments(model, Λ₀, full)
    full_m = background_moments(model, Λ, full)
    N = full.detector.variance
    std = sqrt.(diag(N))
    D = Diagonal(inv.(std))
    A₀ = D * (covariance(full, full_m₀) - N) * D
    A = D * (covariance(full, full_m) - N) * D
    U = eigen(Symmetric(A₀)).vectors[:, end:-1:(end - 1)]
    P = U * U'
    expected = Symmetric(N + Diagonal(std) * P * A * P * Diagonal(std))

    m = background_moments(model, Λ, obs)
    μ = mean_cross_power(obs, m)
    data = μ + std .* [0.3, -0.6, 1.0, 1.4, -1.5, 0.7]
    @test μ ≈ mean_cross_power(full, full_m) rtol = 1.0e-13
    @test m.total_merger_rate ≈ full_m.total_merger_rate
    @test covariance(obs, m) ≈ expected rtol = 1.0e-12
    @test sum(covariance_components(obs, m)) ≈ expected rtol = 1.0e-12
    @test !isapprox(covariance(obs, m), covariance(obs, background_moments(model, Λ₀, obs)); rtol = 1.0e-3)
    @test abs((U' * A * U)[1, 2]) > 1.0e-6

    d = distribution(obs, m)
    reference = MvNormal(μ, expected)
    @test cov(d) ≈ expected rtol = 1.0e-12
    @test var(d) ≈ diag(expected) rtol = 1.0e-12
    @test mean(d) == μ
    @test logpdf(d, data) ≈ logpdf(reference, data) atol = 1.0e-12 rtol = 0
    @test logpdf(d, μ) ≈ -0.5 * (length(μ) * log(2π) + sum(log, diag(N)) + logdet(I + U' * A * U))
    @test logpdf(d, hcat(μ, data)) ≈ logpdf(reference, hcat(μ, data))
    @test isfinite(logpdf(d, rand(d)))
    @test size(rand(d, 4)) == (length(data), 4)

    full_rank = projected(count(mask))
    parameters(x) = merge(Λ, (; H0 = x[1], γ = x[2], Ξ₀ = x[3]))
    score(obs, x) = logpdf(distribution(obs, background_moments(model, parameters(x), obs)), data)
    x = [Λ.H0, Λ.γ, Λ.Ξ₀]
    @test score(full_rank, x) ≈ score(full, x) atol = 1.0e-12 rtol = 0
    @test ForwardDiff.gradient(x -> score(full_rank, x), x) ≈
        ForwardDiff.gradient(x -> score(full, x), x) rtol = 1.0e-10

    @test_throws ArgumentError projected(0)
    @test_throws ArgumentError projected(count(mask) + 1)
    @test_throws ArgumentError projected(1.5)
    @test_throws ArgumentError background_moments(_projection_catalog(), Λ, obs)
    @test_throws ArgumentError distribution(projected(2), m)
    @test_throws ArgumentError covariance(projected(2), m)
    @test_throws ArgumentError DetectorAndShotNoise(
        _DETECTORS, [5.0, 65.0, 95.0], sky; observation_time = 1.0, mask,
        shot_noise = ShotNoise.Projected(model, Λ₀; rank = 2)
    )
    @test_throws ArgumentError DetectorAndShotNoise(
        _DETECTORS, [5.0, 65.0, 95.0], sky; observation_time = 1.0, mask,
        shot_noise = ShotNoise.Fixed(model, Λ₀)
    )
    @test_throws ArgumentError DetectorAndShotNoise(
        _DETECTORS, [30.0, 60.0], sky; observation_time = 1.0,
        shot_noise = ShotNoise.Projected(_reweighted_model(), Λ₀; rank = 2)
    )
end

@testset "infinite-noise bins leave the data vector" begin
    # Below the detector band the noise is infinite; Python drops those bins.
    frequencies = [1.0, 2.0, 3.0, 4.0, 5.0]
    sigma = cross_correlation_standard_deviation(_DETECTORS, frequencies; observation_time = 1.0)
    in_band = isfinite.(sigma)
    @test any(in_band) && !all(in_band)
    obs = DetectorNoise(_DETECTORS, frequencies; observation_time = 1.0)
    @test analysis_mask(obs) == in_band
    @test diag(obs.variance) == vec(permutedims(sigma))[findall(vec(permutedims(in_band)))] .^ 2
    @test all(isfinite, diag(obs.variance))
end

@testset "QR mean compression resolves a small residual near a large signal" begin
    W = 1.0e8 .* [1.0 0.0; 0.0 1.0; 1.0 1.0; 1.0 -1.0]
    a = [2.0, 3.0]
    b = W * a + [0.002, -0.003, 0.005, -0.004]
    mean = GWBackground._compress_mean(W, b)
    @test GWBackground._residual_norm2(mean, a) ≈ sum(abs2, b - W * a) rtol = 1.0e-4
end

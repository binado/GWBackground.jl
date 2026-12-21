using BackgroundCosmology: FlatLCDM, luminosity_distance
using Distributions: logpdf, mean
using ForwardDiff
using GWBackground:
    AbstractBackground,
    CompactBinaryBackground,
    CrossCorrelationEstimator,
    GWBackground,
    InspiralBackground,
    Network,
    ReferenceIntensityCatalog,
    Reweighting,
    ShotNoise,
    SkySample,
    cross_correlation_vector,
    distribution,
    expected_cross_correlation,
    likelihood,
    loglikelihood
using LinearAlgebra: diag
using GWDistributions: year_to_second
using Test

function _compressed_test_catalog(;
    frequencies = [1.0, 10.0, 30.0, 60.0, 120.0],
    merger_rate = (z, Λ) -> Λ.R₀ * (1 + z)^Λ.γ,
    weighting = nothing,
)
    cosmology = FlatLCDM(67.66, 0.3)
    nfreq = length(frequencies)
    intensity = hcat(
        range(1.0e-43, 4.0e-43; length = nfreq),
        range(3.0e-43, 1.0e-43; length = nfreq),
    )
    catalog = ReferenceIntensityCatalog(;
        frequencies,
        intensity,
        intrinsic = (mass_1 = [30.0, 36.0], mass_2 = [20.0, 29.0]),
        proposal_log_prob = zeros(2),
        reference_redshift = 0.05,
        reference_distance = luminosity_distance(cosmology, 0.05),
    )
    if weighting === nothing
        return CompactBinaryBackground(
            catalog;
            num_redshift_nodes = 6,
            merger_rate,
            minimum_redshift = 0.05,
            maximum_redshift = 1.2,
        )
    end
    return CompactBinaryBackground(
        catalog;
        num_redshift_nodes = 6,
        merger_rate,
        minimum_redshift = 0.05,
        maximum_redshift = 1.2,
        weighting,
    )
end

struct _CustomToyBackground <: AbstractBackground end
GWBackground.spectral_density(
    ::_CustomToyBackground,
    frequencies::AbstractVector{<:Real},
    Λ::NamedTuple,
) = Λ.A .* (frequencies ./ 30.0).^Λ.α

const _COMP_DETECTORS = Network([:H1, :L1, :V1])
const _COMP_SKY = SkySample([0.2, 1.4, 2.6, 4.0], [0.3, -0.4, 0.8, -0.2], fill(0.25, 4))
const _COMP_Λ₀ = (; H₀ = 67.66, Ωₘ = 0.3, R₀ = 35.0, γ = 1.8)

# One effective segment spanning `observation_time` Julian years.
function _compressed_estimator(network, frequencies, observation_time)
    return CrossCorrelationEstimator(
        network,
        frequencies;
        num_segments = 1,
        segment_duration = year_to_second(observation_time),
    )
end

@testset "Compressed and projected likelihood dispatch" begin
    uniform_bg = _compressed_test_catalog()
    reweighted_bg = _compressed_test_catalog(; weighting = Reweighting(
        (intrinsic, Λ) -> [-0.5 * ((intrinsic.mass_1[i] - Λ.μ) / 2.0)^2 for i in 1:2],
    ))
    inspiral_bg = InspiralBackground(
        (z, Λ) -> Λ.R₀;
        minimum_redshift = 0.0,
        maximum_redshift = 1.0,
        minimum_component_mass = 10.0,
        maximum_component_mass = 30.0,
        redshift_quadrature_order = 8,
    )
    frequencies = [20.0, 40.0, 60.0]
    X = ones(3, 3)

    corr_none = distribution(
        _compressed_estimator(_COMP_DETECTORS, frequencies, 0.5),
        uniform_bg,
    )
    corr_fixed = distribution(
        _compressed_estimator(_COMP_DETECTORS, frequencies, 0.5),
        uniform_bg;
        shot_noise = ShotNoise.Fixed(_COMP_Λ₀),
        sky = _COMP_SKY,
    )
    corr_proj = distribution(
        _compressed_estimator(_COMP_DETECTORS, frequencies, 0.5),
        uniform_bg;
        shot_noise = ShotNoise.Projected(_COMP_Λ₀; rank = 3),
        sky = _COMP_SKY,
    )
    corr_full = distribution(
        _compressed_estimator(_COMP_DETECTORS, frequencies, 0.5),
        uniform_bg;
        shot_noise = ShotNoise.Full(),
        sky = _COMP_SKY,
    )

    @test likelihood(corr_none, X) isa GWBackground._CompressedLikelihood
    @test likelihood(corr_fixed, X) isa GWBackground._CompressedLikelihood
    @test likelihood(corr_proj, X) isa GWBackground._CompressedProjectedLikelihood
    @test likelihood(corr_full, X) isa GWBackground._DirectLikelihood

    for shot_noise in (
            ShotNoise.None(),
            ShotNoise.Fixed(merge(_COMP_Λ₀, (; μ = 32.0))),
            ShotNoise.Full(),
        )
        corr_rew = distribution(
            _compressed_estimator(_COMP_DETECTORS, frequencies, 0.5),
            reweighted_bg;
            shot_noise,
            sky = _COMP_SKY,
        )
        @test likelihood(corr_rew, X) isa GWBackground._DirectLikelihood
    end

    corr_insp = distribution(
        _compressed_estimator(_COMP_DETECTORS, frequencies, 0.5),
        inspiral_bg,
    )
    corr_toy = distribution(
        _compressed_estimator(_COMP_DETECTORS, frequencies, 0.5),
        _CustomToyBackground(),
    )
    @test likelihood(corr_insp, X) isa GWBackground._DirectLikelihood
    @test likelihood(corr_toy, X) isa GWBackground._DirectLikelihood
end

@testset "Compressed and projected likelihoods match direct oracle and gradients" begin
    bg = _compressed_test_catalog()
    params(x) = (; H₀ = x[1], Ωₘ = x[2], R₀ = x[3], γ = x[4])
    x_points = [[67.66, 0.3, 35.0, 1.8], [72.1, 0.27, 48.5, 2.4]]

    configs = [
        (;
            label = "unmasked",
            frequencies = [20.0, 40.0, 60.0, 80.0],
            mask = nothing,
            rank = 4,
        ),
        (;
            label = "vector mask",
            frequencies = [20.0, 40.0, 60.0, 80.0],
            mask = [true, false, true, true],
            rank = 3,
        ),
        (;
            label = "matrix mask",
            frequencies = [20.0, 40.0, 60.0],
            mask = Bool[1 0 1; 1 1 0; 0 1 1],
            rank = 2,
        ),
        (;
            label = "out-of-band",
            frequencies = [1.0, 2.0, 3.0, 4.0, 5.0],
            mask = nothing,
            rank = 1,
        ),
    ]

    for cfg in configs
        @testset "$(cfg.label)" begin
            shot_options = (
                ShotNoise.None(),
                ShotNoise.Fixed(_COMP_Λ₀),
                ShotNoise.Projected(_COMP_Λ₀; rank = cfg.rank),
            )
            for shot_noise in shot_options
                corr = distribution(
                    _compressed_estimator(_COMP_DETECTORS, cfg.frequencies, 0.6),
                    bg;
                    mask = cfg.mask,
                    shot_noise,
                    sky = _COMP_SKY,
                )
                μ₀ = expected_cross_correlation(corr, _COMP_Λ₀)
                σ = reshape(sqrt.(diag(corr.variance)), 1, :)
                X = μ₀ .+ 0.25 .* sin.(1:3) .* cos.(1:length(cfg.frequencies))' .* mean(σ)

                ℒ_comp = likelihood(corr, X)
                ℒ_dir = GWBackground._direct_likelihood(corr, X)
                x_vec = cross_correlation_vector(corr, X)

                for xv in x_points
                    Λ = params(xv)
                    ev_comp = GWBackground._evaluate_likelihood(ℒ_comp, Λ)
                    ev_dir = GWBackground._evaluate_likelihood(ℒ_dir, Λ)

                    @test ev_comp.loglikelihood ≈
                        ev_dir.loglikelihood atol = 1.0e-10 rtol = 0
                    @test ev_comp.loglikelihood ≈
                        logpdf(corr(Λ), x_vec) atol = 1.0e-10 rtol = 0
                    @test loglikelihood(ℒ_comp, Λ) == ev_comp.loglikelihood
                    @test ev_comp.total_merger_rate ≈
                        ev_dir.total_merger_rate atol = 1.0e-12 rtol = 0
                    @test ev_comp.importance_relative_ess == 1.0
                    @test ev_dir.importance_relative_ess == 1.0

                    g_comp = ForwardDiff.gradient(v -> loglikelihood(ℒ_comp, params(v)), xv)
                    g_dir = ForwardDiff.gradient(v -> loglikelihood(ℒ_dir, params(v)), xv)
                    g_dist = ForwardDiff.gradient(v -> logpdf(corr(params(v)), x_vec), xv)
                    @test g_comp ≈ g_dir rtol = 1.0e-10 atol = 1.0e-12
                    @test g_comp ≈ g_dist rtol = 1.0e-10 atol = 1.0e-12
                end
            end
        end
    end
end

@testset "Full-rank ShotNoise.Projected matches ShotNoise.Full" begin
    bg = _compressed_test_catalog()
    frequencies = [20.0, 45.0, 70.0]
    mask = Bool[1 0 1; 1 1 0; 0 1 1]
    n_counted = count(mask)
    Λ₀ = merge(_COMP_Λ₀, (; R₀ = 200.0))

    corr_full = distribution(
        _compressed_estimator(_COMP_DETECTORS, frequencies, 0.5),
        bg;
        mask,
        shot_noise = ShotNoise.Full(),
        sky = _COMP_SKY,
    )
    corr_proj = distribution(
        _compressed_estimator(_COMP_DETECTORS, frequencies, 0.5),
        bg;
        mask,
        shot_noise = ShotNoise.Projected(Λ₀; rank = n_counted),
        sky = _COMP_SKY,
    )
    X = expected_cross_correlation(corr_full, Λ₀)
    ℒ_full = likelihood(corr_full, X)
    ℒ_proj = likelihood(corr_proj, X)
    @test ℒ_full isa GWBackground._DirectLikelihood
    @test ℒ_proj isa GWBackground._CompressedProjectedLikelihood

    params(x) = (; H₀ = x[1], Ωₘ = x[2], R₀ = x[3], γ = x[4])
    for xv in ([67.66, 0.3, 200.0, 1.8], [71.0, 0.28, 350.0, 2.2])
        Λ = params(xv)
        @test loglikelihood(ℒ_proj, Λ) ≈ loglikelihood(ℒ_full, Λ) atol = 1.0e-10 rtol = 0
        @test ForwardDiff.gradient(v -> loglikelihood(ℒ_proj, params(v)), xv) ≈
            ForwardDiff.gradient(
                v -> loglikelihood(ℒ_full, params(v)),
                xv,
            ) rtol = 1.0e-10 atol = 1.0e-12
    end
end

@testset "Compressed and projected rejection semantics and error propagation" begin
    frequencies = [20.0, 45.0, 70.0]
    X = zeros(3, 3)
    bad_rate_bg = _compressed_test_catalog(;
        merger_rate = (z, Λ) -> Λ.R₀ > 100 ? NaN : Λ.R₀ * (1 + z)^Λ.γ,
    )
    for shot_noise in (
            ShotNoise.None(),
            ShotNoise.Fixed(_COMP_Λ₀),
            ShotNoise.Projected(_COMP_Λ₀; rank = 2),
        )
        corr = distribution(
            _compressed_estimator(_COMP_DETECTORS, frequencies, 0.5),
            bad_rate_bg;
            shot_noise,
            sky = _COMP_SKY,
        )
        ℒ = likelihood(corr, X)
        @test loglikelihood(ℒ, merge(_COMP_Λ₀, (; R₀ = NaN))) == -Inf
        @test loglikelihood(ℒ, merge(_COMP_Λ₀, (; R₀ = Inf))) == -Inf
        @test loglikelihood(ℒ, merge(_COMP_Λ₀, (; R₀ = 200.0))) == -Inf
    end

    # Non-PD B + I in Projected -> -Inf without throwing PosDefException
    corr_proj = distribution(
        _compressed_estimator(_COMP_DETECTORS, frequencies, 0.5),
        _compressed_test_catalog();
        shot_noise = ShotNoise.Projected(_COMP_Λ₀; rank = 2),
        sky = _COMP_SKY,
    )
    ℒ_proj = likelihood(corr_proj, X)
    @test loglikelihood(ℒ_proj, merge(_COMP_Λ₀, (; R₀ = -1.0e30))) == -Inf

    # Programming errors inside merger_rate propagate untouched
    field_err_bg = _compressed_test_catalog(;
        merger_rate = (z, Λ) -> Λ.R₀ > 100 ? Λ.nonexistent_field : Λ.R₀ * (1 + z)^Λ.γ,
    )
    bounds_err_bg = _compressed_test_catalog(;
        merger_rate = (z, Λ) -> Λ.R₀ > 100 ? [1.0][2] : Λ.R₀ * (1 + z)^Λ.γ,
    )
    Λ_trigger = merge(_COMP_Λ₀, (; R₀ = 200.0))
    for shot_noise in (ShotNoise.None(), ShotNoise.Projected(_COMP_Λ₀; rank = 2))
        ℒ_field = likelihood(
            distribution(
                _compressed_estimator(_COMP_DETECTORS, frequencies, 0.5),
                field_err_bg;
                shot_noise,
                sky = _COMP_SKY,
            ),
            X,
        )
        ℒ_bounds = likelihood(
            distribution(
                _compressed_estimator(_COMP_DETECTORS, frequencies, 0.5),
                bounds_err_bg;
                shot_noise,
                sky = _COMP_SKY,
            ),
            X,
        )
        @test_throws FieldError loglikelihood(ℒ_field, Λ_trigger)
        @test_throws BoundsError loglikelihood(ℒ_bounds, Λ_trigger)
    end
end

@testset "Compressed vs direct warmed-up timing and allocations" begin
    frequencies = collect(range(20.0, 110.0; length = 40))
    bg = _compressed_test_catalog(; frequencies = collect(range(10.0, 120.0; length = 40)))
    corr_none = distribution(_compressed_estimator(_COMP_DETECTORS, frequencies, 1.0), bg)
    corr_proj = distribution(
        _compressed_estimator(_COMP_DETECTORS, frequencies, 1.0),
        bg;
        shot_noise = ShotNoise.Projected(_COMP_Λ₀; rank = 8),
        sky = _COMP_SKY,
    )
    X = expected_cross_correlation(corr_none, _COMP_Λ₀)

    for (label, corr) in (("ShotNoise.None", corr_none), ("ShotNoise.Projected", corr_proj))
        ℒ_comp = likelihood(corr, X)
        ℒ_dir = GWBackground._direct_likelihood(corr, X)

        # Warm up both paths outside the timed loop
        @test loglikelihood(ℒ_comp, _COMP_Λ₀) ≈
            loglikelihood(ℒ_dir, _COMP_Λ₀) atol = 1.0e-10

        n_eval = 50
        alloc_comp = @allocated for _ in 1:n_eval
            loglikelihood(ℒ_comp, _COMP_Λ₀)
        end
        alloc_dir = @allocated for _ in 1:n_eval
            loglikelihood(ℒ_dir, _COMP_Λ₀)
        end

        t_comp = @elapsed for _ in 1:n_eval
            loglikelihood(ℒ_comp, _COMP_Λ₀)
        end
        t_dir = @elapsed for _ in 1:n_eval
            loglikelihood(ℒ_dir, _COMP_Λ₀)
        end

        @info "Compressed vs Direct ($label, N=$(length(corr.index)), $n_eval evals)" t_comp t_dir alloc_comp alloc_dir
        @test alloc_comp <= alloc_dir
    end
end

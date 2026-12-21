using BackgroundCosmology: FlatLCDM, luminosity_distance
using ForwardDiff
using GWBackground:
    AbstractBackground,
    CompactBinaryBackground,
    GWBackground,
    InspiralBackground,
    ReferenceIntensityCatalog,
    Reweighting,
    UniformWeights,
    background_moments,
    importance_relative_ess,
    intensity_second_moment,
    spectral_density,
    total_merger_rate
using Test

struct _PowerLawBackground <: AbstractBackground
    pivot::Float64
end

GWBackground.spectral_density(bg::_PowerLawBackground, frequencies, Λ::NamedTuple) = [
    Λ.A * (f / bg.pivot)^Λ.α
    for f in frequencies
]

@testset "custom AbstractBackground minimal extension point" begin
    bg = _PowerLawBackground(40.0)
    f1 = [20.0, 40.0, 80.0]
    f2 = [15.0, 30.0, 60.0, 120.0]
    Λ = (; A = 1.0e-45, α = -2.3)

    sd1 = spectral_density(bg, f1)
    bm1 = background_moments(bg, f1)
    @test sd1(Λ) == spectral_density(bg, f1, Λ)
    @test bm1(Λ).spectral_density == sd1(Λ)
    @test bm1(Λ).intensity_second_moment === nothing
    @test bm1(Λ).total_merger_rate === nothing
    @test background_moments(bg, f1, Λ).spectral_density == sd1(Λ)

    sd2 = spectral_density(bg, f2)
    @test sd2(Λ) == spectral_density(bg, f2, Λ)
    @test sd1(Λ) == spectral_density(bg, f1, Λ)

    # Generic callable wrappers for optional methods return callables without recursion.
    @test intensity_second_moment(bg, f1) isa Function
    @test total_merger_rate(bg) isa Function
    @test importance_relative_ess(bg) isa Function

    g_bound = ForwardDiff.gradient(x -> sum(sd1((; A = x[1], α = x[2]))), [1.0e-45, -2.3])
    g_direct = ForwardDiff.gradient(
        x -> sum(spectral_density(bg, f1, (; A = x[1], α = x[2]))),
        [1.0e-45, -2.3],
    )
    @test g_bound ≈ g_direct
end

@testset "CompactBinaryBackground and InspiralBackground grid factories" begin
    cosmo = FlatLCDM(67.66, 0.3)
    ref_freqs = [10.0, 20.0, 40.0, 80.0, 160.0]
    intensity = hcat(
        (f -> 1.0e-46 * f^(-7 / 3)).(ref_freqs),
        (f -> 4.0e-46 * f^(-7 / 3)).(ref_freqs),
    )
    catalog = ReferenceIntensityCatalog(;
        frequencies = ref_freqs,
        intensity,
        intrinsic = (mass_1 = [1.3, 2.5], mass_2 = [1.1, 1.4]),
        proposal_log_prob = zeros(2),
        reference_redshift = 0.1,
        reference_distance = luminosity_distance(cosmo, 0.1),
    )

    rate(z, Λ) = Λ.R₀
    bg_uniform = CompactBinaryBackground(
        catalog;
        num_redshift_nodes = 8,
        merger_rate = rate,
        minimum_redshift = 0.1,
        maximum_redshift = 2.0,
        weighting = UniformWeights(),
    )
    log_prob(intrinsic, Λ) = [
        -0.5 * ((intrinsic.mass_1[i] - Λ.μ) / 0.4)^2
        for i in eachindex(intrinsic.mass_1)
    ]
    bg_reweighted = CompactBinaryBackground(
        catalog;
        num_redshift_nodes = 8,
        merger_rate = rate,
        minimum_redshift = 0.1,
        maximum_redshift = 2.0,
        weighting = Reweighting(log_prob),
    )
    bg_inspiral = InspiralBackground(
        rate;
        minimum_redshift = 0.0,
        maximum_redshift = 2.0,
        minimum_component_mass = 1.0,
        maximum_component_mass = 3.0,
        redshift_quadrature_order = 8,
    )

    f1 = [20.0, 40.0, 80.0]
    f2 = [15.0, 35.0, 70.0, 120.0]
    Λ = (; H₀ = 67.66, Ωₘ = 0.3, R₀ = 100.0, μ = 1.7)

    for bg in (bg_uniform, bg_reweighted)
        sd1 = spectral_density(bg, f1)
        m1 = intensity_second_moment(bg, f1)
        bm1 = background_moments(bg, f1)
        s1_before = sd1(Λ)
        m1_before = m1(Λ)

        sd2 = spectral_density(bg, f2)
        m2 = intensity_second_moment(bg, f2)
        bm2 = background_moments(bg, f2)
        @test sd2(Λ) ≈ spectral_density(bg, f2, Λ)
        @test m2(Λ) ≈ intensity_second_moment(bg, f2, Λ)
        @test bm2(Λ).spectral_density ≈ background_moments(bg, f2, Λ).spectral_density
        @test bm2(Λ).intensity_second_moment ≈
            background_moments(bg, f2, Λ).intensity_second_moment
        @test bm2(Λ).total_merger_rate ≈ background_moments(bg, f2, Λ).total_merger_rate

        # Binding f2 does not mutate f1's bound callables.
        @test sd1(Λ) == s1_before
        @test m1(Λ) == m1_before
        @test sd1(Λ) ≈ spectral_density(bg, f1, Λ)
        @test m1(Λ) ≈ intensity_second_moment(bg, f1, Λ)
        @test bm1(Λ).spectral_density ≈ background_moments(bg, f1, Λ).spectral_density
        @test bm1(Λ).intensity_second_moment ≈
            background_moments(bg, f1, Λ).intensity_second_moment
        @test bm1(Λ).total_merger_rate ≈ background_moments(bg, f1, Λ).total_merger_rate

        # Grid-independent callables.
        @test total_merger_rate(bg)(Λ) == total_merger_rate(bg, Λ)
        @test importance_relative_ess(bg)(Λ) == importance_relative_ess(bg, Λ)
    end

    # InspiralBackground on two grids.
    insp_sd1 = spectral_density(bg_inspiral, f1)
    insp_bm1 = background_moments(bg_inspiral, f1)
    insp_s1_before = insp_sd1(Λ)
    insp_sd2 = spectral_density(bg_inspiral, f2)
    @test insp_sd2(Λ) ≈ spectral_density(bg_inspiral, f2, Λ)
    @test insp_sd1(Λ) == insp_s1_before
    @test insp_sd1(Λ) ≈ spectral_density(bg_inspiral, f1, Λ)
    @test insp_bm1(Λ).spectral_density ≈
        background_moments(bg_inspiral, f1, Λ).spectral_density
    @test insp_bm1(Λ).intensity_second_moment === nothing
    @test insp_bm1(Λ).total_merger_rate === nothing

    # ForwardDiff gradients through bound callables match direct evaluation.
    sd_uni = spectral_density(bg_uniform, f1)
    m_uni = intensity_second_moment(bg_uniform, f1)
    @test ForwardDiff.gradient(
        x -> sum(sd_uni((; H₀ = x[1], Ωₘ = 0.3, R₀ = x[2]))),
        [67.66, 100.0],
    ) ≈
        ForwardDiff.gradient(
            x -> sum(spectral_density(bg_uniform, f1, (; H₀ = x[1], Ωₘ = 0.3, R₀ = x[2]))),
            [67.66, 100.0],
        )
    @test ForwardDiff.gradient(
        x -> sum(m_uni((; H₀ = x[1], Ωₘ = 0.3, R₀ = x[2]))),
        [67.66, 100.0],
    ) ≈
        ForwardDiff.gradient(
            x -> sum(intensity_second_moment(
                bg_uniform,
                f1,
                (; H₀ = x[1], Ωₘ = 0.3, R₀ = x[2]),
            )),
            [67.66, 100.0],
        )

    sd_rew = spectral_density(bg_reweighted, f1)
    m_rew = intensity_second_moment(bg_reweighted, f1)
    @test ForwardDiff.gradient(
        x -> sum(sd_rew((; H₀ = x[1], Ωₘ = 0.3, R₀ = x[2], μ = x[3]))),
        [67.66, 100.0, 1.7],
    ) ≈
        ForwardDiff.gradient(
            x -> sum(spectral_density(
                bg_reweighted,
                f1,
                (; H₀ = x[1], Ωₘ = 0.3, R₀ = x[2], μ = x[3]),
            )),
            [67.66, 100.0, 1.7],
        )
    @test ForwardDiff.gradient(
        x -> sum(m_rew((; H₀ = x[1], Ωₘ = 0.3, R₀ = x[2], μ = x[3]))),
        [67.66, 100.0, 1.7],
    ) ≈
        ForwardDiff.gradient(
            x -> sum(intensity_second_moment(
                bg_reweighted,
                f1,
                (; H₀ = x[1], Ωₘ = 0.3, R₀ = x[2], μ = x[3]),
            )),
            [67.66, 100.0, 1.7],
        )

    insp_sd = spectral_density(bg_inspiral, f1)
    x = [Λ.H₀, Λ.Ωₘ, Λ.R₀]
    params(v) = (; H₀ = v[1], Ωₘ = v[2], R₀ = v[3])
    g_bound = ForwardDiff.gradient(v -> sum(insp_sd(params(v))), x)
    g_direct = ForwardDiff.gradient(
        v -> sum(spectral_density(bg_inspiral, f1, params(v))),
        x,
    )
    @test g_bound ≈ g_direct
    @test g_bound[1] ≈ -sum(insp_sd(Λ)) / Λ.H₀ rtol = 1.0e-12

    # Bound callables reuse prepared grid state across repeated calls.
    @test any(
        name -> getfield(sd_uni, name) isa GWBackground._PreparedCompactBinaryBackground,
        propertynames(sd_uni),
    )
    @test any(
        name -> getfield(m_uni, name) isa GWBackground._PreparedCompactBinaryBackground &&
            getfield(sd_uni, name) !== getfield(m_uni, name),
        propertynames(m_uni),
    )
    @test any(
        name -> getfield(insp_sd, name) isa GWBackground._PreparedInspiralBackground,
        propertynames(insp_sd),
    )
    sd_uni(Λ)
    spectral_density(bg_uniform, f1, Λ)
    @test (@allocated sd_uni(Λ)) < (@allocated spectral_density(bg_uniform, f1, Λ))
    insp_sd(Λ)
    spectral_density(bg_inspiral, f1, Λ)
    @test (@allocated insp_sd(Λ)) < (@allocated spectral_density(bg_inspiral, f1, Λ))
end

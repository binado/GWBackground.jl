using FrequencyDomainWaveforms: TaylorF2
using ForwardDiff
using Hubble:
    E,
    FlatLCDM,
    FlatWCDM,
    comoving_volume_element,
    hubble_distance,
    luminosity_distance,
    solve
using GWDistributions: JULIAN_YEAR_SEC, OrderedUniformSourceMassPair
using GWBackground:
    CompactBinaryBackground,
    GWBackground,
    ReferenceIntensityCatalog,
    Reweighting,
    UniformWeights,
    background_moments,
    importance_relative_ess,
    intensity_second_moment,
    phinney_kernel,
    propagation_distance_ratio,
    relative_ess,
    spectral_density,
    total_merger_rate
using Distributions: logpdf
using StructArrays: StructArray
using Test

const _COSMOLOGY = FlatLCDM(67.66, 0.3)

function _catalog(first, second)
    frequencies = [10.0, 20.0, 40.0, 80.0, 160.0]
    intensity = hcat(first, second)
    return ReferenceIntensityCatalog(;
        frequencies,
        intensity,
        intrinsic = (source_frame_mass_1 = [1.3, 2.5], source_frame_mass_2 = [1.1, 1.4]),
        proposal_log_prob = zeros(2),
        reference_redshift = 0.1,
        reference_distance = luminosity_distance(_COSMOLOGY, 0.1),
    )
end

_rate(z, Λ) = Λ.R₀

const _FREQS = [20.0, 40.0, 80.0]

function _model(catalog; weighting = UniformWeights())
    return CompactBinaryBackground(
        catalog;
        num_redshift_nodes = 8,
        merger_rate = _rate,
        minimum_redshift = 0.1,
        maximum_redshift = 2.0,
        weighting,
    )
end

const _Λ = (; H₀ = 67.66, Ωₘ = 0.3, R₀ = 100.0)

@testset "reference catalog spectrum" begin
    catalog = _catalog(
        (f -> 1.0e-46 * f^(-7 / 3)).([10.0, 20.0, 40.0, 80.0, 160.0]),
        (f -> 4.0e-46 * f^(-7 / 3)).([10.0, 20.0, 40.0, 80.0, 160.0]),
    )
    matched = _model(catalog)
    spectrum = spectral_density(matched, _FREQS, _Λ)
    moment = intensity_second_moment(matched, _FREQS, _Λ)
    @test importance_relative_ess(matched, _Λ) ≈ 1.0
    @test all(spectrum .> 0)
    @test moment ≈ transpose(moment)
    @test total_merger_rate(matched, _Λ) > 0
    louder = merge(_Λ, (; R₀ = 200.0))
    @test spectral_density(matched, _FREQS, louder) ≈ 2 .* spectrum
    @test total_merger_rate(matched, louder) ≈ 2 * total_merger_rate(matched, _Λ)
    farther = merge(_Λ, (; H₀ = 2 * _Λ.H₀))
    @test spectral_density(matched, _FREQS, farther) ≈ spectrum ./ 2
    # Ξ(0) = 1 for any xi_0; a nonzero xi_n moves Ξ away from one across the window.
    modified = merge(_Λ, (; xi_0 = 2.0, xi_n = 1.0))
    @test all(spectral_density(matched, _FREQS, modified) .< spectrum)
    @test_throws ArgumentError CompactBinaryBackground(
        catalog;
        num_redshift_nodes = 4,
        merger_rate = _rate,
        minimum_redshift = 0.0,
        maximum_redshift = 1.0,
    )
    # Observed frequency below catalog minimum throws, as do duplicate/1-element reference frequencies.
    @test_throws ArgumentError spectral_density(matched, [5.0, 20.0], _Λ)
    @test_throws ArgumentError ReferenceIntensityCatalog(;
        frequencies = [10.0],
        intensity = fill(1.0e-46, 1, 1),
        intrinsic = (mass_1 = [1.4],),
        proposal_log_prob = [0.0],
        reference_redshift = 0.1,
        reference_distance = 100.0,
    )
    @test_throws ArgumentError ReferenceIntensityCatalog(;
        frequencies = [10.0, 10.0],
        intensity = fill(1.0e-46, 2, 1),
        intrinsic = (mass_1 = [1.4],),
        proposal_log_prob = [0.0],
        reference_redshift = 0.1,
        reference_distance = 100.0,
    )
    @test relative_ess([-Inf, -Inf]) == 0.0

    wcdm_model = CompactBinaryBackground(
        catalog;
        num_redshift_nodes = 8,
        merger_rate = _rate,
        minimum_redshift = 0.1,
        maximum_redshift = 2.0,
        cosmology = FlatWCDM,
    )
    @test spectral_density(wcdm_model, _FREQS, merge(_Λ, (; w0 = -0.8))) ≉ spectrum

    # A callable reparametrises the cosmology; a type is built from `Λ` without dynamic
    # dispatch, and a callable that does not return a cosmology is rejected.
    reduced = CompactBinaryBackground(
        catalog;
        num_redshift_nodes = 8,
        merger_rate = _rate,
        minimum_redshift = 0.1,
        maximum_redshift = 2.0,
        cosmology = Λ -> FlatLCDM(100 * Λ.h, Λ.Ωₘ),
    )
    @test spectral_density(reduced, _FREQS, (; h = _Λ.H₀ / 100, Ωₘ = _Λ.Ωₘ, R₀ = _Λ.R₀)) ≈
        spectrum
    @inferred spectral_density(matched, _FREQS, _Λ)
    not_a_cosmology = CompactBinaryBackground(
        catalog;
        num_redshift_nodes = 4,
        merger_rate = _rate,
        minimum_redshift = 0.1,
        maximum_redshift = 1.0,
        cosmology = Λ -> Λ.H₀,
    )
    @test_throws TypeError spectral_density(not_a_cosmology, [20.0, 40.0], _Λ)

    # Differentiating intensity_second_moment w.r.t. R₀ or H₀.
    dR0 = ForwardDiff.derivative(
        r -> intensity_second_moment(matched, _FREQS, merge(_Λ, (; R₀ = r)))[1, 2],
        _Λ.R₀,
    )
    @test isfinite(dR0) && !iszero(dR0)
    dH₀ = ForwardDiff.derivative(
        h -> intensity_second_moment(matched, _FREQS, merge(_Λ, (; H₀ = h)))[1, 2],
        _Λ.H₀,
    )
    @test isfinite(dH₀) && !iszero(dH₀)
end

@testset "a shifted mass window reweights the catalog" begin
    masses = (source_frame_mass_1 = [1.4, 2.5], source_frame_mass_2 = [1.25, 1.4])
    proposal = OrderedUniformSourceMassPair(; low = 1.0, high = 3.0)
    target = OrderedUniformSourceMassPair(; low = 1.2, high = 1.7)
    proposal_log_prob = [
        logpdf(proposal, [masses.source_frame_mass_1[i], masses.source_frame_mass_2[i]])
        for i in 1:2
    ]
    catalog = ReferenceIntensityCatalog(;
        frequencies = [10.0, 20.0, 40.0, 80.0, 160.0],
        intensity = hcat(fill(1.0e-48, 5), fill(3.0e-48, 5)),
        intrinsic = masses,
        proposal_log_prob,
        reference_redshift = 0.1,
        reference_distance = luminosity_distance(_COSMOLOGY, 0.1),
    )
    function log_prob(intrinsic, _)
        return [
            logpdf(
                target,
                [intrinsic.source_frame_mass_1[i], intrinsic.source_frame_mass_2[i]],
            )
            for i in 1:2
        ]
    end
    shifted = _model(catalog; weighting = Reweighting(log_prob))
    @test importance_relative_ess(shifted, _Λ) ≈ 0.5
    @test spectral_density(shifted, _FREQS, _Λ) ≉
        spectral_density(_model(catalog), _FREQS, _Λ)
end

@testset "parameter-dependent importance weights are differentiable" begin
    catalog = _catalog(
        (f -> 1.0e-46 * f^(-7 / 3)).([10.0, 20.0, 40.0, 80.0, 160.0]),
        (f -> 4.0e-46 * f^(-7 / 3)).([10.0, 20.0, 40.0, 80.0, 160.0]),
    )
    function log_prob(intrinsic, Λ)
        return [
            -0.5 * ((intrinsic.source_frame_mass_1[i] - Λ.μ) / 0.4)^2
            for i in eachindex(intrinsic.source_frame_mass_1)
        ]
    end
    model = _model(catalog; weighting = Reweighting(log_prob))
    spectrum_at(μ) = spectral_density(model, _FREQS, merge(_Λ, (; μ)))[2]
    μ0 = 1.7
    gradient = ForwardDiff.derivative(spectrum_at, μ0)
    step = 1.0e-5
    finite = (spectrum_at(μ0 + step) - spectrum_at(μ0 - step)) / (2 * step)
    @test isfinite(gradient)
    @test gradient ≈ finite rtol = 1.0e-4
    moment_at(μ) = intensity_second_moment(model, _FREQS, merge(_Λ, (; μ)))[1, 2]
    moment_gradient = ForwardDiff.derivative(moment_at, μ0)
    moment_finite = (moment_at(μ0 + step) - moment_at(μ0 - step)) / (2 * step)
    @test moment_gradient ≈ moment_finite rtol = 1.0e-4
end

@testset "ReferenceIntensityCatalog generates face-on intensity" begin
    frequencies = range(20.0; step = 10.0, length = 8)
    samples = (mass_1 = [30.0, 36.0], mass_2 = [25.0, 29.0], phase = [0.0, 0.1])
    catalog = ReferenceIntensityCatalog(
        frequencies,
        TaylorF2(),
        samples;
        proposal_log_prob = zeros(2),
        reference_redshift = 0.2,
        cosmology = _COSMOLOGY,
    )
    @test size(catalog.intensity) == (length(frequencies), 2)
    @test catalog.reference_distance ≈ luminosity_distance(_COSMOLOGY, 0.2)
    @test any(catalog.intensity .> 0)

    # A batch of events builds the same catalog as its columns.
    batched = ReferenceIntensityCatalog(
        frequencies,
        TaylorF2(),
        StructArray(samples);
        proposal_log_prob = zeros(2),
        reference_redshift = 0.2,
        cosmology = _COSMOLOGY,
    )
    @test batched.intensity == catalog.intensity
    @test batched.intrinsic == samples
end

@testset "catalog and model reject invalid input" begin
    flat = fill(1.0e-46, 5)
    catalog = _catalog(flat, flat)
    # Non-finite or negative intensity.
    @test_throws ArgumentError _catalog([flat[1:4]; NaN], flat)
    @test_throws ArgumentError _catalog([flat[1:4]; -1.0], flat)
    # The positional constructor validates too, so it cannot bypass the checks.
    @test_throws ArgumentError ReferenceIntensityCatalog(
        [10.0, 5.0],
        ones(2, 1),
        (; m = [1.0]),
        zeros(1),
        0.1,
        100.0,
    )
    # Observed band above the catalog band.
    @test_throws ArgumentError spectral_density(_model(catalog), [20.0, 320.0], _Λ)
    # A wrong-length or NaN target density is an error, not a silent broadcast.
    @test_throws DimensionMismatch spectral_density(
        _model(catalog; weighting = Reweighting((x, Λ) -> zeros(3))),
        _FREQS,
        _Λ,
    )
    @test_throws ArgumentError spectral_density(
        _model(catalog; weighting = Reweighting((x, Λ) -> [NaN, 0.0])),
        _FREQS,
        _Λ,
    )
    @test_throws ArgumentError relative_ess([0.0, NaN])
    @test isnan(relative_ess([0.0, NaN]; strict = false))
    @test_throws ArgumentError relative_ess([0.0, Inf])
    # The rate is a scalar per redshift; a vector-valued callable is caught.
    bad_rate = CompactBinaryBackground(
        catalog;
        num_redshift_nodes = 4,
        merger_rate = (z, Λ) -> [1.0],
        minimum_redshift = 0.1,
        maximum_redshift = 1.0,
    )
    @test_throws TypeError spectral_density(bad_rate, [20.0, 40.0], _Λ)
end

@testset "Unweighted CompactBinaryBackground caches the contraction" begin
    catalog = _catalog(fill(1.0e-46, 5), 2.0e-46 .* [1.0, 0.9, 0.7, 0.4, 0.1])
    plain = _model(catalog)
    zero_weights = _model(catalog; weighting = Reweighting((x, Λ) -> zeros(2)))
    @test plain.weighting.mean_intensity isa Vector{Float64}
    @test zero_weights.weighting isa Reweighting
    # Uniform weights and an explicit zero log-weight reweighting agree exactly.
    @test spectral_density(plain, _FREQS, _Λ) ≈
        spectral_density(zero_weights, _FREQS, _Λ) rtol = 1.0e-13
    @test intensity_second_moment(plain, _FREQS, _Λ) ≈
        intensity_second_moment(zero_weights, _FREQS, _Λ) rtol = 1.0e-12
    @test importance_relative_ess(plain, _Λ) == 1.0
    @test importance_relative_ess(zero_weights, _Λ) ≈ 1.0
end

@testset "propagation distance ratio and Phinney kernel" begin
    z = [0.0, 0.5, 2.0]
    # Without xi_0 the propagation is GR, so the ratio is one.
    @test propagation_distance_ratio(z, (; H₀ = 70.0)) == ones(3)
    @test_throws ArgumentError propagation_distance_ratio(z, (; Ξ₀ = 1.5, Ξₙ = 2.0))
    @test_throws ArgumentError propagation_distance_ratio(z, (; xi_0 = 1.5))
    @test_throws ArgumentError propagation_distance_ratio(z, (; xi_n = 2.0))
    Λ = (; xi_0 = 1.5, xi_n = 2.0)
    @test propagation_distance_ratio(z, Λ) ≈ 1.5 .+ (1 - 1.5) ./ (1 .+ z).^2
    # At z = 0 the ratio is exactly one for any xi_n.
    @test propagation_distance_ratio([0.0], (; xi_0 = 1.7, xi_n = 3.0)) == [1.0]
    # The kernel is the documented closed form, linear in the rate.
    cosmology = FlatLCDM(67.66, 0.3)
    rate = [100.0, 200.0, 50.0]
    ratio = propagation_distance_ratio(z, Λ)
    kernel = phinney_kernel(z, rate, ratio, cosmology, 500.0)
    expected = [
        1.0e-9 /
            JULIAN_YEAR_SEC *
            4π *
            hubble_distance(cosmology) *
            500.0^2 *
            rate[i] /
            ((1 + z[i])^3 * E(cosmology, z[i]) * ratio[i]^2)
        for i in 1:3
    ]
    @test kernel ≈ expected rtol = 1.0e-13
    @test phinney_kernel(z, 2 .* rate, ratio, cosmology, 500.0) ≈ 2 .* kernel
end

@testset "catalog distances follow the cosmology solution" begin
    bg = _model(_catalog(fill(1.0e-46, 5), fill(2.0e-46, 5)))
    c = FlatLCDM(_Λ.H₀, _Λ.Ωₘ)
    sol = solve(c; grid = bg.redshift)
    table = GWBackground._redshift_distances(c, bg.redshift)
    @test table.luminosity_distance == luminosity_distance(sol)
    @test table.differential_comoving_volume == 4π .* comoving_volume_element(sol)
    @test table.luminosity_distance ≈
        luminosity_distance.(Ref(c), bg.redshift) rtol = 1.0e-6
    @test table.differential_comoving_volume ≈
        4π .* comoving_volume_element.(Ref(c), bg.redshift) rtol = 1.0e-6
    rate = fill(_Λ.R₀, length(bg.redshift))
    expected = sum(
        bg.redshift_weights .*
            (
                1.0e-9 .*
                    rate .*
                    table.differential_comoving_volume ./
                    ((1 .+ bg.redshift) .* JULIAN_YEAR_SEC)
            ),
    )
    @test total_merger_rate(bg, _Λ) ≈ expected rtol = 1.0e-12
end

@testset "log-frequency interpolation table" begin
    reference = log.([10.0, 20.0, 40.0, 80.0])
    query = reshape(log.([10.0, 15.0, 40.0, 80.0, 100.0]), 5, 1)
    indices, fractions = GWBackground._precompute_log_interp(query, reference)
    # Interior and edge points interpolate; a query above the top is flagged with index 0.
    @test indices[:, 1] == [1, 1, 3, 3, 0]
    @test fractions[1, 1] == 0.0
    @test fractions[2, 1] ≈ (log(15.0) - log(10.0)) / (log(20.0) - log(10.0))
    @test fractions[3, 1] == 0.0
    @test fractions[4, 1] == 1.0
    @test fractions[5, 1] == 0.0
    # A query below the bottom clamps to the first bin rather than extrapolating.
    below, below_fraction = GWBackground._precompute_log_interp(
        reshape([log(5.0)], 1, 1),
        reference,
    )
    @test below[1, 1] == 1 && below_fraction[1, 1] == 0.0
end

@testset "ForwardDiff extension and background moments" begin
    @test Base.get_extension(GWBackground, :GWBackgroundForwardDiffExt) !== nothing
    catalog = _catalog(fill(1.0e-46, 5), fill(2.0e-46, 5))
    model = _model(catalog)
    m = background_moments(model, _FREQS, _Λ)
    @test m.spectral_density ≈ spectral_density(model, _FREQS, _Λ)
    @test m.intensity_second_moment ≈ intensity_second_moment(model, _FREQS, _Λ)
    @test m.total_merger_rate ≈ total_merger_rate(model, _Λ)
end

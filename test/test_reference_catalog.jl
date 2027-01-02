using TestItems

@testsnippet ReferenceCatalogsSetup begin
    using PhenomWaveforms: TaylorF2
    using ForwardDiff
    using Hubble:
        E,
        FlatLCDM,
        FlatWCDM,
        comoving_volume_element,
        hubble_distance,
        luminosity_distance,
        solve
    using GWDistributions: JULIAN_YEAR_SEC, OrderedUniformSourceMassPair, Population
    using GWBackground:
        GWBackground,
        QuadrupolarInclination,
        ReferenceIntensityCatalog,
        phinney_kernel,
        relative_ess
    using Distributions: Normal, Uniform
    using Random: Xoshiro
    using StructArrays: StructArray

    const _COSMOLOGY = FlatLCDM(67.66, 0.3)

    function _catalog(first, second)
        frequencies = [10.0, 20.0, 40.0, 80.0, 160.0]
        intensity = hcat(first, second)
        return ReferenceIntensityCatalog(;
            frequencies,
            intensity,
            intrinsic = (
                source_frame_mass_1 = [1.3, 2.5],
                source_frame_mass_2 = [1.1, 1.4],
            ),
            proposal = _flat_proposal(:source_frame_mass_1, :source_frame_mass_2),
            inclination = QuadrupolarInclination(),
            reference_redshift = 0.1,
            reference_distance = luminosity_distance(_COSMOLOGY, 0.1),
        )
    end

    _rate(z, Λ) = Λ.R₀

    const _FREQS = [20.0, 40.0, 80.0]

    function _model(catalog; kwargs...)
        return _catalog_background(
            catalog;
            num_redshift_nodes = 8,
            merger_rate = _rate,
            minimum_redshift = 0.1,
            maximum_redshift = 2.0,
            kwargs...,
        )
    end

    const _Λ = (; H₀ = 67.66, Ωₘ = 0.3, R₀ = 100.0)
end

@testitem "reference catalog spectrum" setup = [
    BackgroundModels,
    ReferenceCatalogsSetup,
] begin
    @testset "reference catalog spectrum" begin
        catalog = _catalog(
            (f -> 1.0e-46 * f^(-7 / 3)).([10.0, 20.0, 40.0, 80.0, 160.0]),
            (f -> 4.0e-46 * f^(-7 / 3)).([10.0, 20.0, 40.0, 80.0, 160.0]),
        )
        matched = _model(catalog)
        spectrum = _strain_psd(matched, _FREQS, _Λ)
        moment = _second_moment(matched, _FREQS, _Λ)
        @test _expected_ess(matched, _Λ) ≈ 1.0
        @test all(spectrum .> 0)
        @test moment ≈ transpose(moment)
        @test _total_rate(matched, _Λ) > 0
        louder = merge(_Λ, (; R₀ = 200.0))
        @test _strain_psd(matched, _FREQS, louder) ≈ 2 .* spectrum
        @test _total_rate(matched, louder) ≈ 2 * _total_rate(matched, _Λ)
        farther = merge(_Λ, (; H₀ = 2 * _Λ.H₀))
        @test _strain_psd(matched, _FREQS, farther) ≈ spectrum ./ 2
        # A constant distance ratio rescales the spectrum by its inverse square.
        dimmer = _model(catalog; distance_ratio = (z, Λ) -> Λ.ratio)
        @test _strain_psd(dimmer, _FREQS, merge(_Λ, (; ratio = 2.0))) ≈ spectrum ./ 4
        @test_throws ArgumentError _catalog_background(
            catalog;
            num_redshift_nodes = 4,
            merger_rate = _rate,
            minimum_redshift = 0.0,
            maximum_redshift = 1.0,
        )
        # Observed frequency below catalog minimum throws, as do duplicate/1-element reference frequencies.
        @test_throws ArgumentError _strain_psd(matched, [5.0, 20.0], _Λ)
        @test_throws ArgumentError ReferenceIntensityCatalog(;
            frequencies = [10.0],
            intensity = fill(1.0e-46, 1, 1),
            intrinsic = (mass_1 = [1.4],),
            proposal = _flat_proposal(:mass_1),
            inclination = QuadrupolarInclination(),
            reference_redshift = 0.1,
            reference_distance = 100.0,
        )
        @test_throws ArgumentError ReferenceIntensityCatalog(;
            frequencies = [10.0, 10.0],
            intensity = fill(1.0e-46, 2, 1),
            intrinsic = (mass_1 = [1.4],),
            proposal = _flat_proposal(:mass_1),
            inclination = QuadrupolarInclination(),
            reference_redshift = 0.1,
            reference_distance = 100.0,
        )
        @test relative_ess([-Inf, -Inf]) == 0.0

        wcdm_model = _catalog_background(
            catalog;
            num_redshift_nodes = 8,
            merger_rate = _rate,
            minimum_redshift = 0.1,
            maximum_redshift = 2.0,
            cosmology = FlatWCDM,
        )
        @test _strain_psd(wcdm_model, _FREQS, merge(_Λ, (; w0 = -0.8))) ≉ spectrum

        # A callable reparametrises the cosmology; a type is built from `Λ` without dynamic
        # dispatch, and a callable that does not return a cosmology is rejected.
        reduced = _catalog_background(
            catalog;
            num_redshift_nodes = 8,
            merger_rate = _rate,
            minimum_redshift = 0.1,
            maximum_redshift = 2.0,
            cosmology = Λ -> FlatLCDM(100 * Λ.h, Λ.Ωₘ),
        )
        @test _strain_psd(reduced, _FREQS, (; h = _Λ.H₀ / 100, Ωₘ = _Λ.Ωₘ, R₀ = _Λ.R₀)) ≈
            spectrum
        @inferred _spectrum(matched, _FREQS)(_Λ)
        not_a_cosmology = _catalog_background(
            catalog;
            num_redshift_nodes = 4,
            merger_rate = _rate,
            minimum_redshift = 0.1,
            maximum_redshift = 1.0,
            cosmology = Λ -> Λ.H₀,
        )
        @test_throws TypeError _strain_psd(not_a_cosmology, [20.0, 40.0], _Λ)

        # Differentiating intensity_second_moment_rate w.r.t. R₀ or H₀.
        dR0 = ForwardDiff.derivative(
            r -> _second_moment(matched, _FREQS, merge(_Λ, (; R₀ = r)))[1, 2],
            _Λ.R₀,
        )
        @test isfinite(dR0) && !iszero(dR0)
        dH₀ = ForwardDiff.derivative(
            h -> _second_moment(matched, _FREQS, merge(_Λ, (; H₀ = h)))[1, 2],
            _Λ.H₀,
        )
        @test isfinite(dH₀) && !iszero(dH₀)
    end

    @testset "a shifted mass window reweights the catalog" begin
        masses = (source_frame_mass_1 = [1.4, 2.5], source_frame_mass_2 = [1.25, 1.4])
        mass_law(low, high) = Population(OrderedUniformSourceMassPair(; low, high))
        catalog = ReferenceIntensityCatalog(;
            frequencies = [10.0, 20.0, 40.0, 80.0, 160.0],
            intensity = hcat(fill(1.0e-48, 5), fill(3.0e-48, 5)),
            intrinsic = masses,
            proposal = mass_law(1.0, 3.0),
            inclination = QuadrupolarInclination(),
            reference_redshift = 0.1,
            reference_distance = luminosity_distance(_COSMOLOGY, 0.1),
        )
        shifted = _model(catalog; intrinsic = Λ -> mass_law(1.2, 1.7))
        evaluation = GWBackground._evaluate(_spectrum(shifted, _FREQS), _Λ)
        @test evaluation.importance_relative_ess ≈ 0.5
        @test _strain_psd(shifted, _FREQS, _Λ) ≉ _strain_psd(_model(catalog), _FREQS, _Λ)
    end

    @testset "parameter-dependent importance weights are differentiable" begin
        catalog = _catalog(
            (f -> 1.0e-46 * f^(-7 / 3)).([10.0, 20.0, 40.0, 80.0, 160.0]),
            (f -> 4.0e-46 * f^(-7 / 3)).([10.0, 20.0, 40.0, 80.0, 160.0]),
        )
        target(Λ) = Population(;
            source_frame_mass_1 = Normal(Λ.μ, 0.4),
            source_frame_mass_2 = _FLAT,
        )
        model = _model(catalog; intrinsic = target)
        spectrum_at(μ) = _strain_psd(model, _FREQS, merge(_Λ, (; μ)))[2]
        μ0 = 1.7
        gradient = ForwardDiff.derivative(spectrum_at, μ0)
        step = 1.0e-5
        finite = (spectrum_at(μ0 + step) - spectrum_at(μ0 - step)) / (2 * step)
        @test isfinite(gradient)
        @test gradient ≈ finite rtol = 1.0e-4
        moment_at(μ) = _second_moment(model, _FREQS, merge(_Λ, (; μ)))[1, 2]
        moment_gradient = ForwardDiff.derivative(moment_at, μ0)
        moment_finite = (moment_at(μ0 + step) - moment_at(μ0 - step)) / (2 * step)
        @test moment_gradient ≈ moment_finite rtol = 1.0e-4
    end
end

@testitem "reference catalog construction" setup = [
    BackgroundModels,
    ReferenceCatalogsSetup,
] begin
    @testset "ReferenceIntensityCatalog generates face-on intensity" begin
        frequencies = range(20.0; step = 10.0, length = 8)
        samples = (mass_1 = [30.0, 36.0], mass_2 = [25.0, 29.0], phase = [0.0, 0.1])
        proposal = _flat_proposal(:mass_1, :mass_2, :phase)
        catalog = ReferenceIntensityCatalog(frequencies, TaylorF2(), samples; proposal)
        @test size(catalog.intensity) == (length(frequencies), 2)
        @test catalog.reference_redshift == 0.0
        @test catalog.reference_distance == 1.0
        @test any(catalog.intensity .> 0)
        @test catalog.inclination === QuadrupolarInclination()

        # Reference distance sets only the stored scale and cancels in predictions.
        far = ReferenceIntensityCatalog(
            frequencies,
            TaylorF2(),
            samples;
            proposal,
            reference_distance = 100.0,
        )
        @test far.intensity ≈ catalog.intensity ./ 100.0^2 rtol = 1.0e-12
        window = (; minimum_redshift = 0.0, maximum_redshift = 1.0, num_redshift_nodes = 6)
        @test _strain_psd(
            _catalog_background(catalog; merger_rate = _rate, window...),
            [30.0, 50.0],
            _Λ,
        ) ≈
            _strain_psd(
                _catalog_background(far; merger_rate = _rate, window...),
                [30.0, 50.0],
                _Λ,
            ) rtol = 1.0e-12

        # A batch of events builds the same catalog as its columns.
        batched = ReferenceIntensityCatalog(
            frequencies,
            TaylorF2(),
            StructArray(samples);
            proposal,
            reference_redshift = 0.2,
            reference_distance = 50.0,
        )
        explicit = ReferenceIntensityCatalog(
            frequencies,
            TaylorF2(),
            samples;
            proposal,
            reference_redshift = 0.2,
            reference_distance = 50.0,
        )
        @test batched.intensity == explicit.intensity
        @test batched.intrinsic == samples
        @test batched.inclination === QuadrupolarInclination()

        # The rng overload draws directly from the proposal and matches an explicit draw.
        bounded = Population(; mass_1 = Uniform(25.0, 35.0), mass_2 = Uniform(15.0, 24.0))
        drawn = ReferenceIntensityCatalog(Xoshiro(11), frequencies, TaylorF2(), bounded, 4)
        manual = ReferenceIntensityCatalog(
            frequencies,
            TaylorF2(),
            rand(Xoshiro(11), bounded, 4);
            proposal = bounded,
        )
        @test drawn.intensity == manual.intensity
        @test drawn.intrinsic == manual.intrinsic
        @test drawn.proposal === bounded
        @test_throws ArgumentError ReferenceIntensityCatalog(
            Xoshiro(11),
            frequencies,
            TaylorF2(),
            bounded,
            0,
        )
        @test_throws ArgumentError ReferenceIntensityCatalog(
            frequencies,
            TaylorF2(),
            samples;
            proposal,
            reference_redshift = -0.1,
        )
        @test_throws ArgumentError ReferenceIntensityCatalog(
            frequencies,
            TaylorF2(),
            samples;
            proposal,
            reference_distance = 0.0,
        )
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
            _flat_proposal(:m),
            QuadrupolarInclination(),
            0.1,
            100.0,
        )
        # A catalog names its inclination model, and it must be one.
        columns_only = (;
            catalog.frequencies,
            catalog.intensity,
            catalog.intrinsic,
            catalog.proposal,
            catalog.reference_redshift,
            catalog.reference_distance,
        )
        @test_throws UndefKeywordError ReferenceIntensityCatalog(; columns_only...)
        @test_throws MethodError ReferenceIntensityCatalog(;
            columns_only...,
            inclination = nothing,
        )
        # Observed band above the catalog band.
        @test_throws ArgumentError _strain_psd(_model(catalog), [20.0, 320.0], _Λ)
        # A NaN target density is an error for a direct solve.
        nan_target(Λ) = Population(;
            source_frame_mass_1 = _LogDensity(m -> m < 2 ? NaN : 0.0),
            source_frame_mass_2 = _FLAT,
        )
        @test_throws ArgumentError _strain_psd(
            _model(catalog; intrinsic = nan_target),
            _FREQS,
            _Λ,
        )
        # The proposal describes the stored draws: same columns, without a redshift.
        columns(names...) = NamedTuple{names}(map(_ -> ones(2), names))
        with_proposal(intrinsic, proposal) = ReferenceIntensityCatalog(;
            catalog.frequencies,
            catalog.intensity,
            intrinsic,
            proposal,
            inclination = QuadrupolarInclination(),
            reference_redshift = 0.1,
            reference_distance = 100.0,
        )
        pair = _flat_proposal(:mass_1, :mass_2)
        @test with_proposal(columns(:mass_2, :mass_1), pair).proposal === pair
        @test_throws ArgumentError with_proposal(columns(:mass_1), pair)
        @test_throws ArgumentError with_proposal(columns(:mass_1, :mass_2, :phase), pair)
        @test_throws ArgumentError with_proposal(
            columns(:mass_1, :redshift),
            _flat_proposal(:mass_1, :redshift),
        )
        @test_throws DimensionMismatch with_proposal(
            (; mass_1 = ones(2), mass_2 = ones(3)),
            pair,
        )
        @test_throws ArgumentError relative_ess([0.0, NaN])
        @test isnan(relative_ess([0.0, NaN]; strict = false))
        @test_throws ArgumentError relative_ess([0.0, Inf])
        # The rate is a scalar per redshift; a vector-valued law is caught.
        bad_rate = _catalog_background(
            catalog;
            num_redshift_nodes = 4,
            merger_rate = (z, Λ) -> [1.0],
            minimum_redshift = 0.1,
            maximum_redshift = 1.0,
        )
        @test_throws MethodError _strain_psd(bad_rate, [20.0, 40.0], _Λ)
    end

    @testset "catalog distances follow the cosmology solution" begin
        bg = _model(_catalog(fill(1.0e-46, 5), fill(2.0e-46, 5)))
        prepared = _spectrum(bg, _FREQS).solver
        (; redshift, redshift_weights) = prepared
        c = FlatLCDM(_Λ.H₀, _Λ.Ωₘ)
        sol = GWBackground._distance_solution(prepared, (; cosmo = c))
        @test luminosity_distance(sol) == luminosity_distance(solve(c; grid = redshift))
        @test luminosity_distance(sol) ≈
            luminosity_distance.(Ref(c), redshift) rtol = 1.0e-6
        volume = 4π .* comoving_volume_element.(Ref(c), redshift)
        expected = sum(
            @. redshift_weights *
                1.0e-9 *
                _Λ.R₀ *
                volume /
                ((1 + redshift) * JULIAN_YEAR_SEC)
        )
        @test _total_rate(bg, _Λ) ≈ expected rtol = 1.0e-6
    end
end

@testitem "Phinney kernel and frequency interpolation" setup = [
    BackgroundModels,
    ReferenceCatalogsSetup,
] begin
    @testset "Phinney kernel" begin
        z = [0.0, 0.5, 2.0]
        # The kernel is the documented closed form, linear in the rate.
        cosmology = FlatLCDM(67.66, 0.3)
        rate = [100.0, 200.0, 50.0]
        ratio = [1.0, 1.2, 1.4]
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

    @testset "ForwardDiff extension is loaded" begin
        @test Base.get_extension(GWBackground, :GWBackgroundForwardDiffExt) !== nothing
    end
end

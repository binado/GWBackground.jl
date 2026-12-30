using TestItems

# Fixtures shared by the prediction and likelihood tests. A test "background" bundles the
# arguments of a prediction problem with the algorithm that solves it.
@testmodule BackgroundModels begin
    export _RateLaw,
        _LogDensity,
        _FLAT,
        _flat_proposal,
        _gaussian_target,
        _modified_propagation,
        _catalog_background,
        _projection_catalog,
        _DistinctInclination,
        _likelihood_population,
        _inspiral_background,
        _custom_background,
        _PowerLawToy,
        _POWER_LAW,
        _spectrum_problem,
        _moments_problem,
        _spectrum_solver,
        _moments_solver,
        _strain_psd,
        _moments,
        _second_moment,
        _total_rate,
        _expected_ess,
        _family,
        _shot_noise_components

    using CommonSolve: CommonSolve
    using Distributions: ContinuousUnivariateDistribution, Distributions, logpdf
    using GWBackground:
        CBCBackgroundMomentsProblem,
        CBCBackgroundSpectrumProblem,
        GWBackground,
        ImportanceSampling,
        InspiralApproximation,
        MonteCarlo,
        QuadrupolarInclination,
        ReferenceIntensityCatalog,
        init,
        relative_ess,
        solve
    using GWDistributions:
        AbstractRateDensity,
        GWDistributions,
        MadauDickinson,
        OrderedUniformSourceMassPair,
        Population,
        RedshiftDistribution,
        UniformCosine,
        extrinsic,
        rate_density
    using Hubble: FlatLCDM, luminosity_distance

    # Rate law from a function of redshift and hyperparameters.
    struct _RateLaw{F} <: AbstractRateDensity
        f::F
    end
    GWDistributions.rate_density(law::_RateLaw, z::Real, Λ) = law.f(z, Λ)

    # Univariate law with a prescribed, possibly unnormalized or invalid, log density.
    struct _LogDensity{F} <: ContinuousUnivariateDistribution
        f::F
    end
    Distributions.logpdf(law::_LogDensity, x::Real) = law.f(x)

    const _FLAT = _LogDensity(zero)
    _flat_proposal(names::Symbol...) = Population(; NamedTuple{names}(map(
        _ -> _FLAT,
        names,
    ))...)

    # Gaussian (unnormalized) target in `mass_1` centered at `Λ.μ`, for a flat proposal.
    _gaussian_target(width) = Λ -> Population(;
        mass_1 = _LogDensity(m -> -0.5 * ((m - Λ.μ) / width)^2),
        mass_2 = _FLAT,
    )

    # Modified-propagation ratio of the GW to the electromagnetic luminosity distance.
    _modified_propagation(z, Λ) = Λ.Ξ₀ + (1 - Λ.Ξ₀) / (1 + z)^Λ.n

    function _catalog_background(
        catalog;
        merger_rate,
        intrinsic = nothing,
        cosmology = FlatLCDM,
        distance_ratio = Returns(1.0),
        window...,
    )
        algorithm = isnothing(intrinsic) ?
            MonteCarlo(catalog; window...) :
            ImportanceSampling(catalog; window...)
        return (;
            merger_rate = _RateLaw(merger_rate),
            algorithm,
            intrinsic,
            cosmology,
            distance_ratio,
        )
    end

    # Inclination model unlike the quadrupolar one, to catch hardcoded factors.
    struct _DistinctInclination end
    GWBackground.inclination_moments(::_DistinctInclination) = (;
        mean = 0.3,
        mean_square = 0.17,
        linear_weight = 0.23,
        circular_weight = 0.41,
    )

    # Two-source catalog for the projection tests.
    function _projection_catalog(;
        distance_ratio = Returns(1.0),
        inclination = QuadrupolarInclination(),
        intrinsic = nothing,
    )
        reference = ReferenceIntensityCatalog(;
            frequencies = [10.0, 20.0, 45.0, 65.0, 85.0, 120.0],
            intensity = 1.0e-42 .* [4 2; 2 4; 3 2; 2 1; 1 2; 0.1 1],
            intrinsic = (mass_1 = [30.0, 36.0], mass_2 = [20.0, 29.0]),
            proposal = _flat_proposal(:mass_1, :mass_2),
            inclination,
            reference_redshift = 0.05,
            reference_distance = luminosity_distance(FlatLCDM(67.66, 0.3), 0.05),
        )
        return _catalog_background(
            reference;
            intrinsic,
            num_redshift_nodes = 6,
            merger_rate = (z, Λ) -> Λ.R₀ * (1 + z)^Λ.γ,
            minimum_redshift = 0.05,
            maximum_redshift = 1.4,
            distance_ratio,
        )
    end

    # Nearby compact-binary population with an observer rate of about 0.47 Hz and no tides,
    # for TaylorF2 projections on short segments.
    function _likelihood_population()
        params = (; H₀ = 67.66, Ωₘ = 0.3096, γ = 2.35, κ = 4.4, zₚ = 2.14, R₀ = 4.0e7)
        redshifts = RedshiftDistribution(
            MadauDickinson();
            params,
            minimum_redshift = 0.01,
            maximum_redshift = 0.1,
        )
        intrinsic = Population(
            OrderedUniformSourceMassPair(; low = 20.0, high = 40.0);
            inclination = UniformCosine(),
        )
        return merge(intrinsic, extrinsic(redshifts))
    end

    function _inspiral_background(
        merger_rate;
        minimum_component_mass,
        maximum_component_mass,
        cosmology = FlatLCDM,
        distance_ratio = Returns(1.0),
        window...,
    )
        masses = OrderedUniformSourceMassPair(;
            low = minimum_component_mass,
            high = maximum_component_mass,
        )
        return (;
            merger_rate = _RateLaw(merger_rate),
            algorithm = InspiralApproximation(; window...),
            intrinsic = Λ -> Population(masses),
            cosmology,
            distance_ratio,
        )
    end

    # Background of a custom algorithm that ignores the population and cosmology. The local merger
    # rate is `Λ.A`.
    _custom_background(algorithm) = (;
        merger_rate = _RateLaw((z, Λ) -> Λ.A),
        algorithm,
        intrinsic = nothing,
        cosmology = FlatLCDM,
        distance_ratio = Returns(1.0),
    )

    # Power law with index `Λ.α`, scaled by the local merger rate: the smallest custom algorithm.
    struct _PowerLawToy end
    CommonSolve.init(
        problem::CBCBackgroundSpectrumProblem,
        ::_PowerLawToy,
    ) = let f = problem.frequencies, rate = problem.merger_rate
        Λ -> rate_density(rate, 0.0, Λ) .* (f ./ 30.0).^Λ.α
    end

    const _POWER_LAW = _custom_background(_PowerLawToy())

    _spectrum_problem(bg, f) = CBCBackgroundSpectrumProblem(
        bg.merger_rate,
        f;
        bg.intrinsic,
        bg.cosmology,
        bg.distance_ratio,
    )
    _moments_problem(bg, f) = CBCBackgroundMomentsProblem(
        bg.merger_rate,
        f;
        bg.intrinsic,
        bg.cosmology,
        bg.distance_ratio,
    )
    _spectrum_solver(bg, f) = init(_spectrum_problem(bg, f), bg.algorithm)
    _moments_solver(bg, f) = init(_moments_problem(bg, f), bg.algorithm)
    _strain_psd(bg, f, Λ) = solve(_spectrum_problem(bg, f), bg.algorithm; Λ)
    _moments(bg, f, Λ) = solve(_moments_problem(bg, f), bg.algorithm; Λ)
    _second_moment(bg, f, Λ) = _moments(bg, f, Λ).intensity_second_moment_rate
    _total_rate(bg, Λ) = _moments(
        bg,
        bg.algorithm.catalog.frequencies[1:1],
        Λ,
    ).observer_merger_rate

    # Relative ESS computed from the population laws, without a solver.
    function _expected_ess(bg, Λ)
        isnothing(bg.intrinsic) && return 1.0
        catalog = bg.algorithm.catalog
        return relative_ess(
            logpdf(bg.intrinsic(Λ), catalog.intrinsic) .-
                logpdf(catalog.proposal, catalog.intrinsic),
        )
    end

    _family(estimator, bg; kwargs...) = GWBackground.distribution(
        estimator,
        bg.merger_rate,
        bg.algorithm;
        bg.intrinsic,
        bg.cosmology,
        bg.distance_ratio,
        kwargs...,
    )
    _shot_noise_components(
        estimator,
        bg,
        Λ;
        mask = nothing,
    ) = GWBackground.shot_noise_components(
        estimator,
        bg.merger_rate,
        bg.algorithm,
        Λ;
        bg.intrinsic,
        bg.cosmology,
        bg.distance_ratio,
        mask,
    )
end

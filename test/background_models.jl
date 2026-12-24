# Fixtures shared by the prediction and likelihood tests. A test "background" bundles the
# arguments of a prediction problem with the algorithm that solves it.

using CommonSolve: CommonSolve
using Distributions: ContinuousUnivariateDistribution, Distributions, logpdf
using GWBackground:
    CBCBackgroundMomentsProblem,
    CBCBackgroundSpectrumProblem,
    GWBackground,
    ImportanceSampling,
    InspiralApproximation,
    MonteCarlo,
    init,
    relative_ess,
    solve
using GWDistributions:
    AbstractSourceFrameDensity,
    GWDistributions,
    OrderedUniformSourceMassPair,
    Population,
    source_frame_density
using Hubble: FlatLCDM

# Rate law from a function of redshift and hyperparameters.
struct _RateLaw{F} <: AbstractSourceFrameDensity
    f::F
end
GWDistributions.source_frame_density(law::_RateLaw, z::Real, Λ) = law.f(z, Λ)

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
    Λ -> source_frame_density(rate, 0.0, Λ) .* (f ./ 30.0).^Λ.α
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
_spectrum(bg, f, Λ) = solve(_spectrum_problem(bg, f), bg.algorithm; Λ)
_moments(bg, f, Λ) = solve(_moments_problem(bg, f), bg.algorithm; Λ)
_second_moment(bg, f, Λ) = _moments(bg, f, Λ).intensity_second_moment
_total_rate(bg, Λ) = _moments(
    bg,
    bg.algorithm.catalog.frequencies[1:1],
    Λ,
).total_merger_rate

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

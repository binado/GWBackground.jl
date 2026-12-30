# Callable background predictions and the setup that the built-in algorithms share.

"""
    BackgroundSpectrum(merger_rate, frequencies, algorithm; intrinsic = nothing,
        cosmology = FlatLCDM, distance_ratio = Returns(1.0))

Mean one-sided strain spectral density in Hz⁻¹ of a population of mergers on `frequencies`
(Hz), as a function of the hyperparameters: `S_h = BackgroundSpectrum(...)`, then `S_h(Λ)`.
Construction does the work that does not depend on `Λ`. The result is read-only, so threads and
chains can share it.

- `merger_rate` is a `GWDistributions.AbstractRateDensity`, such as
  `MadauDickinson()`: the source-frame rate density in Gpc⁻³ yr⁻¹.
- `algorithm` is [`MonteCarlo`](@ref), [`ImportanceSampling`](@ref),
  [`InspiralApproximation`](@ref) or your own.
- `intrinsic` maps `Λ` to the target `GWDistributions.Population` of intrinsic parameters,
  without a redshift column. [`ImportanceSampling`](@ref) and
  [`InspiralApproximation`](@ref) require it. [`MonteCarlo`](@ref) rejects it, because its
  intrinsic population is the catalog proposal.
- `cosmology` maps `Λ` to an `AbstractCosmology`. A cosmology type builds itself from the
  matching fields of `Λ` (`FlatWCDM` reads `H₀`, `Ωₘ`, `w0`), and any other callable
  reparametrises, e.g. `Λ -> FlatLCDM(100 * Λ.h, Λ.Ωₘ)`.
- `distance_ratio(z, Λ)` is the ratio of the gravitational-wave to the electromagnetic
  luminosity distance at redshift `z`, one by default as in general relativity. For
  example, `(z, Λ) -> Λ.Ξ₀ + (1 - Λ.Ξ₀) / (1 + z)^Λ.n`.

    BackgroundSpectrum(solver)

Wrap any function `solver(Λ)` that returns the spectrum as a vector. To add an algorithm, define
its type and a method
`GWBackground.BackgroundSpectrum(merger_rate, frequencies, algorithm::MyAlgorithm; kwargs...)`
that returns such a wrapper. It receives the keywords above as the caller gave them.
"""
struct BackgroundSpectrum{S}
    solver::S
end

(background::BackgroundSpectrum)(Λ::NamedTuple) = background.solver(Λ)

"""
    BackgroundMoments(merger_rate, frequencies, algorithm; intrinsic = nothing,
        cosmology = FlatLCDM, distance_ratio = Returns(1.0))

Moments of the background as a function of the hyperparameters. The arguments are those of
[`BackgroundSpectrum`](@ref). `BackgroundMoments(...)(Λ)` returns the named tuple
`(; strain_psd, intensity_second_moment_rate, observer_merger_rate)`: the mean strain spectrum in
Hz⁻¹, the raw intensity second moment per unit time and the observer-frame merger rate in Hz.

Algorithms that predict only the mean spectrum, such as [`InspiralApproximation`](@ref), throw an
`ArgumentError`.

    BackgroundMoments(solver)

Wrap any function `solver(Λ)` whose result has those three fields. A custom algorithm supports
moments through a method
`GWBackground.BackgroundMoments(merger_rate, frequencies, algorithm::MyAlgorithm; kwargs...)`.
"""
struct BackgroundMoments{S}
    solver::S
end

function (background::BackgroundMoments)(Λ::NamedTuple)
    (; strain_psd, intensity_second_moment_rate, observer_merger_rate) = background.solver(
        Λ,
    )
    return (; strain_psd, intensity_second_moment_rate, observer_merger_rate)
end

# Untyped arguments, so a method for a custom algorithm is always more specific.
BackgroundMoments(merger_rate, frequencies, algorithm; kwargs...) = throw(ArgumentError(
    "$(nameof(typeof(algorithm))) predicts only the mean spectrum, not the intensity " *
        "second moment that shot noise needs",
))

# `cosmology` maps `Λ` to an `AbstractCosmology`. A cosmology type is shorthand for
# building that type from `Λ`; `Fix1` keeps the type in the callable's type parameters, so
# the call stays type-stable (a bare `FlatLCDM` field would be a `UnionAll`).
_cosmology_map(C::Type{<:AbstractCosmology}) = Base.Fix1(cosmology, C)
_cosmology_map(f) = f

# The assertion rejects a callable that does not return a cosmology. `ustrip` drops the units of
# a quantity-valued `H₀`, so the kernels only see plain numbers.
_cosmology(cosmology_map, Λ::NamedTuple) = ustrip(cosmology_map(Λ)::AbstractCosmology)

# GW-to-EM luminosity-distance ratio at every redshift.
_gw_to_em_distance_ratios(distance_ratio, redshift, Λ::NamedTuple) = [
    distance_ratio(z, Λ)
    for z in redshift
]

# Checked arguments of a prediction, shared by the built-in algorithms.
struct _BackgroundSetup{R <: AbstractRateDensity, F <: AbstractVector, I, C, D}
    merger_rate::R
    frequencies::F
    intrinsic::I
    cosmology::C
    distance_ratio::D
end

_BackgroundSetup(
    merger_rate::AbstractRateDensity,
    frequencies::AbstractVector;
    intrinsic = nothing,
    cosmology = FlatLCDM,
    distance_ratio = Returns(1.0),
) = _BackgroundSetup(
    merger_rate,
    frequencies,
    intrinsic,
    _cosmology_map(cosmology),
    distance_ratio,
)

function _check_intrinsic_factory(intrinsic, algorithm)
    isnothing(intrinsic) &&
        throw(ArgumentError(
            "$(nameof(typeof(algorithm))) needs an `intrinsic` function returning the target " *
                "Population at Λ",
        ))
    return intrinsic
end

function _check_intrinsic_population(population)
    population isa Population ||
        throw(ArgumentError("expected a Population, got $(typeof(population))"))
    :redshift in keys(population) &&
        throw(ArgumentError("an intrinsic population must not have a redshift column"))
    return population
end

# What a likelihood needs from one evaluation. Fields a background cannot supply are `nothing`.
# Catalog backgrounds add methods that also return diagnostics.
_evaluate(background::BackgroundSpectrum, Λ::NamedTuple) = (;
    strain_psd = background(Λ),
    intensity_second_moment_rate = nothing,
    observer_merger_rate = nothing,
    importance_relative_ess = nothing,
)
_evaluate(background::BackgroundMoments, Λ::NamedTuple) = merge(
    background(Λ),
    (; importance_relative_ess = nothing),
)

# Mean spectrum from either kind of background.
_spectral_density(background::BackgroundSpectrum, Λ::NamedTuple) = background(Λ)
_spectral_density(background::BackgroundMoments, Λ::NamedTuple) = background(Λ).strain_psd

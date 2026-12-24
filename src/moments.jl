# Prediction problems, the moments they return, and the generic solver interface.

"""
    BackgroundMoments(spectral_density, intensity_second_moment, total_merger_rate)

Mean strain spectrum in Hz⁻¹, raw intensity second moment per unit time and observer-frame
merger rate in Hz. This is the solution of a [`CBCBackgroundMomentsProblem`](@ref).
"""
struct BackgroundMoments{S <: AbstractVector, M <: AbstractMatrix, R <: Real}
    spectral_density::S
    intensity_second_moment::M
    total_merger_rate::R
end

# A problem's `cosmology` maps `Λ` to an `AbstractCosmology`. A cosmology type is shorthand for
# building that type from `Λ`; `Fix1` keeps the type in the callable's type parameters, so
# the call stays type-stable (a bare `FlatLCDM` field would be a `UnionAll`).
_cosmology_map(C::Type{<:AbstractCosmology}) = Base.Fix1(cosmology, C)
_cosmology_map(f) = f

# The assertion rejects a callable that does not return a cosmology. `ustrip` drops the units of
# a quantity-valued `H₀`, so the kernels only see plain numbers.
_cosmology(cosmology_map, Λ::NamedTuple) = ustrip(cosmology_map(Λ)::AbstractCosmology)

# GW-to-EM luminosity-distance ratio at every redshift.
_distance_ratios(distance_ratio, redshift, Λ::NamedTuple) = [
    distance_ratio(z, Λ)
    for z in redshift
]

"""
    CBCBackgroundSpectrumProblem(merger_rate, frequencies; intrinsic = nothing,
        cosmology = FlatLCDM, distance_ratio = Returns(1.0))

Mean one-sided strain spectral density in Hz⁻¹ of a population of mergers on `frequencies`
(Hz). Solve it once with `solve(problem, algorithm; Λ)`, or prepare the work that does not
depend on `Λ` with `solver = init(problem, algorithm)` and call `solver(Λ)`. A solver is
read-only, so threads and chains can share it.

- `merger_rate` is a `GWDistributions.AbstractSourceFrameDensity`, such as
  `MadauDickinson()`: the source-frame rate density in Gpc⁻³ yr⁻¹.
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

To add an algorithm, define its type and a method
`CommonSolve.init(problem::CBCBackgroundSpectrumProblem, algorithm::MyAlgorithm)` that returns a
callable `Λ -> spectrum`. A background without a merger rate needs its own problem type.
"""
struct CBCBackgroundSpectrumProblem{
    R <: AbstractSourceFrameDensity,
    F <: AbstractVector,
    I,
    C,
    D,
}
    merger_rate::R
    frequencies::F
    intrinsic::I
    cosmology::C
    distance_ratio::D
    function CBCBackgroundSpectrumProblem(
        merger_rate::R,
        frequencies::F;
        intrinsic::I = nothing,
        cosmology = FlatLCDM,
        distance_ratio::D = Returns(1.0),
    ) where {R <: AbstractSourceFrameDensity, F <: AbstractVector, I, D}
        cosmology_map = _cosmology_map(cosmology)
        return new{R, F, I, typeof(cosmology_map), D}(
            merger_rate,
            frequencies,
            intrinsic,
            cosmology_map,
            distance_ratio,
        )
    end
end

"""
    CBCBackgroundMomentsProblem(merger_rate, frequencies; intrinsic = nothing,
        cosmology = FlatLCDM, distance_ratio = Returns(1.0))

The spectrum of a [`CBCBackgroundSpectrumProblem`](@ref) together with the raw intensity second
moment and the total merger rate, as [`BackgroundMoments`](@ref). The arguments are the
same. Algorithms without an `init` method for this problem throw an `ArgumentError`.
"""
struct CBCBackgroundMomentsProblem{
    R <: AbstractSourceFrameDensity,
    F <: AbstractVector,
    I,
    C,
    D,
}
    merger_rate::R
    frequencies::F
    intrinsic::I
    cosmology::C
    distance_ratio::D
    function CBCBackgroundMomentsProblem(
        merger_rate::R,
        frequencies::F;
        intrinsic::I = nothing,
        cosmology = FlatLCDM,
        distance_ratio::D = Returns(1.0),
    ) where {R <: AbstractSourceFrameDensity, F <: AbstractVector, I, D}
        cosmology_map = _cosmology_map(cosmology)
        return new{R, F, I, typeof(cosmology_map), D}(
            merger_rate,
            frequencies,
            intrinsic,
            cosmology_map,
            distance_ratio,
        )
    end
end

const PredictionProblem = Union{CBCBackgroundSpectrumProblem, CBCBackgroundMomentsProblem}

CommonSolve.solve(problem::PredictionProblem, algorithm; Λ::NamedTuple) = CommonSolve.init(
    problem,
    algorithm,
)(Λ)

CommonSolve.init(::CBCBackgroundMomentsProblem, algorithm) = throw(ArgumentError(
    "$(nameof(typeof(algorithm))) predicts only the mean spectrum, not the intensity " *
        "second moment that shot noise needs",
))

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

# What a likelihood needs from one evaluation. Fields a solver cannot supply are `nothing`.
# Built-in catalog solvers add methods that also return diagnostics.
_evaluate(solver, Λ::NamedTuple) = _evaluation(solver(Λ))

_evaluation(spectrum::AbstractVector) = (;
    spectral_density = spectrum,
    intensity_second_moment = nothing,
    total_merger_rate = nothing,
    importance_relative_ess = nothing,
)
_evaluation(moments::BackgroundMoments) = (;
    moments.spectral_density,
    moments.intensity_second_moment,
    moments.total_merger_rate,
    importance_relative_ess = nothing,
)

# Mean spectrum from either kind of solver.
_spectral_density(solver, Λ::NamedTuple) = _evaluation(solver(Λ)).spectral_density

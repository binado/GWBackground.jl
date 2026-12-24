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

"""
    CBCBackgroundSpectrumProblem(merger_rate, frequencies; intrinsic = nothing, cosmology = FlatLCDM)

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

`Λ` may hold `xi_0` and `xi_n` together for modified propagation.

To add a model, define an algorithm type and a method
`CommonSolve.init(problem::CBCBackgroundSpectrumProblem, algorithm::MyAlgorithm)` that returns a
callable `Λ -> spectrum`. The problem fields are then free to hold whatever that model needs.
"""
struct CBCBackgroundSpectrumProblem{R, F <: AbstractVector, I, C}
    merger_rate::R
    frequencies::F
    intrinsic::I
    cosmology::C
    function CBCBackgroundSpectrumProblem(
        merger_rate::R,
        frequencies::F;
        intrinsic::I = nothing,
        cosmology = FlatLCDM,
    ) where {R, F <: AbstractVector, I}
        cosmology_map = _cosmology_map(cosmology)
        return new{R, F, I, typeof(cosmology_map)}(
            merger_rate,
            frequencies,
            intrinsic,
            cosmology_map,
        )
    end
end

"""
    CBCBackgroundMomentsProblem(merger_rate, frequencies; intrinsic = nothing, cosmology = FlatLCDM)

The spectrum of a [`CBCBackgroundSpectrumProblem`](@ref) together with the raw intensity second
moment and the total merger rate, as [`BackgroundMoments`](@ref). The arguments are the
same. Algorithms without an `init` method for this problem throw an `ArgumentError`.
"""
struct CBCBackgroundMomentsProblem{R, F <: AbstractVector, I, C}
    merger_rate::R
    frequencies::F
    intrinsic::I
    cosmology::C
    function CBCBackgroundMomentsProblem(
        merger_rate::R,
        frequencies::F;
        intrinsic::I = nothing,
        cosmology = FlatLCDM,
    ) where {R, F <: AbstractVector, I}
        cosmology_map = _cosmology_map(cosmology)
        return new{R, F, I, typeof(cosmology_map)}(
            merger_rate,
            frequencies,
            intrinsic,
            cosmology_map,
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

# Requirements of the algorithms in this package. Other algorithms interpret the problem
# fields themselves.
function _check_merger_rate(merger_rate)
    merger_rate isa AbstractSourceFrameDensity ||
        throw(ArgumentError(
            "merger_rate must be a GWDistributions.AbstractSourceFrameDensity, " *
                "got $(typeof(merger_rate))",
        ))
    return merger_rate
end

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

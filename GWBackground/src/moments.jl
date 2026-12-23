# Physical moments shared by spectral models and observations.

"""
Spectral background model. A subtype implements
`spectral_density(background, frequencies, Λ)`, the mean one-sided strain spectral
density in Hz⁻¹ on `frequencies`.
"""
abstract type AbstractBackground end

"""
    BackgroundMoments(spectral_density, intensity_second_moment, total_merger_rate)

Mean strain spectrum, raw intensity second moment per unit time and observer-frame
merger rate in Hz. Unavailable or unrequested quantities are `nothing`.
"""
struct BackgroundMoments{
    S <: AbstractVector,
    M <: Union{Nothing, AbstractMatrix},
    R <: Union{Nothing, Real},
}
    spectral_density::S
    intensity_second_moment::M
    total_merger_rate::R
end

# A model's `cosmology` maps `Λ` to an `AbstractCosmology`. A cosmology type is shorthand for
# building that type from `Λ`; `Fix1` keeps the type in the callable's type parameters, so
# the call stays type-stable (a bare `FlatLCDM` field would be a `UnionAll`).
_cosmology_map(C::Type{<:AbstractCosmology}) = Base.Fix1(cosmology, C)
_cosmology_map(f) = f

# The assertion rejects a callable that does not return a cosmology. `ustrip` drops the units of
# a quantity-valued `H₀`, so the kernels only see plain numbers.
_cosmology(bg::AbstractBackground, Λ::NamedTuple) = ustrip(
    bg.cosmology(Λ)::AbstractCosmology,
)

# `merger_rate(z, Λ)` on every redshift node of a background. The rate is a scalar per node;
# the assertion rejects a vector-valued callable here rather than as a broadcasting error later.
_merger_rate(bg::AbstractBackground, Λ::NamedTuple) = map(
    z -> bg.merger_rate(z, Λ)::Real,
    bg.redshift,
)

"""
    spectral_density(background, frequencies, Λ)
    spectral_density(background, frequencies)

Mean one-sided strain spectral density in Hz⁻¹ on `frequencies` at hyperparameters `Λ`.
The two-argument form returns a reusable callable `Λ -> ...` (binding any grid-dependent
preparation for built-in backgrounds).
"""
spectral_density(
    bg::AbstractBackground,
    frequencies::AbstractVector{<:Real},
) = Λ -> spectral_density(bg, frequencies, Λ)

struct _PreparedBackground{B <: AbstractBackground}
    background::B
    frequencies::Vector{Float64}
end

_prepare_background(
    bg::AbstractBackground,
    frequencies::AbstractVector{<:Real};
    need_gram = Val(false),
) = _PreparedBackground(bg, Float64.(collect(frequencies)))

spectral_density(prepared::_PreparedBackground, Λ::NamedTuple) = spectral_density(
    prepared.background,
    prepared.frequencies,
    Λ,
)

"""
    background_moments(background, frequencies, Λ)
    background_moments(background, frequencies)

Evaluate the physical moments of a background on `frequencies`. Catalogs supply all three
fields. A spectrum-only model supplies just the mean spectral density. The two-argument
form returns a reusable callable `Λ -> ...`.
"""
background_moments(
    bg::AbstractBackground,
    frequencies::AbstractVector{<:Real},
    Λ::NamedTuple,
) = BackgroundMoments(spectral_density(bg, frequencies, Λ), nothing, nothing)
background_moments(
    bg::AbstractBackground,
    frequencies::AbstractVector{<:Real},
) = Λ -> background_moments(bg, frequencies, Λ)

"""
    intensity_second_moment(background, frequencies, Λ)
    intensity_second_moment(background, frequencies)

Intensity second moment on `frequencies`, per unit time. The two-argument form returns a
reusable callable `Λ -> ...`.
"""
intensity_second_moment(
    bg::AbstractBackground,
    frequencies::AbstractVector{<:Real},
) = Λ -> intensity_second_moment(bg, frequencies, Λ)

"""
    total_merger_rate(background, Λ)
    total_merger_rate(background)

Observer-frame merger rate in events per second. The one-argument form returns a reusable
callable `Λ -> ...`.
"""
total_merger_rate(bg::AbstractBackground) = Λ -> total_merger_rate(bg, Λ)

"""
    importance_relative_ess(background, Λ)
    importance_relative_ess(background)

Importance-weight effective sample size as a fraction of the catalog. The one-argument
form returns a reusable callable `Λ -> ...`.
"""
importance_relative_ess(bg::AbstractBackground) = Λ -> importance_relative_ess(bg, Λ)

# Catalog prediction algorithms (`MonteCarlo`, `ImportanceSampling`) and Λ-independent
# preparation on an observed frequency grid.

# Shared by the catalog algorithms: valid window, converted to the stored types.
function _catalog_window(
    catalog,
    minimum_redshift::Real,
    maximum_redshift::Real,
    num_redshift_nodes::Integer,
)
    0 <= minimum_redshift < maximum_redshift < Inf ||
        throw(ArgumentError(
            "redshift bounds must be finite and satisfy 0 <= minimum < maximum",
        ))
    num_redshift_nodes > 0 ||
        throw(ArgumentError("the number of redshift nodes must be positive"))
    minimum_redshift >= catalog.reference_redshift ||
        throw(ArgumentError(
            "the window's lower edge is below the catalog reference redshift",
        ))
    return Float64(minimum_redshift), Float64(maximum_redshift), Int(num_redshift_nodes)
end

"""
    MonteCarlo(catalog; minimum_redshift, maximum_redshift, num_redshift_nodes)

Average a [`ReferenceIntensityCatalog`](@ref) with equal weights: the intrinsic population is
the catalog proposal at every `Λ`, so the average over draws is done once at construction. It
supports [`BackgroundSpectrum`](@ref) and [`BackgroundMoments`](@ref).

The redshift integral is Gauss–Legendre in the scale factor. The catalog is face-on, so the
spectrum applies the mean of `catalog.inclination` itself. Observed frequencies must lie inside
`catalog.frequencies`. At redshift `z` the catalog is queried at `f (1+z)/(1+z_ref)`, and
nodes whose query exceeds the top catalog frequency contribute exactly zero: that truncation
is intended for high redshift, so choose a catalog band that covers the observed band
redshifted over the window.

The window must start at or above `catalog.reference_redshift`. Sources below it are not
integrated, so the spectrum and observer-frame merger rate omit the local volume. Build the catalog at
the lower edge of the window to include it.
"""
Base.@kwdef struct MonteCarlo{C <: ReferenceIntensityCatalog} <: AbstractCBCAlgorithm
    catalog::C
    minimum_redshift::Float64
    maximum_redshift::Float64
    num_redshift_nodes::Int
    MonteCarlo(
        catalog::C,
        minimum_redshift,
        maximum_redshift,
        num_redshift_nodes,
    ) where {C <: ReferenceIntensityCatalog} = new{C}(
        catalog,
        _catalog_window(catalog, minimum_redshift, maximum_redshift, num_redshift_nodes)...,
    )
end

MonteCarlo(catalog; kwargs...) = MonteCarlo(; catalog, kwargs...)

"""
    ImportanceSampling(catalog; minimum_redshift, maximum_redshift, num_redshift_nodes)

Reweight a [`ReferenceIntensityCatalog`](@ref) from its proposal to the target population
`intrinsic(Λ)`, which must have the columns of `catalog.proposal`,
in any order. Each draw has weight `exp(log_target - log_proposal) / n`. A draw outside the
target's support has weight zero, while NaN or `+Inf` log ratios throw an `ArgumentError`.
Redshift window and frequency coverage are as for [`MonteCarlo`](@ref).
"""
Base.@kwdef struct ImportanceSampling{C <: ReferenceIntensityCatalog} <:
    AbstractCBCAlgorithm
    catalog::C
    minimum_redshift::Float64
    maximum_redshift::Float64
    num_redshift_nodes::Int
    ImportanceSampling(
        catalog::C,
        minimum_redshift,
        maximum_redshift,
        num_redshift_nodes,
    ) where {C <: ReferenceIntensityCatalog} = new{C}(
        catalog,
        _catalog_window(catalog, minimum_redshift, maximum_redshift, num_redshift_nodes)...,
    )
end

ImportanceSampling(catalog; kwargs...) = ImportanceSampling(; catalog, kwargs...)

const _CatalogAlgorithm = Union{MonteCarlo, ImportanceSampling}

function _check_intrinsic_factory(intrinsic, ::MonteCarlo)
    isnothing(intrinsic) ||
        throw(ArgumentError(
            "MonteCarlo takes no `intrinsic` function: its intrinsic population is the catalog " *
                "proposal. Use ImportanceSampling to change it.",
        ))
    return nothing
end

_check_intrinsic_factory(intrinsic, algorithm::ImportanceSampling) = _require_intrinsic(
    intrinsic,
    algorithm,
)

inclination(bg::CBCBackground{<:_CatalogAlgorithm}) = bg.algorithm.catalog.inclination

# Everything about a catalog, a window and an observed grid that does not depend on `Λ`.
# `precomputed` holds the pre-redshifted mean intensity `(nfreq, nnode)` for `MonteCarlo`,
# or the proposal log-density vector for `ImportanceSampling`.
struct _PreparedCatalog{B <: CBCBackground{<:_CatalogAlgorithm}, C}
    background::B
    redshift::Vector{Float64}
    redshift_weights::Vector{Float64}
    intensity_scale::Vector{Float64}
    interp_index::Matrix{Int}
    interp_fraction::Matrix{Float64}
    precomputed::C

    function _PreparedCatalog(
        background::B,
        redshift::Vector{Float64},
        redshift_weights::Vector{Float64},
        intensity_scale::Vector{Float64},
        interp_index::Matrix{Int},
        interp_fraction::Matrix{Float64},
        precomputed::Matrix{Float64},
    ) where {B <: CBCBackground{<:MonteCarlo}}
        return new{B, Matrix{Float64}}(
            background,
            redshift,
            redshift_weights,
            intensity_scale,
            interp_index,
            interp_fraction,
            precomputed,
        )
    end

    function _PreparedCatalog(
        background::B,
        redshift::Vector{Float64},
        redshift_weights::Vector{Float64},
        intensity_scale::Vector{Float64},
        interp_index::Matrix{Int},
        interp_fraction::Matrix{Float64},
        precomputed::Vector{Float64},
    ) where {B <: CBCBackground{<:ImportanceSampling}}
        return new{B, Vector{Float64}}(
            background,
            redshift,
            redshift_weights,
            intensity_scale,
            interp_index,
            interp_fraction,
            precomputed,
        )
    end
end

const _MonteCarloPrepared = _PreparedCatalog{<:CBCBackground{<:MonteCarlo}, Matrix{Float64}}
const _ImportancePrepared = _PreparedCatalog{
    <:CBCBackground{<:ImportanceSampling},
    Vector{Float64},
}

_catalog(prepared::_PreparedCatalog) = prepared.background.algorithm.catalog

function _prepare_catalog(bg::CBCBackground{<:_CatalogAlgorithm}, frequencies)
    algorithm = bg.algorithm
    catalog = algorithm.catalog
    observed = Float64.(collect(frequencies))
    !isempty(observed) && all(>(0), observed) ||
        throw(ArgumentError("observed frequencies must be non-empty and positive"))
    minimum(observed) >= catalog.frequencies[1] ||
        throw(ArgumentError(
            "observed frequencies must be >= catalog minimum frequency $(catalog.frequencies[1])",
        ))
    maximum(observed) <= catalog.frequencies[end] ||
        throw(ArgumentError(
            "observed frequencies must be <= catalog maximum frequency $(catalog.frequencies[end])",
        ))
    redshift, redshift_weights = _scale_factor_quadrature(
        algorithm.minimum_redshift,
        algorithm.maximum_redshift,
        algorithm.num_redshift_nodes,
    )
    redshift_ratio = @. (1 + redshift) / (1 + catalog.reference_redshift)
    intensity_scale = redshift_ratio.^4
    log_f_ref = log.(observed) .+ log.(redshift_ratio)'
    interp_index, interp_fraction = _precompute_log_interp(
        log_f_ref,
        log.(catalog.frequencies),
    )
    return _PreparedCatalog(
        bg,
        redshift,
        redshift_weights,
        intensity_scale,
        interp_index,
        interp_fraction,
        _prepare_draws(algorithm, intensity_scale, interp_index, interp_fraction),
    )
end

function _prepare_draws(
    algorithm::MonteCarlo,
    intensity_scale,
    interp_index,
    interp_fraction,
)
    intensity = algorithm.catalog.intensity
    mean_intensity = vec(sum(intensity; dims = 2)) ./ size(intensity, 2)
    return _redshifted_mean_intensity(
        intensity_scale,
        interp_index,
        interp_fraction,
        mean_intensity,
    )
end

function _prepare_draws(algorithm::ImportanceSampling, _, _, _)
    catalog = algorithm.catalog
    log_density = Float64.(logpdf(catalog.proposal, catalog.intrinsic))
    all(isfinite, log_density) ||
        throw(ArgumentError(
            "every catalog draw must have a finite log density under the catalog proposal",
        ))
    return log_density
end

function _prepare_gram(algorithm::MonteCarlo)
    intensity = algorithm.catalog.intensity
    return (intensity * transpose(intensity)) ./ size(intensity, 2)
end
_prepare_gram(::ImportanceSampling) = nothing

# Reference-catalog spectrum. The redshift integral is Gauss–Legendre in the scale
# factor, and the intensity is rescaled in log frequency from a face-on catalog.

# NaN or +Inf log weights are bugs in the target density, not a statistical property of
# the sample. `-Inf` (a draw outside the target's support) is legitimate.
_isbad_log_weight(value) = isnan(value) || value == Inf

function _check_log_weights(log_weights::AbstractVector{<:Real})
    for (index, value) in pairs(log_weights)
        (isnan(value) || value == Inf) &&
            throw(ArgumentError(
                "log importance weight $index is $value; the target density must return " *
                    "finite values or -Inf",
            ))
    end
    return log_weights
end

"""
Kish effective sample size as a fraction of the draw count. Zero when every draw lies
outside the target's support (all `-Inf`); NaN or `+Inf` log weights throw, unless
`strict = false`, which returns `NaN` so a sampler can reject the point instead of aborting.
"""
function relative_ess(log_weights::AbstractVector{<:Real}; strict::Bool = true)
    isempty(log_weights) && throw(ArgumentError("log_weights must not be empty"))
    if strict
        _check_log_weights(log_weights)
    elseif any(_isbad_log_weight, log_weights)
        return float(eltype(log_weights))(NaN)
    end
    offset = maximum(log_weights)
    isfinite(offset) || return zero(float(eltype(log_weights)))
    weights = exp.(log_weights .- offset)
    return sum(weights)^2 / (length(log_weights) * sum(abs2, weights))
end

"""
    ReferenceIntensityCatalog

Face-on intensities at one reference redshift and gravitational-wave luminosity
distance. `intensity` is `(nfreq, nsources)`. `intrinsic` holds the original draws, one
column per source parameter, and `proposal` is the `GWDistributions.Population` they were
drawn from. `inclination` is the model that turns face-on intensities into averages over
orientation, such as [`QuadrupolarInclination`](@ref); it must have an
[`inclination_moments`](@ref) method.
"""
struct ReferenceIntensityCatalog{S <: NamedTuple, P <: Population, M}
    frequencies::Vector{Float64}
    intensity::Matrix{Float64}
    intrinsic::S
    proposal::P
    inclination::M
    reference_redshift::Float64
    reference_distance::Float64

    function ReferenceIntensityCatalog(
        frequencies::Vector{Float64},
        intensity::Matrix{Float64},
        intrinsic::S,
        proposal::P,
        inclination::M,
        reference_redshift::Float64,
        reference_distance::Float64,
    ) where {S <: NamedTuple, P <: Population, M}
        inclination_moments(inclination) # a MethodError here means it is not a model
        length(frequencies) >= 2 ||
            throw(ArgumentError("reference frequencies must contain at least two points"))
        all(isfinite, frequencies) && all(>(0), frequencies) ||
            throw(ArgumentError("reference frequencies must be finite and positive"))
        all(k -> frequencies[k] > frequencies[k - 1], 2:length(frequencies)) ||
            throw(ArgumentError("reference frequencies must be strictly increasing"))
        size(intensity, 1) == length(frequencies) ||
            throw(DimensionMismatch("intensity rows must match the frequency grid"))
        all(isfinite, intensity) && all(>=(0), intensity) ||
            throw(ArgumentError("intensity must be finite and non-negative"))
        nsource = size(intensity, 2)
        _check_intrinsic_population(proposal)
        issetequal(keys(intrinsic), colnames(proposal)) ||
            throw(ArgumentError(
                "intrinsic columns $(keys(intrinsic)) must match the proposal columns " *
                    "$(colnames(proposal))",
            ))
        for values in intrinsic
            length(values) == nsource ||
                throw(DimensionMismatch("intrinsic columns must have one entry per source"))
        end
        isfinite(reference_redshift) && reference_redshift >= 0 ||
            throw(ArgumentError("reference_redshift must be finite and non-negative"))
        isfinite(reference_distance) && reference_distance > 0 ||
            throw(ArgumentError("reference_distance must be finite and positive"))
        return new{S, P, M}(
            frequencies,
            intensity,
            intrinsic,
            proposal,
            inclination,
            reference_redshift,
            reference_distance,
        )
    end
end

function ReferenceIntensityCatalog(;
    frequencies,
    intensity,
    intrinsic::NamedTuple,
    proposal::Population,
    inclination,
    reference_redshift::Real,
    reference_distance::Real,
)
    frequencies = Float64.(collect(frequencies))
    intensity = Matrix{Float64}(intensity)
    return ReferenceIntensityCatalog(
        frequencies,
        intensity,
        intrinsic,
        proposal,
        inclination,
        Float64(reference_redshift),
        Float64(reference_distance),
    )
end

# Face-on events at the reference redshift, one per row of the sample columns.
_reference_sources(samples::NamedTuple, redshift, luminosity_distance) = map(eachindex(
    first(samples),
)) do index
    source = NamedTuple{keys(samples)}(ntuple(k -> samples[k][index], length(samples)))
    return merge(source, (; redshift, luminosity_distance, theta_jn = 0.0))
end

"""
    ReferenceIntensityCatalog(frequencies, generator, samples; kwargs...)

The catalog stores the [`inclination`](@ref) model of `generator`; generators without one, such
as precessing or higher-mode models, raise a `MethodError`.
Generate face-on intensities with `intensity`. The waveform uses
`reference_redshift` to convert `source_frame_mass_1` and `source_frame_mass_2` to
detector-frame masses. If `samples` supplies `detector_frame_mass_1/2` or `mass_1/2`
instead, those masses must already be in the detector frame at `reference_redshift`.
`samples` is a `NamedTuple` of equal-length columns or a `StructVector` of events.
Waveforms are generated with `theta_jn = 0` at the luminosity distance of
`reference_redshift` in `cosmology`. That distance only sets the scale of the stored
intensities and cancels in predictions.

`proposal` is the `GWDistributions.Population` that `samples` were drawn from. Its columns must
be exactly those of `samples`, in any order, without a redshift. The catalog stores the
original sample columns, so [`ImportanceSampling`](@ref) scores proposal and target in the
same coordinates.
"""
function ReferenceIntensityCatalog(
    frequencies::AbstractRange{<:Real},
    generator::AbstractWaveformGenerator{FrequencyDomain},
    samples::NamedTuple;
    proposal::Population,
    reference_redshift::Real,
    cosmology::AbstractCosmology,
)
    # Before any waveform is evaluated, so unsupported generators fail at once.
    inclination_model = inclination(generator)
    isempty(samples) && throw(ArgumentError("samples must contain at least one column"))
    nsource = length(first(samples))
    all(column -> length(column) == nsource, samples) ||
        throw(DimensionMismatch("all sample columns must have the same length"))
    distance = luminosity_distance(cosmology, reference_redshift)
    sources = _reference_sources(samples, reference_redshift, distance)
    return ReferenceIntensityCatalog(;
        frequencies = Float64.(collect(frequencies)),
        intensity = intensity(frequencies, sources, generator),
        intrinsic = samples,
        proposal,
        inclination = inclination_model,
        reference_redshift,
        reference_distance = distance,
    )
end

function ReferenceIntensityCatalog(
    frequencies::AbstractRange{<:Real},
    generator::AbstractWaveformGenerator{FrequencyDomain},
    samples::StructVector{<:NamedTuple};
    kwargs...,
)
    return ReferenceIntensityCatalog(
        frequencies,
        generator,
        StructArrays.components(samples);
        kwargs...,
    )
end

"""
    phinney_kernel(redshift, merger_rate, distance_ratio, cosmology, reference_distance)

`K(z)` in mergers per second per unit redshift. `merger_rate` is the source-frame
rate density in Gpc⁻³ yr⁻¹, and `distance_ratio` the ratio of the gravitational-wave to the
electromagnetic luminosity distance.
"""
function phinney_kernel(
    redshift::AbstractVector{<:Real},
    merger_rate::AbstractVector{<:Real},
    distance_ratio::AbstractVector{<:Real},
    cosmology::AbstractCosmology,
    reference_distance::Real,
)
    cosmo = ustrip(cosmology)
    prefactor = _RATE_UNIT_IN_MPC3_HZ * 4π * hubble_distance(cosmo) * reference_distance^2
    return [
        prefactor *
            merger_rate[i] /
            ((1 + redshift[i])^3 * E(cosmo, redshift[i]) * distance_ratio[i]^2)
        for i in eachindex(redshift)
    ]
end

function _scale_factor_quadrature(minimum_redshift, maximum_redshift, n_nodes)
    lower = 1 / (1 + maximum_redshift)
    upper = 1 / (1 + minimum_redshift)
    nodes, weights = gausslegendre(n_nodes)
    midpoint = (upper + lower) / 2
    half = (upper - lower) / 2
    scale = reverse(midpoint .+ half .* nodes)
    quadrature = reverse(half .* weights)
    redshift = @. 1 / scale - 1
    return redshift, quadrature ./ scale.^2
end

function _precompute_log_interp(
    query::AbstractMatrix{<:Real},
    reference::AbstractVector{<:Real},
)
    nfreq, nnode = size(query)
    nref = length(reference)
    indices = Matrix{Int}(undef, nfreq, nnode)
    fractions = Matrix{Float64}(undef, nfreq, nnode)
    ref_end = reference[end]
    for node in 1:nnode, bin in 1:nfreq
        q = query[bin, node]
        if q > ref_end
            indices[bin, node] = 0
            fractions[bin, node] = 0.0
        else
            idx = clamp(searchsortedlast(reference, q), 1, nref - 1)
            span = reference[idx + 1] - reference[idx]
            indices[bin, node] = idx
            fractions[bin, node] = clamp((q - reference[idx]) / span, 0.0, 1.0)
        end
    end
    return indices, fractions
end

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

# Mean intensity of equally weighted draws, interpolated to the redshift nodes.
struct _EqualWeightDraws
    node_intensity::Matrix{Float64}
end

# Draws reweighted to `intrinsic(Λ)`.
struct _ImportanceWeightedDraws{I}
    intrinsic::I
    proposal_log_density::Vector{Float64}
end

# Everything about a catalog, a window and an observed grid that does not depend on `Λ`.
struct _PreparedIntensityCatalog{R, K, P, C <: ReferenceIntensityCatalog, D}
    merger_rate::R
    cosmology::K
    distance_ratio::P
    catalog::C
    redshift::Vector{Float64}
    redshift_weights::Vector{Float64}
    intensity_scale::Vector{Float64}
    interp_index::Matrix{Int}
    interp_fraction::Matrix{Float64}
    draws::D
end

struct _CatalogSpectrumSolver{P <: _PreparedIntensityCatalog}
    prepared::P
end

# Second moments on the observed grid at each redshift node, `(nfreq, nfreq, nnode)`, already
# weighted by the time between the crossings of two bins.
struct _WeightedNodeMoments
    values::Array{Float64, 3}
end

# `gram` is the equal-weight Gram matrix, its time-weighted counterpart on the observed grid, or
# `nothing` when the weights depend on `Λ`.
struct _CatalogMomentsSolver{
    P <: _PreparedIntensityCatalog,
    G <: Union{Nothing, Matrix{Float64}, _WeightedNodeMoments},
}
    prepared::P
    gram::G
end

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

function BackgroundSpectrum(
    bg::CBCBackground{<:_CatalogAlgorithm},
    frequencies::AbstractVector,
)
    return BackgroundSpectrum(_CatalogSpectrumSolver(_prepare_catalog(bg, frequencies)))
end

function BackgroundMoments(
    bg::CBCBackground{<:_CatalogAlgorithm},
    frequencies::AbstractVector,
)
    prepared = _prepare_catalog(bg, frequencies)
    return BackgroundMoments(_CatalogMomentsSolver(prepared, _prepare_gram(bg.algorithm)))
end

function _prepare_catalog(bg::CBCBackground, frequencies)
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
    return _PreparedIntensityCatalog(
        bg.merger_rate,
        bg.cosmology,
        bg.distance_ratio,
        catalog,
        redshift,
        redshift_weights,
        intensity_scale,
        interp_index,
        interp_fraction,
        _prepare_draws(
            algorithm,
            bg.intrinsic,
            intensity_scale,
            interp_index,
            interp_fraction,
        ),
    )
end

function _prepare_draws(
    algorithm::MonteCarlo,
    _,
    intensity_scale,
    interp_index,
    interp_fraction,
)
    intensity = algorithm.catalog.intensity
    mean_intensity = _matvec(intensity, _uniform_weights(intensity))
    return _EqualWeightDraws(_redshifted_mean_intensity(
        intensity_scale,
        interp_index,
        interp_fraction,
        mean_intensity,
    ))
end

function _prepare_draws(algorithm::ImportanceSampling, intrinsic, _, _, _)
    catalog = algorithm.catalog
    log_density = Float64.(logpdf(catalog.proposal, catalog.intrinsic))
    all(isfinite, log_density) ||
        throw(ArgumentError(
            "every catalog draw must have a finite log density under the catalog proposal",
        ))
    return _ImportanceWeightedDraws(intrinsic, log_density)
end

_prepare_gram(algorithm::MonteCarlo) = _intensity_second_moment(
    algorithm.catalog.intensity,
    _uniform_weights(algorithm.catalog.intensity),
)
_prepare_gram(::ImportanceSampling) = nothing

_uniform_weights(intensity) = fill(1 / size(intensity, 2), size(intensity, 2))

_intensity_second_moment(intensity, weights) = (intensity .* weights') *
    transpose(intensity)

# Log importance ratios for one `Λ`, or `nothing` for equal weights, which never build a
# length-n vector. `strict = false` lets NaN/`+Inf` propagate during sampling.
_log_ratios(
    ::_EqualWeightDraws,
    ::ReferenceIntensityCatalog,
    ::NamedTuple;
    strict,
) = nothing
function _catalog_target(catalog, population)
    target = _check_intrinsic_population(population)
    proposal = catalog.proposal
    issetequal(colnames(target), colnames(proposal)) ||
        throw(ArgumentError(
            "the target population has columns $(colnames(target)), but the catalog " *
                "proposal has $(colnames(proposal))",
        ))
    return target
end

function _log_ratios(
    draws::_ImportanceWeightedDraws,
    catalog::ReferenceIntensityCatalog,
    Λ::NamedTuple;
    strict::Bool,
)
    target = _catalog_target(catalog, draws.intrinsic(Λ))
    log_ratios = logpdf(target, catalog.intrinsic) .- draws.proposal_log_density
    strict && _check_log_weights(log_ratios)
    return log_ratios
end
_log_ratios(prepared::_PreparedIntensityCatalog, Λ::NamedTuple; strict::Bool) = _log_ratios(
    prepared.draws,
    prepared.catalog,
    Λ;
    strict,
)

# Both moments use the importance ratios divided by the draw count.
_draw_weights(::Nothing) = nothing
_draw_weights(log_ratios::AbstractVector) = exp.(log_ratios) ./ length(log_ratios)

_relative_ess(::Nothing; strict::Bool) = 1.0
_relative_ess(log_ratios::AbstractVector; strict::Bool) = relative_ess(log_ratios; strict)

function _redshifted_mean_intensity(
    intensity_scale,
    interp_index,
    interp_fraction,
    mean_intensity,
)
    nfreq, nnode = size(interp_index)
    T = promote_type(eltype(mean_intensity), Float64)
    out = Matrix{T}(undef, nfreq, nnode)
    @inbounds for node in 1:nnode
        scale = intensity_scale[node]
        for bin in 1:nfreq
            idx = interp_index[bin, node]
            if idx == 0
                out[bin, node] = zero(T)
            else
                f = interp_fraction[bin, node]
                val = (1 - f) * mean_intensity[idx] + f * mean_intensity[idx + 1]
                out[bin, node] = scale * val
            end
        end
    end
    return out
end

_redshifted_mean_intensity(
    prepared::_PreparedIntensityCatalog,
    ::Nothing,
) = prepared.draws.node_intensity
_redshifted_mean_intensity(
    prepared::_PreparedIntensityCatalog,
    weights::AbstractVector,
) = _redshifted_mean_intensity(
    prepared.intensity_scale,
    prepared.interp_index,
    prepared.interp_fraction,
    _matvec(prepared.catalog.intensity, weights),
)

_inclination_moments(prepared::_PreparedIntensityCatalog) = inclination_moments(
    prepared.catalog.inclination,
)

_strain_psd(prepared::_PreparedIntensityCatalog, kernel, weights) = _inclination_moments(
    prepared,
).mean .*
    (_redshifted_mean_intensity(prepared, weights) * kernel)

# Quantities on the redshift nodes for one `Λ`. `kernel` includes the quadrature weights.
function _redshift_integrand(prepared::_PreparedIntensityCatalog, Λ::NamedTuple)
    (; redshift, redshift_weights, catalog) = prepared
    cosmo = _cosmology(prepared.cosmology, Λ)
    rate = rate_density.(_merger_rate(prepared.merger_rate, Λ, cosmo), redshift)
    ratio = _gw_to_em_distance_ratios(prepared.distance_ratio, redshift, Λ)
    kernel = redshift_weights .*
        phinney_kernel(redshift, rate, ratio, cosmo, catalog.reference_distance)
    return (; cosmo, rate, ratio, kernel)
end

# One solution serves the luminosity distances and the total rate. Nothing here needs the
# lookback time.
const _DISTANCE_SOLVER = BackgroundSolver(; lookback = false)

_distance_solution(prepared::_PreparedIntensityCatalog, state) = solve(
    state.cosmo,
    _DISTANCE_SOLVER;
    grid = prepared.redshift,
)

_observer_merger_rate(
    prepared::_PreparedIntensityCatalog,
    state,
    sol,
) = observer_merger_rate(sol, prepared.redshift_weights, state.rate)

function _second_moment_weights(prepared::_PreparedIntensityCatalog, state, sol)
    gw_distance = state.ratio .* luminosity_distance(sol)
    return @. state.kernel * (prepared.catalog.reference_distance / gw_distance)^2
end

# Add an interpolated node Gram, including the node's squared intensity scale.
function _add_node_second_moment!(
    moment,
    prepared::_PreparedIntensityCatalog,
    gram,
    node,
    weight,
)
    nfreq = size(prepared.interp_index, 1)
    coeff = weight * prepared.intensity_scale[node]^2
    @inbounds for b2 in 1:nfreq
        j = prepared.interp_index[b2, node]
        j == 0 && continue
        f2 = prepared.interp_fraction[b2, node]
        w2_0 = 1 - f2
        w2_1 = f2
        for b1 in 1:b2
            i = prepared.interp_index[b1, node]
            i == 0 && continue
            f1 = prepared.interp_fraction[b1, node]
            w1_0 = 1 - f1
            w1_1 = f1
            val = w1_0 * (w2_0 * gram[i, j] + w2_1 * gram[i, j + 1]) +
                w1_1 * (w2_0 * gram[i + 1, j] + w2_1 * gram[i + 1, j + 1])
            contrib = coeff * val
            moment[b1, b2] += contrib
            if b1 != b2
                moment[b2, b1] += contrib
            end
        end
    end
    return moment
end

function _second_moment(prepared::_PreparedIntensityCatalog, gram, second_moment_weights)
    nfreq, nnode = size(prepared.interp_index)
    T = promote_type(eltype(gram), eltype(second_moment_weights))
    moment = zeros(T, nfreq, nfreq)
    for node in 1:nnode
        _add_node_second_moment!(moment, prepared, gram, node, second_moment_weights[node])
    end
    return _inclination_moments(prepared).mean_square .* moment
end

_gram(solver::_CatalogMomentsSolver, ::Nothing) = solver.gram
_gram(solver::_CatalogMomentsSolver, weights::AbstractVector) = _intensity_second_moment(
    solver.prepared.catalog.intensity,
    weights,
)

# The spectrum alone needs neither distances nor the total rate.
function _catalog_spectrum(prepared::_PreparedIntensityCatalog, Λ::NamedTuple)
    kernel = _redshift_integrand(prepared, Λ).kernel
    return _strain_psd(
        prepared,
        kernel,
        _draw_weights(_log_ratios(prepared, Λ; strict = true)),
    )
end

function _catalog_moments(solver::_CatalogMomentsSolver, Λ::NamedTuple; strict::Bool)
    prepared = solver.prepared
    state = _redshift_integrand(prepared, Λ)
    sol = _distance_solution(prepared, state)
    log_ratios = _log_ratios(prepared, Λ; strict)
    weights = _draw_weights(log_ratios)
    moments = (;
        strain_psd = _strain_psd(prepared, state.kernel, weights),
        intensity_second_moment_rate = _second_moment(
            prepared,
            _gram(solver, weights),
            _second_moment_weights(prepared, state, sol),
        ),
        observer_merger_rate = _observer_merger_rate(prepared, state, sol),
    )
    return moments, _relative_ess(log_ratios; strict)
end

(solver::_CatalogSpectrumSolver)(Λ::NamedTuple) = _catalog_spectrum(solver.prepared, Λ)
(solver::_CatalogMomentsSolver)(Λ::NamedTuple) = first(_catalog_moments(
    solver,
    Λ;
    strict = true,
))

# Skip the second moment when moments are asked only for the mean.
_spectral_density(
    background::BackgroundMoments{<:_CatalogMomentsSolver},
    Λ::NamedTuple,
) = _catalog_spectrum(background.solver.prepared, Λ)

# Likelihood evaluations reject bad importance ratios through a NaN ESS instead of throwing.
function _evaluate(background::BackgroundSpectrum{<:_CatalogSpectrumSolver}, Λ::NamedTuple)
    prepared = background.solver.prepared
    state = _redshift_integrand(prepared, Λ)
    log_ratios = _log_ratios(prepared, Λ; strict = false)
    return (;
        strain_psd = _strain_psd(prepared, state.kernel, _draw_weights(log_ratios)),
        intensity_second_moment_rate = nothing,
        observer_merger_rate = _observer_merger_rate(
            prepared,
            state,
            _distance_solution(prepared, state),
        ),
        importance_relative_ess = _relative_ess(log_ratios; strict = false),
    )
end

function _evaluate(background::BackgroundMoments{<:_CatalogMomentsSolver}, Λ::NamedTuple)
    moments, ess = _catalog_moments(background.solver, Λ; strict = false)
    return merge(moments, (; importance_relative_ess = ess))
end

# Matrix-vector product. A ForwardDiff.Dual overload lives in
# `ext/GWBackgroundForwardDiffExt.jl` so ForwardDiff stays a weak dependency.
function _matvec(A::AbstractMatrix{<:Real}, weights::AbstractVector{<:Real})
    length(weights) == size(A, 2) ||
        throw(DimensionMismatch("weight length must match intensity sample dimension"))
    return A * weights
end

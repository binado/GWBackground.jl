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
distance. `intensity` is `(nfreq, nsources)`.
"""
struct ReferenceIntensityCatalog{S <: NamedTuple}
    frequencies::Vector{Float64}
    intensity::Matrix{Float64}
    intrinsic::S
    proposal_log_prob::Vector{Float64}
    reference_redshift::Float64
    reference_distance::Float64

    function ReferenceIntensityCatalog(
        frequencies::Vector{Float64},
        intensity::Matrix{Float64},
        intrinsic::S,
        proposal_log_prob::Vector{Float64},
        reference_redshift::Float64,
        reference_distance::Float64,
    ) where {S <: NamedTuple}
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
        length(proposal_log_prob) == nsource ||
            throw(DimensionMismatch("proposal_log_prob must have one entry per source"))
        all(x -> isfinite(x), proposal_log_prob) ||
            throw(ArgumentError("proposal_log_prob must be finite"))
        for values in intrinsic
            length(values) == nsource ||
                throw(DimensionMismatch("intrinsic columns must have one entry per source"))
        end
        isfinite(reference_redshift) && reference_redshift >= 0 ||
            throw(ArgumentError("reference_redshift must be finite and non-negative"))
        isfinite(reference_distance) && reference_distance > 0 ||
            throw(ArgumentError("reference_distance must be finite and positive"))
        return new{S}(
            frequencies,
            intensity,
            intrinsic,
            proposal_log_prob,
            reference_redshift,
            reference_distance,
        )
    end
end

function ReferenceIntensityCatalog(;
    frequencies,
    intensity,
    intrinsic::NamedTuple,
    proposal_log_prob,
    reference_redshift::Real,
    reference_distance::Real,
)
    frequencies = Float64.(collect(frequencies))
    intensity = Matrix{Float64}(intensity)
    proposal_log_prob = Float64.(collect(proposal_log_prob))
    return ReferenceIntensityCatalog(
        frequencies,
        intensity,
        intrinsic,
        proposal_log_prob,
        Float64(reference_redshift),
        Float64(reference_distance),
    )
end

"""
    ReferenceIntensityCatalog(frequencies, generator, samples; kwargs...)

Generate face-on intensities with `intensity`. The waveform uses
`reference_redshift` to convert `source_frame_mass_1` and `source_frame_mass_2` to
detector-frame masses. If `samples` supplies `detector_frame_mass_1/2` or `mass_1/2`
instead, those masses must already be in the detector frame at `reference_redshift`.
`samples` is a `NamedTuple` of equal-length columns or a `StructVector` of events.
Waveforms are generated with `theta_jn = 0` at the gravitational-wave luminosity
distance `Ξ(z) d_L(z)`. Supply `xi_0` and `xi_n` together for modified propagation;
omit both for GR. The catalog stores the original sample columns as a `NamedTuple`.
"""
function ReferenceIntensityCatalog(
    frequencies::AbstractRange{<:Real},
    generator::AbstractWaveformGenerator{FrequencyDomain},
    samples::NamedTuple;
    proposal_log_prob,
    reference_redshift::Real,
    cosmology::AbstractCosmology,
    xi_0::Union{Nothing, Real} = nothing,
    xi_n::Union{Nothing, Real} = nothing,
)
    isempty(samples) && throw(ArgumentError("samples must contain at least one column"))
    nsource = length(first(samples))
    all(column -> length(column) == nsource, samples) ||
        throw(DimensionMismatch("all sample columns must have the same length"))
    isnothing(xi_0) == isnothing(xi_n) ||
        throw(ArgumentError("xi_0 and xi_n must be supplied together"))
    ratio = isnothing(xi_0) ? 1.0 : _distance_ratio(reference_redshift, xi_0, xi_n)
    distance = luminosity_distance(cosmology, reference_redshift) * ratio
    sources = map(1:nsource) do index
        source = NamedTuple{keys(samples)}(ntuple(k -> samples[k][index], length(samples)))
        return merge(
            source,
            (;
                redshift = reference_redshift,
                luminosity_distance = distance,
                theta_jn = 0.0,
            ),
        )
    end
    return ReferenceIntensityCatalog(;
        frequencies = Float64.(collect(frequencies)),
        intensity = intensity(frequencies, sources, generator),
        intrinsic = samples,
        proposal_log_prob,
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

function _distance_ratio(redshift::Real, xi_0::Real, xi_n::Real)
    return xi_0 + (1 - xi_0) / (1 + redshift)^xi_n
end

"""GW-to-EM luminosity-distance ratio using GWDistributions keys `xi_0` and `xi_n`; one when both are absent."""
function propagation_distance_ratio(redshift::AbstractVector{<:Real}, Λ::NamedTuple)
    (haskey(Λ, :Ξ₀) || haskey(Λ, :Ξₙ)) &&
        throw(ArgumentError("use xi_0 and xi_n for modified propagation"))
    haskey(Λ, :xi_0) == haskey(Λ, :xi_n) ||
        throw(ArgumentError("xi_0 and xi_n must be supplied together"))
    haskey(Λ, :xi_0) || return ones(length(redshift))
    return [_distance_ratio(z, Λ.xi_0, Λ.xi_n) for z in redshift]
end

"""
    phinney_kernel(redshift, merger_rate, distance_ratio, cosmology, reference_distance)

`K(z)` in mergers per second per unit redshift. `merger_rate` is the source-frame
rate density in Gpc⁻³ yr⁻¹.
"""
function phinney_kernel(
    redshift::AbstractVector{<:Real},
    merger_rate::AbstractVector{<:Real},
    distance_ratio::AbstractVector{<:Real},
    cosmology::AbstractCosmology,
    reference_distance::Real,
)
    prefactor = 1.0e-9 /
        JULIAN_YEAR_SEC *
        4π *
        hubble_distance(cosmology) *
        reference_distance^2
    return [
        prefactor *
            merger_rate[i] /
            ((1 + redshift[i])^3 * E(cosmology, redshift[i]) * distance_ratio[i]^2)
        for i in eachindex(redshift)
    ]
end

function _scale_factor_quadrature(minimum_redshift, maximum_redshift, n_nodes)
    n_nodes > 0 || throw(ArgumentError("num_redshift_nodes must be positive"))
    0 <= minimum_redshift < maximum_redshift ||
        throw(ArgumentError("redshift bounds must satisfy 0 <= minimum < maximum"))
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

"""
How a [`CompactBinaryBackground`](@ref) weights its catalog draws: [`UniformWeights`](@ref)
when the target population is the proposal, [`Reweighting`](@ref) when it depends on `Λ`.
"""
abstract type AbstractWeighting end

"""
    UniformWeights()

The target population is the proposal, so every draw has weight `1/n`. The intensity
contraction is then independent of `Λ` and is done once when the
[`CompactBinaryBackground`](@ref) is built.
"""
struct UniformWeights <: AbstractWeighting end

"""
    Reweighting(log_prob)

Importance reweighting of a [`CompactBinaryBackground`](@ref): `log_prob(intrinsic, Λ)`
returns the target log density of every catalog draw. The background subtracts its proposal
log density to get the log importance weights, recomputed from `Λ` on every call.
"""
struct Reweighting{F} <: AbstractWeighting
    log_prob::F
end

# What `UniformWeights` resolves to once the catalog intensity is known.
struct _UniformContraction <: AbstractWeighting
    mean_intensity::Vector{Float64}
end

function _resolve(::UniformWeights, intensity::Matrix{Float64})
    weights = _uniform_weights(intensity)
    return _UniformContraction(_contract_intensity(intensity, weights))
end
_resolve(weighting::Reweighting, ::Matrix{Float64}) = weighting

"""
    CompactBinaryBackground(catalog; merger_rate, minimum_redshift, maximum_redshift,
        num_redshift_nodes, cosmology = FlatLCDM, weighting = UniformWeights())

Compact binary coalescing background built from a [`ReferenceIntensityCatalog`](@ref),
independent of any observed frequency grid.
`merger_rate(z, Λ)` returns the source-frame rate density at one redshift, in
Gpc⁻³ yr⁻¹. `weighting` is an [`AbstractWeighting`](@ref) that selects the target population.
`cosmology(Λ)` returns the `AbstractCosmology` at a hyperparameter point: a cosmology type
builds itself from the matching fields of `Λ` (`FlatWCDM` reads `H₀`, `Ωₘ`, `w0`), and any
other callable reparametrises, e.g. `Λ -> FlatLCDM(100 * Λ.h, Λ.Ωₘ)`. Luminosity distance
and all-sky `dV_c/dz` on the redshift nodes are the on-grid values of
`solve(cosmology; grid = redshift)`.

The catalog is face-on, so the spectrum applies the `2/5` inclination average itself.
Observed frequencies are supplied when evaluating [`spectral_density`](@ref),
[`intensity_second_moment`](@ref), or [`background_moments`](@ref), and must lie inside
`catalog.frequencies`. At redshift `z` the catalog is queried at `f (1+z)/(1+z_ref)`, and
nodes whose query exceeds the top catalog frequency contribute exactly zero: that truncation
is intended for high redshift, so choose a catalog band that covers the observed band
redshifted over the window.

The redshift window must start at or above `catalog.reference_redshift`: sources below it
are not integrated, so the spectrum and `total_merger_rate` would omit the local volume.
Build the catalog at the lower edge of the window to include it.
"""
struct CompactBinaryBackground{K, S <: NamedTuple, R, W <: AbstractWeighting} <:
    AbstractBackground
    intensity::Matrix{Float64}
    reference_frequencies::Vector{Float64}
    intrinsic::S
    proposal_log_prob::Vector{Float64}
    reference_redshift::Float64
    reference_distance::Float64
    redshift::Vector{Float64}
    redshift_weights::Vector{Float64}
    scale_factor::Vector{Float64}
    amplitude::Vector{Float64}
    merger_rate::R
    cosmology::K
    weighting::W
    function CompactBinaryBackground(
        intensity::Matrix{Float64},
        reference_frequencies::Vector{Float64},
        intrinsic::S,
        proposal_log_prob::Vector{Float64},
        reference_redshift::Float64,
        reference_distance::Float64,
        redshift::Vector{Float64},
        redshift_weights::Vector{Float64},
        scale_factor::Vector{Float64},
        amplitude::Vector{Float64},
        merger_rate::R,
        cosmology::K,
        weighting::AbstractWeighting,
    ) where {K, S <: NamedTuple, R}
        nref, nsource = size(intensity)
        length(reference_frequencies) == nref ||
            throw(DimensionMismatch(
                "reference_frequencies must match intensity rows ($nref)",
            ))
        length(proposal_log_prob) == nsource ||
            throw(DimensionMismatch(
                "proposal_log_prob has $(length(proposal_log_prob)) entries for $nsource catalog draws",
            ))
        nnode = length(redshift)
        length(redshift_weights) == length(scale_factor) == length(amplitude) == nnode ||
            throw(DimensionMismatch(
                "redshift, redshift_weights, scale_factor and amplitude must each have $nnode nodes",
            ))
        isfinite(reference_redshift) && reference_redshift >= 0 ||
            throw(ArgumentError("reference_redshift must be finite and non-negative"))
        isfinite(reference_distance) && reference_distance > 0 ||
            throw(ArgumentError("reference_distance must be positive"))
        resolved = _resolve(weighting, intensity)
        return new{K, S, R, typeof(resolved)}(
            intensity,
            reference_frequencies,
            intrinsic,
            proposal_log_prob,
            reference_redshift,
            reference_distance,
            redshift,
            redshift_weights,
            scale_factor,
            amplitude,
            merger_rate,
            cosmology,
            resolved,
        )
    end
end

function CompactBinaryBackground(
    catalog::ReferenceIntensityCatalog;
    merger_rate,
    minimum_redshift::Real,
    maximum_redshift::Real,
    num_redshift_nodes::Integer,
    cosmology = FlatLCDM,
    weighting::AbstractWeighting = UniformWeights(),
)
    minimum_redshift >= catalog.reference_redshift ||
        throw(ArgumentError(
            "the window's lower edge is below the catalog reference redshift",
        ))
    redshift, weights = _scale_factor_quadrature(
        minimum_redshift,
        maximum_redshift,
        num_redshift_nodes,
    )
    scale_factor = @. (1 + redshift) / (1 + catalog.reference_redshift)
    return CompactBinaryBackground(
        catalog.intensity,
        catalog.frequencies,
        catalog.intrinsic,
        catalog.proposal_log_prob,
        catalog.reference_redshift,
        catalog.reference_distance,
        redshift,
        weights,
        scale_factor,
        scale_factor.^4,
        merger_rate,
        _cosmology_map(cosmology),
        weighting,
    )
end

struct _PreparedCompactBinaryBackground{
    B <: CompactBinaryBackground,
    N <: Union{Nothing, Matrix{Float64}},
    G <: Union{Nothing, Matrix{Float64}},
}
    background::B
    frequencies::Vector{Float64}
    interp_index::Matrix{Int}
    interp_fraction::Matrix{Float64}
    node_intensity::N
    gram::G
end

_prepare_node_intensity(
    weighting::_UniformContraction,
    bg::CompactBinaryBackground,
    interp_index,
    interp_fraction,
) = _node_intensity(bg, interp_index, interp_fraction, weighting.mean_intensity)
_prepare_node_intensity(::Reweighting, ::CompactBinaryBackground, _, _) = nothing

_prepare_gram(::Val{false}, ::AbstractWeighting, ::CompactBinaryBackground) = nothing
_prepare_gram(
    ::Val{true},
    ::_UniformContraction,
    bg::CompactBinaryBackground,
) = _weighted_gram(bg.intensity, _uniform_weights(bg.intensity))
_prepare_gram(::Val{true}, ::Reweighting, ::CompactBinaryBackground) = nothing

function _prepare_background(
    bg::CompactBinaryBackground,
    frequencies::AbstractVector{<:Real};
    need_gram::Val = Val(false),
)
    observed = Float64.(collect(frequencies))
    !isempty(observed) && all(>(0), observed) ||
        throw(ArgumentError("observed frequencies must be non-empty and positive"))
    minimum(observed) >= bg.reference_frequencies[1] ||
        throw(ArgumentError(
            "observed frequencies must be >= catalog minimum frequency $(bg.reference_frequencies[1])",
        ))
    maximum(observed) <= bg.reference_frequencies[end] ||
        throw(ArgumentError(
            "observed frequencies must be <= catalog maximum frequency $(bg.reference_frequencies[end])",
        ))
    query = log.(observed) .+ log.(bg.scale_factor)'
    log_ref = log.(bg.reference_frequencies)
    interp_index, interp_fraction = _precompute_log_interp(query, log_ref)
    node_intensity = _prepare_node_intensity(
        bg.weighting,
        bg,
        interp_index,
        interp_fraction,
    )
    gram = _prepare_gram(need_gram, bg.weighting, bg)
    return _PreparedCompactBinaryBackground(
        bg,
        observed,
        interp_index,
        interp_fraction,
        node_intensity,
        gram,
    )
end

_uniform_weights(intensity) = fill(1 / size(intensity, 2), size(intensity, 2))

_weighted_gram(intensity, weights) = (intensity .* weights') * transpose(intensity)

# Draw weights for one `Λ`: `(; log_weights, weights)`. Uniform weights never build a
# length-n vector; both fields are `nothing` and every consumer dispatches on the
# weighting instead. `strict = false` lets NaN/`+Inf` propagate during sampling.
_importance(::_UniformContraction, ::CompactBinaryBackground, ::NamedTuple, ::Bool) = (;
    log_weights = nothing,
    weights = nothing,
)
function _importance(
    reweighting::Reweighting,
    bg::CompactBinaryBackground,
    Λ::NamedTuple,
    strict::Bool,
)
    target = reweighting.log_prob(bg.intrinsic, Λ)
    length(target) == length(bg.proposal_log_prob) ||
        throw(DimensionMismatch(
            "log_prob returned $(length(target)) values for " *
                "$(length(bg.proposal_log_prob)) draws",
        ))
    log_weights = target .- bg.proposal_log_prob
    strict && _check_log_weights(log_weights)
    # Both moments use the same importance ratios divided by the draw count.
    return (; log_weights, weights = exp.(log_weights) ./ length(log_weights))
end
_importance(bg::CompactBinaryBackground, Λ::NamedTuple; strict::Bool = true) = _importance(
    bg.weighting,
    bg,
    Λ,
    strict,
)

_relative_ess(::_UniformContraction, _; strict::Bool = true) = 1.0
_relative_ess(::Reweighting, log_weights; strict::Bool = true) = relative_ess(
    log_weights;
    strict,
)

function _phinney_kernel_weights(
    bg::CompactBinaryBackground,
    cosmo::AbstractCosmology,
    rate::AbstractVector{<:Real},
    ratio::AbstractVector{<:Real},
)
    return bg.redshift_weights .*
        phinney_kernel(bg.redshift, rate, ratio, cosmo, bg.reference_distance)
end

# One `CosmologySolution` shares the `1/E` integral across luminosity distance and
# all-sky volume. `E` and `hubble_distance` stay exact on the cosmology.
function _redshift_distances(cosmo::AbstractCosmology, redshift)
    sol = solve(cosmo; grid = redshift)
    return (;
        luminosity_distance = luminosity_distance(sol),
        differential_comoving_volume = 4π .* comoving_volume_element(sol),
    )
end

function _total_merger_rate(
    bg::CompactBinaryBackground,
    differential_comoving_volume::AbstractVector{<:Real},
    rate::AbstractVector{<:Real},
)
    differential = @. 1.0e-9 *
        rate *
        differential_comoving_volume /
        ((1 + bg.redshift) * JULIAN_YEAR_SEC)
    return sum(bg.redshift_weights .* differential)
end

_mean_intensity(
    weighting::_UniformContraction,
    ::CompactBinaryBackground,
    ::Nothing,
) = weighting.mean_intensity
_mean_intensity(::Reweighting, bg::CompactBinaryBackground, weights) = _contract_intensity(
    bg.intensity,
    weights,
)

# Gram matrix `A diag(w) Aᵀ`; precomputed on prepared backgrounds for uniform weights.
_gram(
    prepared::_PreparedCompactBinaryBackground{<:Any, <:Any, Matrix{Float64}},
    ::Nothing,
) = prepared.gram
_gram(
    prepared::_PreparedCompactBinaryBackground{<:Any, <:Any, Nothing},
    ::Nothing,
) = _weighted_gram(
    prepared.background.intensity,
    _uniform_weights(prepared.background.intensity),
)
_gram(prepared::_PreparedCompactBinaryBackground, weights::AbstractVector) = _weighted_gram(
    prepared.background.intensity,
    weights,
)

function _node_intensity(
    bg::CompactBinaryBackground,
    interp_index,
    interp_fraction,
    mean_intensity,
)
    nfreq, nnode = size(interp_index)
    T = promote_type(eltype(mean_intensity), Float64)
    out = Matrix{T}(undef, nfreq, nnode)
    @inbounds for node in 1:nnode
        scale = bg.amplitude[node]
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

function _second_moment_weights(
    bg::CompactBinaryBackground,
    luminosity_distances::AbstractVector{<:Real},
    kernel::AbstractVector{<:Real},
    ratio::AbstractVector{<:Real},
)
    gw_distance = ratio .* luminosity_distances
    distance_factor = @. (bg.reference_distance / gw_distance)^2
    return kernel .* distance_factor
end

# Add an interpolated node Gram, including the node's squared amplitude.
function _add_node_second_moment!(
    moment,
    prepared::_PreparedCompactBinaryBackground,
    gram,
    node,
    weight,
)
    bg = prepared.background
    nfreq = size(prepared.interp_index, 1)
    coeff = weight * bg.amplitude[node]^2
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

function _second_moment_from_weights(
    prepared::_PreparedCompactBinaryBackground,
    luminosity_distances,
    kernel,
    ratio,
    weights,
)
    gram = _gram(prepared, weights)
    variance_kernel = _second_moment_weights(
        prepared.background,
        luminosity_distances,
        kernel,
        ratio,
    )
    return _second_moment_from_gram(prepared, gram, variance_kernel)
end

function _second_moment_from_gram(
    prepared::_PreparedCompactBinaryBackground,
    gram,
    variance_kernel,
)
    nfreq, nnode = size(prepared.interp_index)
    T = promote_type(eltype(gram), eltype(variance_kernel))
    moment = zeros(T, nfreq, nfreq)
    for node in 1:nnode
        _add_node_second_moment!(moment, prepared, gram, node, variance_kernel[node])
    end
    return INCLINATION_RAW_SECOND_MOMENT .* moment
end

function _kernel_state(bg::CompactBinaryBackground, Λ::NamedTuple)
    cosmo = _cosmology(bg, Λ)
    rate = _merger_rate(bg, Λ)
    ratio = propagation_distance_ratio(bg.redshift, Λ)
    return cosmo, rate, ratio, _phinney_kernel_weights(bg, cosmo, rate, ratio)
end

function _spectrum(prepared::_PreparedCompactBinaryBackground, kernel, ::Nothing)
    return INCLINATION_MEAN .* (prepared.node_intensity * kernel)
end

function _spectrum(prepared::_PreparedCompactBinaryBackground, kernel, weights)
    bg = prepared.background
    mean_intensity = _mean_intensity(bg.weighting, bg, weights)
    nodes = _node_intensity(
        bg,
        prepared.interp_index,
        prepared.interp_fraction,
        mean_intensity,
    )
    return INCLINATION_MEAN .* (nodes * kernel)
end

# `Val` dispatch keeps `_catalog_moments` type-stable: the second-moment field is `Nothing` or an
# array, decided at compile time.
_maybe_second_moment(::Val{false}, args...) = nothing
_maybe_second_moment(::Val{true}, args...) = _second_moment_from_weights(args...)

function _catalog_moments(
    prepared::_PreparedCompactBinaryBackground,
    Λ::NamedTuple,
    need_second_moment::Val;
    strict::Bool = true,
)
    bg = prepared.background
    cosmo, rate, ratio, kernel = _kernel_state(bg, Λ)
    distances = _redshift_distances(cosmo, bg.redshift)
    log_weights, weights = _importance(bg, Λ; strict)
    second_moment = _maybe_second_moment(
        need_second_moment,
        prepared,
        distances.luminosity_distance,
        kernel,
        ratio,
        weights,
    )
    moments = BackgroundMoments(
        _spectrum(prepared, kernel, weights),
        second_moment,
        _total_merger_rate(bg, distances.differential_comoving_volume, rate),
    )
    return moments, _relative_ess(bg.weighting, log_weights; strict)
end

function spectral_density(prepared::_PreparedCompactBinaryBackground, Λ::NamedTuple)
    _, _, _, kernel = _kernel_state(prepared.background, Λ)
    return _spectrum(prepared, kernel, _importance(prepared.background, Λ).weights)
end

function spectral_density(bg::CompactBinaryBackground, frequencies::AbstractVector{<:Real})
    prepared = _prepare_background(bg, frequencies)
    return Λ -> spectral_density(prepared, Λ)
end

function spectral_density(
    bg::CompactBinaryBackground,
    frequencies::AbstractVector{<:Real},
    Λ::NamedTuple,
)
    return spectral_density(_prepare_background(bg, frequencies), Λ)
end

function intensity_second_moment(prepared::_PreparedCompactBinaryBackground, Λ::NamedTuple)
    bg = prepared.background
    cosmo, _, ratio, kernel = _kernel_state(bg, Λ)
    distances = _redshift_distances(cosmo, bg.redshift)
    weights = _importance(bg, Λ).weights
    return _second_moment_from_weights(
        prepared,
        distances.luminosity_distance,
        kernel,
        ratio,
        weights,
    )
end

function intensity_second_moment(
    bg::CompactBinaryBackground,
    frequencies::AbstractVector{<:Real},
)
    prepared = _prepare_background(bg, frequencies; need_gram = Val(true))
    return Λ -> intensity_second_moment(prepared, Λ)
end

function intensity_second_moment(
    bg::CompactBinaryBackground,
    frequencies::AbstractVector{<:Real},
    Λ::NamedTuple,
)
    return intensity_second_moment(
        _prepare_background(bg, frequencies; need_gram = Val(true)),
        Λ,
    )
end

background_moments(prepared::_PreparedCompactBinaryBackground, Λ::NamedTuple) = first(
    _catalog_moments(prepared, Λ, Val(true)),
)

function background_moments(
    bg::CompactBinaryBackground,
    frequencies::AbstractVector{<:Real},
)
    prepared = _prepare_background(bg, frequencies; need_gram = Val(true))
    return Λ -> background_moments(prepared, Λ)
end

function background_moments(
    bg::CompactBinaryBackground,
    frequencies::AbstractVector{<:Real},
    Λ::NamedTuple,
)
    return background_moments(
        _prepare_background(bg, frequencies; need_gram = Val(true)),
        Λ,
    )
end

function total_merger_rate(bg::CompactBinaryBackground, Λ::NamedTuple)
    cosmo = _cosmology(bg, Λ)
    distances = _redshift_distances(cosmo, bg.redshift)
    return _total_merger_rate(
        bg,
        distances.differential_comoving_volume,
        _merger_rate(bg, Λ),
    )
end

function importance_relative_ess(bg::CompactBinaryBackground, Λ::NamedTuple)
    return _relative_ess(bg.weighting, _importance(bg, Λ).log_weights)
end

# Matrix-vector contraction for intensity matrices. A ForwardDiff.Dual overload lives in
# `ext/GWBackgroundForwardDiffExt.jl` so ForwardDiff stays a weak dependency.
function _contract_intensity(A::AbstractMatrix{<:Real}, weights::AbstractVector{<:Real})
    length(weights) == size(A, 2) ||
        throw(DimensionMismatch("weight length must match intensity sample dimension"))
    return A * weights
end

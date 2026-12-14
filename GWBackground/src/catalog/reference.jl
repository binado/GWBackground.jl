# Reference-catalog spectrum. The redshift integral is Gauss–Legendre in the scale
# factor, and the intensity is rescaled in log frequency from a face-on catalog.

# NaN or +Inf log weights are bugs in the target density, not a statistical property of
# the sample. `-Inf` (a draw outside the target's support) is legitimate.
_isbad_log_weight(value) = isnan(value) || value == Inf

function _check_log_weights(log_weights::AbstractVector{<:Real})
    for (index, value) in pairs(log_weights)
        (isnan(value) || value == Inf) && throw(
            ArgumentError(
                "log importance weight $index is $value; the target density must return " *
                    "finite values or -Inf"
            )
        )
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
    ReferenceCatalog

Face-on intensities at one reference redshift and gravitational-wave luminosity
distance. `intensity` is `(nfreq, nsources)`.
"""
struct ReferenceCatalog{S <: NamedTuple}
    frequencies::Vector{Float64}
    intensity::Matrix{Float64}
    intrinsic::S
    proposal_log_prob::Vector{Float64}
    reference_redshift::Float64
    reference_distance::Float64

    function ReferenceCatalog(
            frequencies::Vector{Float64},
            intensity::Matrix{Float64},
            intrinsic::S,
            proposal_log_prob::Vector{Float64},
            reference_redshift::Float64,
            reference_distance::Float64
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
            frequencies, intensity, intrinsic, proposal_log_prob,
            reference_redshift, reference_distance
        )
    end
end

function ReferenceCatalog(;
        frequencies,
        intensity,
        intrinsic::NamedTuple,
        proposal_log_prob,
        reference_redshift::Real,
        reference_distance::Real
    )
    frequencies = Float64.(collect(frequencies))
    intensity = Matrix{Float64}(intensity)
    proposal_log_prob = Float64.(collect(proposal_log_prob))
    return ReferenceCatalog(
        frequencies, intensity, intrinsic, proposal_log_prob,
        Float64(reference_redshift), Float64(reference_distance)
    )
end

"""
    ReferenceCatalog(frequencies, generator, samples; kwargs...)

Generate face-on intensities with `polarization_power`. The waveform uses
`reference_redshift` to convert `source_frame_mass_1` and `source_frame_mass_2` to
detector-frame masses. If `samples` supplies `detector_frame_mass_1/2` or `mass_1/2`
instead, those masses must already be in the detector frame at `reference_redshift`.
Waveforms are generated with `theta_jn = 0` at the gravitational-wave luminosity
distance `Ξ(z) d_L(z)`. The catalog stores the original sample columns.
"""
function ReferenceCatalog(
        frequencies::AbstractRange{<:Real},
        generator::AbstractWaveformGenerator,
        samples::NamedTuple;
        proposal_log_prob,
        reference_redshift::Real,
        cosmology::AbstractCosmology,
        Ξ₀::Real = 1.0,
        Ξₙ::Real = 0.0
    )
    isempty(samples) && throw(ArgumentError("samples must contain at least one column"))
    nsource = length(first(samples))
    all(column -> length(column) == nsource, samples) ||
        throw(DimensionMismatch("all sample columns must have the same length"))
    distance = luminosity_distance(cosmology, reference_redshift) *
        _distance_ratio(reference_redshift, Ξ₀, Ξₙ)
    sources = map(1:nsource) do index
        source = NamedTuple{keys(samples)}(ntuple(k -> samples[k][index], length(samples)))
        return merge(source, (; redshift = reference_redshift, luminosity_distance = distance, theta_jn = 0.0))
    end
    return ReferenceCatalog(;
        frequencies = Float64.(collect(frequencies)),
        intensity = polarization_power(frequencies, sources, generator),
        intrinsic = samples,
        proposal_log_prob,
        reference_redshift,
        reference_distance = distance
    )
end

function _distance_ratio(redshift::Real, Ξ₀::Real, Ξₙ::Real)
    return Ξ₀ + (1 - Ξ₀) / (1 + redshift)^Ξₙ
end

"""`Ξ(z) = Ξ₀ + (1 − Ξ₀) / (1 + z)^Ξₙ`, or one when the hyperparameters omit `Ξ₀`."""
function propagation_distance_ratio(redshift::AbstractVector{<:Real}, Λ::NamedTuple)
    haskey(Λ, :Ξ₀) || return ones(length(redshift))
    return [_distance_ratio(z, Λ.Ξ₀, Λ.Ξₙ) for z in redshift]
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
        reference_distance::Real
    )
    prefactor = 1.0e-9 / JULIAN_YEAR_SEC * 4π * hubble_distance(cosmology) *
        reference_distance^2
    return [
        prefactor * merger_rate[i] / (
            (1 + redshift[i])^3 * E(cosmology, redshift[i]) * distance_ratio[i]^2
        ) for i in eachindex(redshift)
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
    return redshift, quadrature ./ scale .^ 2
end

function _precompute_log_interp(query::AbstractMatrix{<:Real}, reference::AbstractVector{<:Real})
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
How a [`CatalogModel`](@ref) weights its catalog draws: [`UniformWeights`](@ref) when the
target population is the proposal, [`Reweighting`](@ref) when it depends on `Λ`.
"""
abstract type AbstractWeighting end

"""
    UniformWeights(; cache_second_moment = false)

The target population is the proposal, so every draw has weight `1/n`. The intensity
contraction is then independent of `Λ` and is done once when the [`CatalogModel`](@ref) is
built. `cache_second_moment = true` also precomputes the intensity Gram matrix, which a
dense observation otherwise recomputes on each evaluation.
"""
Base.@kwdef struct UniformWeights <: AbstractWeighting
    cache_second_moment::Bool = false
end

"""
    Reweighting(log_prob)

Importance reweighting of a [`CatalogModel`](@ref): `log_prob(intrinsic, Λ)` returns the
target log density of every catalog draw. The model subtracts its proposal log density to
get the log importance weights, recomputed from `Λ` on every call.
"""
struct Reweighting{F} <: AbstractWeighting
    log_prob::F
end

# What `UniformWeights` resolves to once the catalog intensity is known. `G` is `Nothing`
# when the Gram matrix is not cached.
struct _UniformContraction{G <: Union{Nothing, Matrix{Float64}}} <: AbstractWeighting
    mean_intensity::Vector{Float64}
    gram::G
end

function _resolve(weighting::UniformWeights, intensity::Matrix{Float64})
    weights = _uniform_weights(intensity)
    gram = weighting.cache_second_moment ? _weighted_gram(intensity, weights) : nothing
    return _UniformContraction(_contract_intensity(intensity, weights), gram)
end
_resolve(weighting::Reweighting, ::Matrix{Float64}) = weighting

"""
    CatalogModel(catalog; frequencies, num_redshift_nodes, merger_rate, minimum_redshift,
        maximum_redshift, weighting = UniformWeights(), cosmology = FlatLCDM)

Spectral density of a [`ReferenceCatalog`](@ref) on an observed frequency grid.
`merger_rate(z, Λ)` returns the source-frame rate density at one redshift, in
Gpc⁻³ yr⁻¹. `weighting` is an [`AbstractWeighting`](@ref) that selects the target population.
`cosmology(Λ)` returns the `AbstractCosmology` at a hyperparameter point: a cosmology type
builds itself from the matching fields of `Λ` (`FlatWCDM` reads `H0`, `Ωm`, `w0`), and any
other callable reparametrises, e.g. `Λ -> FlatLCDM(100 * Λ.h, Λ.Ωm)`.

The catalog is face-on, so the spectrum applies the `2/5` inclination average itself.
Observed frequencies must lie inside the catalog band. At redshift `z` the catalog is
queried at `f (1+z)/(1+z_ref)`, and nodes whose query exceeds the top catalog frequency
contribute exactly zero: that truncation is intended for high redshift, so choose a catalog
band that covers the observed band redshifted over the window.

The redshift window must start at or above `catalog.reference_redshift`: sources below it
are not integrated, so the spectrum and `total_merger_rate` would omit the local volume.
Build the catalog at the lower edge of the window to include it.
"""
struct CatalogModel{K, S <: NamedTuple, R, W <: AbstractWeighting} <:
    AbstractBackgroundModel
    intensity::Matrix{Float64}
    frequencies::Vector{Float64}
    intrinsic::S
    proposal_log_prob::Vector{Float64}
    interp_index::Matrix{Int}
    interp_fraction::Matrix{Float64}
    amplitude::Vector{Float64}
    redshift::Vector{Float64}
    redshift_weights::Vector{Float64}
    reference_distance::Float64
    merger_rate::R
    cosmology::K
    weighting::W
    function CatalogModel(
            intensity::Matrix{Float64}, frequencies::Vector{Float64}, intrinsic::S, proposal_log_prob::Vector{Float64},
            interp_index::Matrix{Int}, interp_fraction::Matrix{Float64},
            amplitude::Vector{Float64}, redshift::Vector{Float64},
            redshift_weights::Vector{Float64}, reference_distance::Float64,
            merger_rate::R, cosmology::K, weighting::AbstractWeighting
        ) where {K, S <: NamedTuple, R}
        nsource = size(intensity, 2)
        nfreq, nnode = size(interp_index)
        length(frequencies) == nfreq ||
            throw(DimensionMismatch("frequencies must match the interpolation grid"))
        length(proposal_log_prob) == nsource || throw(
            DimensionMismatch(
                "proposal_log_prob has $(length(proposal_log_prob)) entries for $nsource catalog draws"
            )
        )
        size(interp_fraction) == (nfreq, nnode) || throw(
            DimensionMismatch(
                "interp_fraction must have the size of interp_index $((nfreq, nnode))"
            )
        )
        length(amplitude) == length(redshift) == length(redshift_weights) == nnode ||
            throw(
            DimensionMismatch(
                "amplitude, redshift and redshift_weights must each have $nnode nodes"
            )
        )
        reference_distance > 0 ||
            throw(ArgumentError("reference_distance must be positive"))
        resolved = _resolve(weighting, intensity)
        return new{K, S, R, typeof(resolved)}(
            intensity, frequencies, intrinsic, proposal_log_prob, interp_index, interp_fraction,
            amplitude, redshift, redshift_weights, reference_distance, merger_rate,
            cosmology, resolved
        )
    end
end

function CatalogModel(
        catalog::ReferenceCatalog;
        frequencies,
        num_redshift_nodes::Integer,
        merger_rate,
        minimum_redshift::Real,
        maximum_redshift::Real,
        weighting::AbstractWeighting = UniformWeights(),
        cosmology = FlatLCDM
    )
    minimum_redshift >= catalog.reference_redshift || throw(
        ArgumentError(
            "the window's lower edge is below the catalog reference redshift"
        )
    )
    observed = Float64.(collect(frequencies))
    !isempty(observed) && all(>(0), observed) ||
        throw(ArgumentError("observed frequencies must be non-empty and positive"))
    minimum(observed) >= catalog.frequencies[1] || throw(
        ArgumentError(
            "observed frequencies must be >= catalog minimum frequency $(catalog.frequencies[1])"
        )
    )
    maximum(observed) <= catalog.frequencies[end] || throw(
        ArgumentError(
            "observed frequencies must be <= catalog maximum frequency $(catalog.frequencies[end])"
        )
    )
    redshift, weights = _scale_factor_quadrature(
        minimum_redshift, maximum_redshift, num_redshift_nodes
    )
    scale = @. (1 + redshift) / (1 + catalog.reference_redshift)
    query = log.(observed) .+ log.(scale)'
    log_ref = log.(catalog.frequencies)
    interp_index, interp_fraction = _precompute_log_interp(query, log_ref)
    return CatalogModel(
        catalog.intensity,
        observed,
        catalog.intrinsic,
        catalog.proposal_log_prob,
        interp_index,
        interp_fraction,
        scale .^ 4,
        redshift,
        weights,
        catalog.reference_distance,
        merger_rate,
        _cosmology_map(cosmology),
        weighting
    )
end

_uniform_weights(intensity) = fill(1 / size(intensity, 2), size(intensity, 2))

_weighted_gram(intensity, weights) = (intensity .* weights') * transpose(intensity)

# Draw weights for one `Λ`: `(; log_weights, weights)`. Uniform weights never build a
# length-n vector; both fields are `nothing` and every consumer dispatches on the
# weighting instead. `strict = false` lets NaN/`+Inf` propagate during sampling.
_importance(::_UniformContraction, ::CatalogModel, ::NamedTuple, ::Bool) =
    (; log_weights = nothing, weights = nothing)
function _importance(
        reweighting::Reweighting, model::CatalogModel, Λ::NamedTuple, strict::Bool
    )
    target = reweighting.log_prob(model.intrinsic, Λ)
    length(target) == length(model.proposal_log_prob) || throw(
        DimensionMismatch(
            "log_prob returned $(length(target)) values for " *
                "$(length(model.proposal_log_prob)) draws"
        )
    )
    log_weights = target .- model.proposal_log_prob
    strict && _check_log_weights(log_weights)
    # Self-normalized weights `exp(log w) / n`, shared by the spectrum and the second moment.
    return (; log_weights, weights = exp.(log_weights) ./ length(log_weights))
end
_importance(model::CatalogModel, Λ::NamedTuple; strict::Bool = true) =
    _importance(model.weighting, model, Λ, strict)

_relative_ess(::_UniformContraction, _; strict::Bool = true) = 1.0
_relative_ess(::Reweighting, log_weights; strict::Bool = true) =
    relative_ess(log_weights; strict)

function _phinney_kernel_weights(
        model::CatalogModel,
        cosmo::AbstractCosmology,
        rate::AbstractVector{<:Real},
        ratio::AbstractVector{<:Real}
    )
    return model.redshift_weights .* phinney_kernel(
        model.redshift, rate, ratio, cosmo, model.reference_distance
    )
end

function _total_merger_rate(
        model::CatalogModel,
        cosmo::AbstractCosmology,
        rate::AbstractVector{<:Real}
    )
    volume = [4π * comoving_volume_element(cosmo, z) for z in model.redshift]
    differential = @. 1.0e-9 * rate * volume / ((1 + model.redshift) * JULIAN_YEAR_SEC)
    return sum(model.redshift_weights .* differential)
end

_mean_intensity(weighting::_UniformContraction, ::CatalogModel, ::Nothing) =
    weighting.mean_intensity
_mean_intensity(::Reweighting, model::CatalogModel, weights) =
    _contract_intensity(model.intensity, weights)

# Gram matrix `A diag(w) Aᵀ`; precomputed for uniform weights when requested.
_gram(weighting::_UniformContraction{Matrix{Float64}}, ::CatalogModel, ::Nothing) =
    weighting.gram
_gram(::_UniformContraction{Nothing}, model::CatalogModel, ::Nothing) =
    _weighted_gram(model.intensity, _uniform_weights(model.intensity))
_gram(::Reweighting, model::CatalogModel, weights) = _weighted_gram(model.intensity, weights)

function _node_intensity(model::CatalogModel, mean_intensity)
    nfreq, nnode = size(model.interp_index)
    T = promote_type(eltype(mean_intensity), Float64)
    out = Matrix{T}(undef, nfreq, nnode)
    @inbounds for node in 1:nnode
        scale = model.amplitude[node]
        for bin in 1:nfreq
            idx = model.interp_index[bin, node]
            if idx == 0
                out[bin, node] = zero(T)
            else
                f = model.interp_fraction[bin, node]
                val = (1 - f) * mean_intensity[idx] + f * mean_intensity[idx + 1]
                out[bin, node] = scale * val
            end
        end
    end
    return out
end

function _second_moment_weights(
        model::CatalogModel,
        cosmo::AbstractCosmology,
        kernel::AbstractVector{<:Real},
        ratio::AbstractVector{<:Real}
    )
    gw_distance = ratio .* [luminosity_distance(cosmo, z) for z in model.redshift]
    distance_factor = @. (model.reference_distance / gw_distance)^2
    return kernel .* distance_factor
end

# Add an interpolated node Gram, including the node's squared amplitude.
function _add_node_second_moment!(moment, model::CatalogModel, gram, node, weight)
    nfreq = size(model.interp_index, 1)
    coeff = weight * model.amplitude[node]^2
    @inbounds for b2 in 1:nfreq
        j = model.interp_index[b2, node]
        j == 0 && continue
        f2 = model.interp_fraction[b2, node]
        w2_0 = 1 - f2
        w2_1 = f2
        for b1 in 1:b2
            i = model.interp_index[b1, node]
            i == 0 && continue
            f1 = model.interp_fraction[b1, node]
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

function _second_moment_from_weights(model::CatalogModel, cosmo, kernel, ratio, weights)
    gram = _gram(model.weighting, model, weights)
    variance_kernel = _second_moment_weights(model, cosmo, kernel, ratio)
    return _second_moment_from_gram(model, gram, variance_kernel)
end

function _second_moment_from_gram(model::CatalogModel, gram, variance_kernel)
    nfreq, nnode = size(model.interp_index)
    T = promote_type(eltype(gram), eltype(variance_kernel))
    moment = zeros(T, nfreq, nfreq)
    for node in 1:nnode
        _add_node_second_moment!(moment, model, gram, node, variance_kernel[node])
    end
    return INCLINATION_RAW_SECOND_MOMENT .* moment
end

function _kernel_state(model::CatalogModel, Λ::NamedTuple)
    cosmo = _cosmology(model, Λ)
    rate = _merger_rate(model, Λ)
    ratio = propagation_distance_ratio(model.redshift, Λ)
    return cosmo, rate, ratio, _phinney_kernel_weights(model, cosmo, rate, ratio)
end

_spectrum(model::CatalogModel, kernel, weights) =
    INCLINATION_MEAN .* (_node_intensity(model, _mean_intensity(model.weighting, model, weights)) * kernel)

# `Val` dispatch keeps `_catalog_moments` type-stable: the second-moment field is `Nothing` or an
# array, decided at compile time.
_maybe_second_moment(::Val{false}, args...) = nothing
_maybe_second_moment(::Val{true}, args...) = _second_moment_from_weights(args...)

background_moments(model::CatalogModel, Λ::NamedTuple) =
    first(_catalog_moments(model, Λ, Val(true)))

function _catalog_moments(
        model::CatalogModel, Λ::NamedTuple, need_second_moment::Val; strict::Bool = true
    )
    cosmo, rate, ratio, kernel = _kernel_state(model, Λ)
    log_weights, weights = _importance(model, Λ; strict)
    second_moment = _maybe_second_moment(
        need_second_moment, model, cosmo, kernel, ratio, weights
    )
    moments = BackgroundMoments(
        _spectrum(model, kernel, weights), second_moment, _total_merger_rate(model, cosmo, rate)
    )
    return moments, _relative_ess(model.weighting, log_weights; strict)
end

"""Mean spectral density `S_h(f)` in strain² Hz⁻¹."""
function spectral_density(model::CatalogModel, Λ::NamedTuple)
    _, _, _, kernel = _kernel_state(model, Λ)
    return _spectrum(model, kernel, _importance(model, Λ).weights)
end

"""Intensity second moment on the observed grid, per unit time."""
function intensity_second_moment(model::CatalogModel, Λ::NamedTuple)
    cosmo, _, ratio, kernel = _kernel_state(model, Λ)
    weights = _importance(model, Λ).weights
    return _second_moment_from_weights(model, cosmo, kernel, ratio, weights)
end

"""Observer-frame merger rate in events per second."""
function total_merger_rate(model::CatalogModel, Λ::NamedTuple)
    return _total_merger_rate(model, _cosmology(model, Λ), _merger_rate(model, Λ))
end

"""Importance-weight effective sample size as a fraction of the catalog."""
function importance_relative_ess(model::CatalogModel, Λ::NamedTuple)
    return _relative_ess(model.weighting, _importance(model, Λ).log_weights)
end

# Matrix-vector contraction for intensity matrices. A ForwardDiff.Dual overload lives in
# `ext/GWBackgroundForwardDiffExt.jl` so ForwardDiff stays a weak dependency.
function _contract_intensity(A::AbstractMatrix{<:Real}, weights::AbstractVector{<:Real})
    length(weights) == size(A, 2) ||
        throw(DimensionMismatch("weight length must match intensity sample dimension"))
    return A * weights
end

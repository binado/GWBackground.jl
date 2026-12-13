"""Detector response and noise model for pair-major cross-power vectors."""
abstract type AbstractNoiseModel end

"""
    DiagonalNoiseModel(network, frequencies; observation_time, mask = nothing)

Independent detector noise for each detector pair and frequency bin.
Observation time is in Julian years.

The data vector holds the counted `(pair, frequency)` entries in pair-major order.
An entry is counted when its detector noise is finite and `mask` keeps it, so bins
outside a detector's band drop out of the likelihood, as in the Python stack. `mask` is
`nothing`, a `Bool` vector over the frequencies applied to every pair, or a `Bool` matrix
`(npair, nfreq)` in [`detector_pairs`](@ref) order. Build a data vector from a
`(npair, nfreq)` matrix with [`observation_vector`](@ref).
"""
struct DiagonalNoiseModel <: AbstractNoiseModel
    overlap::Matrix{Float64}
    counted::BitMatrix
    index::Vector{Int}
    variance::Diagonal{Float64, Vector{Float64}}
end

_pair_mask(::Nothing, npair, nfreq) = trues(npair, nfreq)
function _pair_mask(mask::AbstractVector{Bool}, npair, nfreq)
    length(mask) == nfreq ||
        throw(DimensionMismatch("a mask vector must have one entry per frequency"))
    return trues(npair, nfreq) .& transpose(mask)
end
function _pair_mask(mask::AbstractMatrix{Bool}, npair, nfreq)
    size(mask) == (npair, nfreq) ||
        throw(DimensionMismatch("a mask matrix must be (npair, nfreq) = ($npair, $nfreq)"))
    return BitMatrix(mask)
end

function DiagonalNoiseModel(network::Network, frequencies; observation_time::Real, mask = nothing)
    observation_time > 0 || throw(ArgumentError("observation_time must be positive"))
    pair_list = detector_pairs(network)
    isempty(pair_list) &&
        throw(ArgumentError("likelihood requires at least two detectors"))
    frequencies = Float64.(collect(frequencies))
    npair = length(pair_list)
    nfreq = length(frequencies)
    overlap = Matrix{Float64}(undef, npair, nfreq)
    for (index, (first, second)) in enumerate(pair_list)
        overlap[index, :] = overlap_reduction_function(
            network[first].detector, network[second].detector, frequencies
        )
    end
    sigma = pair_cross_power_std(network, frequencies; observation_time)
    any(isnan, sigma) && throw(
        ArgumentError(
            "pair noise standard deviations must not be NaN; check the detector PSDs over " *
                "the frequency grid"
        )
    )
    counted = isfinite.(sigma) .& _pair_mask(mask, npair, nfreq)
    any(counted) || throw(ArgumentError("no pair has a finite noise level in the analysis band"))
    all(>(0), sigma[counted]) ||
        throw(ArgumentError("pair noise standard deviations must be positive"))
    # Pair-major position of each counted entry in the flattened (npair, nfreq) matrix.
    index = findall(vec(permutedims(counted)))
    variance = Diagonal(vec(permutedims(sigma))[index] .^ 2)
    return DiagonalNoiseModel(overlap, counted, index, variance)
end

"""
    observation_vector(obs, data) -> Vector{Float64}

Counted entries of a `(npair, nfreq)` matrix of pair cross powers, in the pair-major
order of the data vector of `obs`.
"""
function observation_vector(obs::DiagonalNoiseModel, data::AbstractMatrix{<:Real})
    size(data) == size(obs.counted) ||
        throw(DimensionMismatch("data must be (npair, nfreq) = $(size(obs.counted))"))
    return Float64.(vec(permutedims(data))[obs.index])
end

"""
    analysis_mask(obs) -> BitMatrix

The `(npair, nfreq)` matrix of entries counted in the data vector of `obs`.
"""
analysis_mask(obs::DiagonalNoiseModel) = copy(obs.counted)

"""
    DenseNoiseModel(network, frequencies, sky; observation_time, mask = nothing)

Detector noise and finite-catalog covariance for isotropically oriented quadrupoles.
The connected overlap is `Γᴵᴵ + (Γᵠᵠ + Γᵁᵁ)/71 + (69/71)Γⱽⱽ`.
`mask` selects the counted entries as for [`DiagonalNoiseModel`](@ref).
Observation time is in Julian years.
"""
struct DenseNoiseModel <: AbstractNoiseModel
    detector::DiagonalNoiseModel
    duration::Float64
    overlaps::@NamedTuple{
        connected::Array{Float64, 4}, intensity::Array{Float64, 4},
        linear::Array{Float64, 4}, circular::Array{Float64, 4},
    }
    function DenseNoiseModel(
            network::Network, frequencies, sky::SkySample; observation_time::Real, mask = nothing
        )
        detector = DiagonalNoiseModel(network, frequencies; observation_time, mask)
        stokes = stokes_overlap_reduction_functions(network, frequencies, sky)
        # Reuse the four sky integrals for the three physical terms and their sum.
        # The sum is independent of the population and is all the score needs.
        intensity, linear, connected, circular = stokes.II, stokes.QQ, stokes.UU, stokes.VV
        @. linear = (linear + connected) / 71
        @. circular *= 69 / 71
        @. connected = intensity + linear + circular
        return new(detector, year_to_second(observation_time), (; connected, intensity, linear, circular))
    end
end

observation_vector(obs::DenseNoiseModel, data::AbstractMatrix{<:Real}) =
    observation_vector(obs.detector, data)
analysis_mask(obs::DenseNoiseModel) = analysis_mask(obs.detector)

# Keep ESS separate from the physical moments while sharing the catalog integration.
_evaluate(model::AbstractBackgroundModel, Λ, ::DiagonalNoiseModel; strict = true) =
    (background_moments(model, Λ), nothing)
_evaluate(model::CatalogModel, Λ, ::DiagonalNoiseModel; strict = true) =
    GWBackground._catalog_moments(model, Λ, Val(false); strict)
_evaluate(model::CatalogModel, Λ, ::DenseNoiseModel; strict = true) =
    GWBackground._catalog_moments(model, Λ, Val(true); strict)

"""Evaluate only the moments needed by the observation, skipping the second moment for diagonal noise."""
GWBackground.background_moments(model::AbstractBackgroundModel, Λ::NamedTuple, obs::AbstractNoiseModel) =
    first(_evaluate(model, Λ, obs))

"""Expected cross powers `γ_ab(f) S_h(f)` ordered by detector pair, then frequency."""
function mean_cross_power(obs::DiagonalNoiseModel, m::BackgroundMoments)
    length(m.spectral_density) == size(obs.overlap, 2) ||
        throw(DimensionMismatch("spectral density must match the observation frequency grid"))
    return vec(transpose(obs.overlap) .* m.spectral_density)[obs.index]
end
mean_cross_power(obs::DenseNoiseModel, m::BackgroundMoments) = mean_cross_power(obs.detector, m)

"""Covariance of the pair-major data vector, assembled without allocating each component."""
covariance(obs::DiagonalNoiseModel, ::BackgroundMoments) = obs.variance

function _catalog_covariance(obs::DenseNoiseModel, moment::AbstractMatrix, overlap)
    scale = NORMALIZED_ORF_SCALE^2 / obs.duration
    npair, nfreq = size(obs.detector.overlap)
    size(moment) == (nfreq, nfreq) ||
        throw(DimensionMismatch("intensity second moment must match the frequency grid"))
    T = promote_type(Float64, eltype(moment))
    index = obs.detector.index
    n = length(index)
    cov = Matrix{T}(undef, n, n)
    @inbounds for (column, flat_column) in enumerate(index)
        other, other_bin = fldmod1(flat_column, nfreq)
        for (row, flat_row) in enumerate(index)
            pair, bin = fldmod1(flat_row, nfreq)
            cov[row, column] = scale * overlap[pair, bin, other, other_bin] * moment[bin, other_bin]
        end
    end
    return cov
end

function covariance(obs::DenseNoiseModel, m::BackgroundMoments)
    cov = _catalog_covariance(obs, m.intensity_second_moment, obs.overlaps.connected)
    cov[diagind(cov)] .+= obs.detector.variance.diag
    return Symmetric(cov)
end

"""
    covariance_components(obs, m)

Named covariance matrices in pair-major order. Their sum equals `covariance(obs, m)`.
For dense observations the Stokes-I contribution splits into Poisson count
fluctuations and the remaining intensity covariance. Diagonal observations
supply only `detector`.
"""
covariance_components(obs::DiagonalNoiseModel, m::BackgroundMoments) = (; detector = covariance(obs, m))

function covariance_components(obs::DenseNoiseModel, m::BackgroundMoments)
    overlaps = obs.overlaps
    μ = mean_cross_power(obs, m)
    expected_count = m.total_merger_rate * obs.duration
    count = μ * transpose(μ)
    iszero(expected_count) || (count ./= expected_count)
    term(overlap) = _catalog_covariance(obs, m.intensity_second_moment, overlap)
    intensity = term(overlaps.intensity)
    intensity .-= count
    return (;
        detector = obs.detector.variance, count, intensity,
        linear = term(overlaps.linear), circular = term(overlaps.circular),
    )
end

"""
    distribution(obs, m) -> MvNormal

Sampling distribution of pair cross powers. Convert a data matrix indexed by
`[pair, frequency]` with `vec(permutedims(data))` before calling `logpdf`.
"""
distribution(obs::AbstractNoiseModel, m::BackgroundMoments) =
    MvNormal(mean_cross_power(obs, m), covariance(obs, m))

"""Inverse-variance weights for an overall amplitude under detector noise alone."""
function amplitude_weights(obs::DiagonalNoiseModel, m::BackgroundMoments)
    μ = mean_cross_power(obs, m)
    projected = obs.variance \ μ
    return projected ./ dot(projected, μ)
end

"""`w · observed` for one flattened realization."""
function amplitude_estimate(weights::AbstractVector{<:Real}, observed::AbstractVector{<:Real})
    return dot(weights, observed)
end

"""`wᵀ Σ w`."""
function amplitude_variance(weights::AbstractVector{<:Real}, covariance::AbstractMatrix{<:Real})
    return dot(weights, covariance * weights)
end

"""Detector response and noise model for pair-major cross-power vectors."""
abstract type AbstractNoiseModel end

"""
    DiagonalNoiseModel(network, frequencies; observation_time)

Independent detector noise for each detector pair and frequency bin.
Observation time is in Julian years.
"""
struct DiagonalNoiseModel <: AbstractNoiseModel
    overlap::Matrix{Float64}
    variance::Diagonal{Float64, Vector{Float64}}
end

function DiagonalNoiseModel(network::Network, frequencies; observation_time::Real)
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
    all(isfinite, sigma) && all(>(0), sigma) || throw(
        ArgumentError(
            "pair noise standard deviations must be finite and positive; check the detector " *
                "PSDs over the frequency grid"
        )
    )
    return DiagonalNoiseModel(overlap, Diagonal(vec(permutedims(sigma)) .^ 2))
end

"""
    DenseNoiseModel(network, frequencies, sky; observation_time)

Detector noise and finite-catalog covariance for isotropically oriented quadrupoles.
The connected overlap is `Γᴵᴵ + (Γᵠᵠ + Γᵁᵁ)/71 + (69/71)Γⱽⱽ`.
Observation time is in Julian years.
"""
struct DenseNoiseModel <: AbstractNoiseModel
    detector::DiagonalNoiseModel
    duration::Float64
    overlaps::@NamedTuple{
        connected::Array{Float64, 4}, intensity::Array{Float64, 4},
        linear::Array{Float64, 4}, circular::Array{Float64, 4},
    }
    function DenseNoiseModel(network::Network, frequencies, sky::SkySample; observation_time::Real)
        detector = DiagonalNoiseModel(network, frequencies; observation_time)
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
    return vec(transpose(obs.overlap) .* m.spectral_density)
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
    cov = Matrix{T}(undef, npair * nfreq, npair * nfreq)
    @inbounds for other in 1:npair, other_bin in 1:nfreq, pair in 1:npair, bin in 1:nfreq
        column = (other - 1) * nfreq + other_bin
        row = (pair - 1) * nfreq + bin
        cov[row, column] = scale * overlap[pair, bin, other, other_bin] * moment[bin, other_bin]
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

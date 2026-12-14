"""Detector response and noise model for pair-major cross-power vectors."""
abstract type AbstractNoiseModel end

"""
    DetectorNoise(network, frequencies; observation_time, mask = nothing)

Independent detector noise for each detector pair and frequency bin.
Observation time is in Julian years.

The data vector holds the counted `(pair, frequency)` entries in pair-major order.
An entry is counted when its detector noise is finite and `mask` keeps it, so bins
outside a detector's band drop out of the likelihood, as in the Python stack. `mask` is
`nothing`, a `Bool` vector over the frequencies applied to every pair, or a `Bool` matrix
`(npair, nfreq)` in [`detector_pairs`](@ref) order. Build a data vector from a
`(npair, nfreq)` matrix with [`observation_vector`](@ref).
"""
struct DetectorNoise <: AbstractNoiseModel
    frequencies::Vector{Float64}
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

function DetectorNoise(network::Network, frequencies; observation_time::Real, mask = nothing)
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
    sigma = cross_correlation_standard_deviation(network, frequencies; observation_time)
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
    return DetectorNoise(frequencies, overlap, counted, index, variance)
end

"""
    observation_vector(obs, data) -> Vector{Float64}

Counted entries of a `(npair, nfreq)` matrix of pair cross powers, in the pair-major
order of the data vector of `obs`.
"""
function observation_vector(obs::DetectorNoise, data::AbstractMatrix{<:Real})
    size(data) == size(obs.counted) ||
        throw(DimensionMismatch("data must be (npair, nfreq) = $(size(obs.counted))"))
    return Float64.(vec(permutedims(data))[obs.index])
end

"""
    analysis_mask(obs) -> BitMatrix

The `(npair, nfreq)` matrix of entries counted in the data vector of `obs`.
"""
analysis_mask(obs::DetectorNoise) = copy(obs.counted)

"""Preparation strategies for catalog shot noise in a detector-pair observation."""
module ShotNoise

    using ..GWBackground: CompactBinaryBackground

    """Evaluate the full population-dependent shot covariance at every proposal."""
    struct Full end

    """
        Fixed(model, fiducials)

    Evaluate and factorize the detector-plus-shot covariance at `fiducials`.
    The mean continues to vary with the population.
    """
    struct Fixed{M <: CompactBinaryBackground, P <: NamedTuple}
        model::M
        fiducials::P
    end

    """
        Projected(model, fiducials; rank = 40)

    Project the population-dependent covariance onto the leading `rank` modes of
    the detector-whitened shot covariance at `fiducials`. Use the same uniformly
    weighted catalog model and observed frequency grid throughout inference.
    """
    struct Projected{M <: CompactBinaryBackground, P <: NamedTuple}
        model::M
        fiducials::P
        rank::Int
    end

    function Projected(model, fiducials; rank = 40)
        rank isa Integer || throw(ArgumentError("projection rank must be an integer"))
        return Projected(model, fiducials, Int(rank))
    end

end

"""Observation duration in seconds and Stokes overlaps for population-dependent shot noise."""
struct PopulationDependentShotNoise
    duration::Float64
    overlaps::@NamedTuple{
        connected::Array{Float64, 4}, intensity::Array{Float64, 4},
        linear::Array{Float64, 4}, circular::Array{Float64, 4},
    }
end

"""Fiducial detector-plus-shot covariance and its cached Cholesky factor."""
struct FixedShotNoise{T <: Real, P <: PDMat{T}}
    covariance::P
    shot_diagonal::Vector{T}
end

struct ProjectedShotNoise{M <: CompactBinaryBackground}
    model::M
    basis::Matrix{Float64}
    nodes::Matrix{Float64}
    mean_nodes::Matrix{Float64}
    detector_std::Vector{Float64}
    detector_logdet::Float64
end

"""
    DetectorAndShotNoise(network, frequencies, sky; observation_time, mask = nothing,
        shot_noise = ShotNoise.Full())

Detector noise and finite-catalog covariance for isotropically oriented quadrupoles.
The connected overlap is `Γᴵᴵ + (Γᵠᵠ + Γᵁᵁ)/71 + (69/71)Γⱽⱽ`.
`shot_noise` selects full, fixed, or projected shot covariance.
`mask` selects the counted entries as for [`DetectorNoise`](@ref).
Observation time is in Julian years.
"""
struct DetectorAndShotNoise{S <: Union{PopulationDependentShotNoise, FixedShotNoise, ProjectedShotNoise}} <: AbstractNoiseModel
    detector::DetectorNoise
    shot::S
end

function DetectorAndShotNoise(
        network::Network, frequencies, sky::SkySample;
        observation_time::Real, mask = nothing, shot_noise = ShotNoise.Full()
    )
    frequencies = Float64.(collect(frequencies))
    detector = DetectorNoise(network, frequencies; observation_time, mask)
    return _prepare_shot_noise(shot_noise, detector, network, frequencies, sky, observation_time)
end

function _prepare_shot_noise(::ShotNoise.Full, detector, network, frequencies, sky, observation_time)
    stokes = stokes_overlap_reduction_functions(network, frequencies, sky)
    # Reuse the four sky integrals for the three physical terms and their sum.
    intensity, linear, connected, circular = stokes.II, stokes.QQ, stokes.UU, stokes.VV
    @. linear = (linear + connected) / 71
    @. circular *= 69 / 71
    @. connected = intensity + linear + circular
    shot = PopulationDependentShotNoise(year_to_second(observation_time), (; connected, intensity, linear, circular))
    return DetectorAndShotNoise(detector, shot)
end

function _prepare_shot_noise(strategy::ShotNoise.Fixed, detector, network, frequencies, sky, observation_time)
    full = _prepare_shot_noise(ShotNoise.Full(), detector, network, frequencies, sky, observation_time)
    return fix_shot_noise(full, strategy.model, strategy.fiducials)
end

observation_vector(obs::DetectorAndShotNoise, data::AbstractMatrix{<:Real}) =
    observation_vector(obs.detector, data)
analysis_mask(obs::DetectorAndShotNoise) = analysis_mask(obs.detector)

# Keep ESS separate from the physical moments while sharing the catalog integration.
_evaluate(bg::AbstractBackground, Λ, obs::DetectorNoise; strict = true) =
    (background_moments(bg, obs.frequencies, Λ), nothing)
_evaluate(bg::CompactBinaryBackground, Λ, obs::DetectorNoise; strict = true) =
    _catalog_moments(_prepare_background(bg, obs.frequencies), Λ, Val(false); strict)
_evaluate(bg::CompactBinaryBackground, Λ, obs::DetectorAndShotNoise{PopulationDependentShotNoise}; strict = true) =
    _catalog_moments(_prepare_background(bg, obs.detector.frequencies; need_gram = Val(true)), Λ, Val(true); strict)
_evaluate(bg::AbstractBackground, Λ, obs::DetectorAndShotNoise{<:FixedShotNoise}; strict = true) =
    _evaluate(bg, Λ, obs.detector; strict)

"""Evaluate only the moments needed by the observation, using reduced shot covariance for projected noise."""
background_moments(bg::AbstractBackground, Λ::NamedTuple, obs::AbstractNoiseModel) =
    first(_evaluate(bg, Λ, obs))

_finite_moments(m::BackgroundMoments) = all(isfinite, m.spectral_density) &&
    (isnothing(m.intensity_second_moment) || all(isfinite, m.intensity_second_moment))

"""Expected cross powers `γ_ab(f) S_h(f)` ordered by detector pair, then frequency."""
mean_cross_power(obs::DetectorNoise, m::BackgroundMoments) = _mean_cross_power(obs, m.spectral_density)
mean_cross_power(obs::DetectorAndShotNoise, m::BackgroundMoments) = mean_cross_power(obs.detector, m)

function _mean_cross_power(obs::DetectorNoise, spectrum)
    length(spectrum) == size(obs.overlap, 2) ||
        throw(DimensionMismatch("spectral density must match the observation frequency grid"))
    return vec(transpose(obs.overlap) .* spectrum)[obs.index]
end

"""Covariance of the pair-major data vector, assembled without allocating each component."""
covariance(obs::DetectorNoise, ::BackgroundMoments) = obs.variance

function _catalog_covariance(obs::DetectorAndShotNoise{PopulationDependentShotNoise}, moment::AbstractMatrix, overlap)
    nfreq = size(obs.detector.overlap, 2)
    size(moment) == (nfreq, nfreq) ||
        throw(DimensionMismatch("intensity second moment must match the frequency grid"))
    T = promote_type(Float64, eltype(moment))
    index = obs.detector.index
    n = length(index)
    cov = Matrix{T}(undef, n, n)
    return _catalog_covariance!(cov, obs, moment, overlap)
end

function _catalog_covariance!(cov, obs, moment, overlap)
    scale = NORMALIZED_ORF_SCALE^2 / obs.shot.duration
    nfreq = size(obs.detector.overlap, 2)
    index = obs.detector.index
    @inbounds for (column, flat_column) in enumerate(index)
        other, other_bin = fldmod1(flat_column, nfreq)
        for (row, flat_row) in enumerate(index)
            pair, bin = fldmod1(flat_row, nfreq)
            cov[row, column] = scale * overlap[pair, bin, other, other_bin] * moment[bin, other_bin]
        end
    end
    return cov
end

function _add_detector_noise!(cov, detector)
    cov[diagind(cov)] .+= detector.variance.diag
    return Symmetric(cov)
end

function covariance(obs::DetectorAndShotNoise{PopulationDependentShotNoise}, m::BackgroundMoments)
    cov = _catalog_covariance(obs, m.intensity_second_moment, obs.shot.overlaps.connected)
    return _add_detector_noise!(cov, obs.detector)
end

covariance(obs::DetectorAndShotNoise{<:FixedShotNoise}, ::BackgroundMoments) = obs.shot.covariance

"""
    fix_shot_noise(obs, model, Λ₀)

Return a new detector-and-shot-noise model with its total covariance evaluated and
factorized at the reference population `Λ₀`. The detector and analysis mask are
shared with `obs`. The returned model only needs the spectral density to construct
the likelihood, and catalog evaluations still compute the merger rate and importance ESS.
"""
function fix_shot_noise(
        obs::DetectorAndShotNoise{PopulationDependentShotNoise}, bg::CompactBinaryBackground, Λ₀::NamedTuple
    )
    m = background_moments(bg, Λ₀, obs)
    shot_cov = _catalog_covariance(obs, m.intensity_second_moment, obs.shot.overlaps.connected)
    # Save the shot diagonal before adding detector noise to preserve small shot terms.
    shot_diagonal = diag(shot_cov)
    Σ = PDMat(_add_detector_noise!(shot_cov, obs.detector))
    return DetectorAndShotNoise(obs.detector, FixedShotNoise(Σ, shot_diagonal))
end

"""
    covariance_components(obs, m)

Named covariance matrices in pair-major order. Their sum equals `covariance(obs, m)`.
For population-dependent shot noise the Stokes-I contribution splits into Poisson
count fluctuations and the remaining intensity covariance. For fixed shot noise,
`shot` is the total connected covariance at the reference population. Detector
noise alone supplies only `detector`.
"""
covariance_components(obs::DetectorNoise, m::BackgroundMoments) = (; detector = covariance(obs, m))

function covariance_components(obs::DetectorAndShotNoise{PopulationDependentShotNoise}, m::BackgroundMoments)
    overlaps = obs.shot.overlaps
    μ = mean_cross_power(obs, m)
    expected_count = m.total_merger_rate * obs.shot.duration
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

function covariance_components(obs::DetectorAndShotNoise{<:FixedShotNoise}, m::BackgroundMoments)
    shot = Matrix(covariance(obs, m))
    shot[diagind(shot)] = obs.shot.shot_diagonal
    return (; detector = obs.detector.variance, shot = Symmetric(shot))
end

"""
    distribution(obs, m)

Multivariate Gaussian distribution of pair cross powers. Convert a data matrix indexed by
`[pair, frequency]` with [`observation_vector`](@ref) before calling `logpdf`.
For projected shot noise, `logpdf` and `rand` work in the reduced representation.
Call `cov(distribution(obs, m))` or [`covariance(obs, m)`](@ref) to reconstruct its
dense covariance for diagnostics.
"""
distribution(obs::AbstractNoiseModel, m::BackgroundMoments) =
    MvNormal(mean_cross_power(obs, m), covariance(obs, m))

function distribution(obs::DetectorAndShotNoise{<:FixedShotNoise}, m::BackgroundMoments)
    Σ = covariance(obs, m)
    μ = mean_cross_power(obs, m)
    T = promote_type(eltype(μ), eltype(Σ))
    # The default mixed-type MvNormal constructor promotes the entire covariance.
    # The triangular solve can use a floating-point factor with a dual residual.
    return MvNormal{T, typeof(Σ), typeof(μ)}(μ, Σ)
end

"""Inverse-variance weights for an overall amplitude under detector noise alone."""
function amplitude_weights(obs::DetectorNoise, m::BackgroundMoments)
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

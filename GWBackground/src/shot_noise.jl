"""Preparation strategies for catalog shot noise in a Gaussian family from [`distribution`](@ref GWBackground.distribution)."""
module ShotNoise

"""Ignore catalog shot noise; include detector noise only."""
    struct None end

"""Evaluate the full population-dependent shot covariance at every proposal."""
    struct Full end

"""
        Fixed(Λ₀::NamedTuple)

    Evaluate and factorize the detector-plus-shot covariance at `Λ₀`.
    The mean continues to vary with the population.
    """
    struct Fixed{P <: NamedTuple}
    fiducials::P
end

"""
        Projected(Λ₀::NamedTuple; rank = 40)

    Project the population-dependent covariance onto the leading `rank` modes of
    the detector-whitened shot covariance at `Λ₀`. Requires a uniformly weighted
    `CompactBinaryBackground` and `1 <= rank <= N`.
    """
    struct Projected{P <: NamedTuple}
    fiducials::P
    rank::Int
end

function Projected(fiducials::NamedTuple; rank = 40)
    rank isa Integer || throw(ArgumentError("projection rank must be an integer"))
    return Projected(fiducials, Int(rank))
end

end

struct _NoShotNoise end

struct _FullShotNoise
    duration::Float64
    connected::Array{Float64, 4}
end

struct _FixedShotNoise{T <: Real, P <: PDMat{T}}
    covariance::P
    shot_diagonal::Vector{T}
end

struct _ProjectedShotNoise
    basis::Matrix{Float64}
    nodes::Matrix{Float64}
    mean_nodes::Matrix{Float64}
    detector_std::Vector{Float64}
    detector_logdet::Float64
end

_validate_shot_noise(::ShotNoise.None, ::AbstractBackground, ::Any, ::Int) = nothing

function _validate_shot_noise(
    strategy::Union{ShotNoise.Full, ShotNoise.Fixed, ShotNoise.Projected},
    background::AbstractBackground,
    sky,
    n::Int,
)
    sky isa SkySample || throw(ArgumentError("shot noise requires a SkySample via `sky`"))
    background isa CompactBinaryBackground ||
        throw(ArgumentError(
            "shot noise requires a background supporting intensity_second_moment (CompactBinaryBackground)",
        ))
    if strategy isa ShotNoise.Projected
        background.weighting isa _UniformContraction ||
            throw(ArgumentError(
                "ShotNoise.Projected requires a CompactBinaryBackground with UniformWeights()",
            ))
        r = strategy.rank
        1 <= r <= n ||
            throw(ArgumentError("projection rank must be between 1 and $n, got $r"))
    end
    return nothing
end

function _connected_stokes_overlap(network, frequencies, sky)
    stokes = stokes_overlap_reduction_functions(network, frequencies, sky)
    connected = stokes.II
    @. connected = connected + (stokes.QQ + stokes.UU) / 71 + (69 / 71) * stokes.VV
    return connected
end

function _catalog_covariance!(cov, index, nfreq, duration, overlap, moment)
    scale = NORMALIZED_ORF_SCALE^2 / duration
    @inbounds for (column, flat_column) in enumerate(index)
        other, other_bin = fldmod1(flat_column, nfreq)
        for (row, flat_row) in enumerate(index)
            pair, bin = fldmod1(flat_row, nfreq)
            cov[row, column] = scale *
                overlap[pair, bin, other, other_bin] *
                moment[bin, other_bin]
        end
    end
    return cov
end

function _catalog_covariance(index, nfreq, duration, overlap, moment::AbstractMatrix)
    size(moment) == (nfreq, nfreq) ||
        throw(DimensionMismatch("intensity second moment must match the frequency grid"))
    T = promote_type(Float64, eltype(moment))
    n = length(index)
    cov = Matrix{T}(undef, n, n)
    return _catalog_covariance!(cov, index, nfreq, duration, overlap, moment)
end

_prepare_shot_noise(::ShotNoise.None, prepared, observation) = _NoShotNoise()

function _prepare_shot_noise(::ShotNoise.Full, prepared, observation)
    (; network, frequencies, sky, duration) = observation
    return _FullShotNoise(duration, _connected_stokes_overlap(network, frequencies, sky))
end

function _prepare_shot_noise(strategy::ShotNoise.Fixed, prepared, observation)
    (; network, frequencies, sky, duration, index, variance) = observation
    overlap = _connected_stokes_overlap(network, frequencies, sky)
    moment = intensity_second_moment(prepared, strategy.fiducials)
    shot_cov = _catalog_covariance(index, length(frequencies), duration, overlap, moment)
    shot_diagonal = diag(shot_cov)
    shot_cov[diagind(shot_cov)] .+= variance.diag
    Σ = PDMat(Symmetric(shot_cov))
    return _FixedShotNoise(Σ, shot_diagonal)
end

function _prepare_shot_noise(strategy::ShotNoise.Projected, prepared, observation)
    (; network, frequencies, sky, duration, index, variance) = observation
    background = prepared.background
    n = length(index)
    r = strategy.rank
    nfreq = length(frequencies)
    overlap = _connected_stokes_overlap(network, frequencies, sky)
    std = sqrt.(variance.diag)
    whitening = inv.(std)

    gram = _gram(prepared, nothing)
    cosmo, _, ratio, kernel = _kernel_state(background, strategy.fiducials)
    distances = _redshift_distances(cosmo, background.redshift)
    weights = _second_moment_weights(
        background,
        distances.luminosity_distance,
        kernel,
        ratio,
    )
    moment = _second_moment_from_gram(prepared, gram, weights)
    scratch = _catalog_covariance(index, nfreq, duration, overlap, moment)
    scratch .*= whitening .* transpose(whitening)
    all(isfinite, scratch) ||
        throw(ArgumentError("fiducial whitened shot covariance must be finite"))
    modes = eigen!(Symmetric(scratch), (n - r + 1):n)
    basis = reverse(modes.vectors; dims = 2)

    nodes = Matrix{Float64}(undef, r^2, length(weights))
    applied = similar(basis)
    for node in eachindex(weights)
        fill!(moment, 0)
        _add_node_second_moment!(
            moment,
            prepared,
            gram,
            node,
            INCLINATION_RAW_SECOND_MOMENT,
        )
        _catalog_covariance!(scratch, index, nfreq, duration, overlap, moment)
        scratch .*= whitening .* transpose(whitening)
        mul!(applied, scratch, basis)
        mul!(reshape(view(nodes, :, node), r, r), transpose(basis), applied)
    end

    return _ProjectedShotNoise(
        basis,
        nodes,
        _mean_spectrum_nodes(prepared),
        std,
        sum(log, variance.diag),
    )
end

"""
    shot_noise_components(estimator, background, Λ::NamedTuple; sky, mask = nothing)
        -> (; count, intensity, linear, circular)

Physical split of the `ShotNoise.Full()` shot covariance of `distribution(estimator,
background; mask, shot_noise = ShotNoise.Full(), sky)` at `Λ`, as `N × N` matrices over the
same counted pair-major entries. The four terms sum to the shot component of
[`covariance_components`](@ref):

- `count`: the Poisson fluctuation of the number of mergers, ``\\mu\\mu^T / (\\mathcal{R} T)``
  for the mean ``\\mu`` and the total merger rate ``\\mathcal{R}`` ([`total_merger_rate`](@ref)),
- `intensity`: the ``II`` contribution less `count`, the spread of source intensities,
- `linear`: the ``(QQ + UU)/71`` contribution,
- `circular`: the ``(69/71)\\,VV`` contribution.

Every matrix is zero when the merger rate is zero. The diagnostic is computed on demand
and does not add work to regular families or likelihood evaluations. `background` must be
a [`CompactBinaryBackground`](@ref) and `sky` a [`SkySample`](@ref).
"""
function shot_noise_components(
    e::CrossCorrelationEstimator,
    background::CompactBinaryBackground,
    Λ::NamedTuple;
    sky,
    mask = nothing,
)
    prepared, observation = _prepare_observation(
        e,
        background;
        mask,
        shot_noise = ShotNoise.Full(),
        sky,
    )
    (; index, duration, frequencies, overlap) = observation
    moments = first(_catalog_moments(prepared, Λ, Val(true)))
    rate = moments.total_merger_rate
    moment = moments.intensity_second_moment
    n = length(index)
    if iszero(rate)
        zeros_like() = Symmetric(zeros(n, n))
        return (;
            count = zeros_like(),
            intensity = zeros_like(),
            linear = zeros_like(),
            circular = zeros_like(),
        )
    end
    nfreq = length(frequencies)
    stokes = stokes_overlap_reduction_functions(e.network, frequencies, sky)
    weighted(term) = Symmetric(_catalog_covariance(index, nfreq, duration, term, moment))
    μ = _mean_cross_power(index, overlap, moments.spectral_density)
    count = Symmetric(μ * transpose(μ) ./ (rate * duration))
    intensity = Symmetric(weighted(stokes.II) - count)
    linear = weighted((stokes.QQ .+ stokes.UU) ./ 71)
    circular = weighted((69 / 71) .* stokes.VV)
    return (; count, intensity, linear, circular)
end

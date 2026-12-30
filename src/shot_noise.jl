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
    the detector-whitened shot covariance at `Λ₀`. Requires the `MonteCarlo`
    algorithm and `1 <= rank <= N`.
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

function _connected_stokes_overlap(network, frequencies, inclination_model)
    (; linear_weight, circular_weight) = inclination_moments(inclination_model)
    stokes = orf(Stokes(), network, frequencies)
    return @. stokes.II + linear_weight * stokes.linear + circular_weight * stokes.VV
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

# `moments()` builds the `BackgroundMoments` of the family for the strategies that need it.
_prepare_shot_noise(::ShotNoise.None, moments, algorithm, observation) = _NoShotNoise()

function _prepare_shot_noise(::ShotNoise.Full, moments, algorithm, observation)
    (; network, frequencies, duration) = observation
    return _FullShotNoise(
        duration,
        _connected_stokes_overlap(network, frequencies, inclination(algorithm)),
    )
end

function _prepare_shot_noise(strategy::ShotNoise.Fixed, moments, algorithm, observation)
    (; network, frequencies, duration, index, variance) = observation
    moment = moments()(strategy.fiducials).intensity_second_moment_rate
    overlap = _connected_stokes_overlap(network, frequencies, inclination(algorithm))
    shot_cov = _catalog_covariance(index, length(frequencies), duration, overlap, moment)
    shot_diagonal = diag(shot_cov)
    shot_cov[diagind(shot_cov)] .+= variance.diag
    Σ = PDMat(Symmetric(shot_cov))
    return _FixedShotNoise(Σ, shot_diagonal)
end

_prepare_shot_noise(::ShotNoise.Projected, moments, algorithm, observation) = throw(
    ArgumentError(
        "ShotNoise.Projected requires MonteCarlo, got $(nameof(typeof(algorithm)))",
    ),
)

function _prepare_shot_noise(
    strategy::ShotNoise.Projected,
    moments,
    algorithm::MonteCarlo,
    observation,
)
    (; network, frequencies, duration, index, variance) = observation
    n = length(index)
    r = strategy.rank
    1 <= r <= n || throw(ArgumentError("projection rank must be between 1 and $n, got $r"))
    nfreq = length(frequencies)
    overlap = _connected_stokes_overlap(network, frequencies, inclination(algorithm))
    std = sqrt.(variance.diag)
    whitening = inv.(std)

    (; prepared, gram) = moments().solver
    state = _redshift_integrand(prepared, strategy.fiducials)
    weights = _second_moment_weights(prepared, state, _distance_solution(prepared, state))
    moment = _second_moment(prepared, gram, weights)
    scratch = _catalog_covariance(index, nfreq, duration, overlap, moment)
    scratch .*= whitening .* transpose(whitening)
    all(isfinite, scratch) ||
        throw(ArgumentError("fiducial whitened shot covariance must be finite"))
    modes = eigen!(Symmetric(scratch), (n - r + 1):n)
    basis = reverse(modes.vectors; dims = 2)

    nodes = Matrix{Float64}(undef, r^2, length(weights))
    applied = similar(basis)
    (; mean_square) = _inclination_moments(prepared)
    for node in eachindex(weights)
        fill!(moment, 0)
        _add_node_second_moment!(moment, prepared, gram, node, mean_square)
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
    shot_noise_components(estimator, merger_rate, algorithm, Λ::NamedTuple;
        intrinsic = nothing, cosmology = FlatLCDM, distance_ratio = Returns(1.0),
        mask = nothing)
        -> (; count, intensity, linear, circular)

Physical split of the `ShotNoise.Full()` shot covariance of `distribution(estimator,
merger_rate, algorithm; intrinsic, cosmology, distance_ratio, mask,
shot_noise = ShotNoise.Full())` at `Λ`,
as `N × N` matrices over the same counted pair-major entries. The four terms sum to the
shot component of [`covariance_components`](@ref):

- `count`: the Poisson fluctuation of the number of mergers, ``\\mu\\mu^T / (\\mathcal{R} T)``
  for the mean ``\\mu`` and the total merger rate ``\\mathcal{R}``,
- `intensity`: the ``II`` contribution less `count`, the spread of source intensities,
- `linear`: the ``QQ + UU`` contribution, times `linear_weight`,
- `circular`: the ``VV`` contribution, times `circular_weight`.

The weights are the [`inclination_moments`](@ref) of `inclination(algorithm)`, ``1/71`` and
``69/71`` for [`QuadrupolarInclination`](@ref).

Every matrix is zero when the merger rate is zero. The diagnostic is computed on demand
and does not add work to regular families or likelihood evaluations. `algorithm` must
support [`BackgroundMoments`](@ref) and have an [`inclination`](@ref) method.
"""
function shot_noise_components(
    e::CrossCorrelationEstimator,
    merger_rate,
    algorithm,
    Λ::NamedTuple;
    intrinsic = nothing,
    cosmology = FlatLCDM,
    distance_ratio = Returns(1.0),
    mask = nothing,
)
    (; index, duration, frequencies, overlap) = _prepare_observation(e; mask)
    background = BackgroundMoments(
        merger_rate,
        frequencies,
        algorithm;
        intrinsic,
        cosmology,
        distance_ratio,
    )
    moments = background(Λ)
    rate = moments.observer_merger_rate
    moment = moments.intensity_second_moment_rate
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
    (; linear_weight, circular_weight) = inclination_moments(inclination(algorithm))
    stokes = orf(Stokes(), e.network, frequencies)
    weighted(term) = Symmetric(_catalog_covariance(index, nfreq, duration, term, moment))
    μ = _mean_pair_correlation(index, overlap, moments.strain_psd)
    count = Symmetric(μ * transpose(μ) ./ (rate * duration))
    intensity = Symmetric(weighted(stokes.II) - count)
    linear = weighted(linear_weight .* stokes.linear)
    circular = weighted(circular_weight .* stokes.VV)
    return (; count, intensity, linear, circular)
end

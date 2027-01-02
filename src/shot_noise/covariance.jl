# Connected Stokes overlap, catalog shot covariance assembly, strategy preparation for
# `NoShotNoise`, `FullShotNoise`, `SegmentedShotNoise` and `FixedShotNoise`, and the
# physical shot-noise budget diagnostic.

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

function _full_prepared_shot_noise(background, observation)
    e = observation.estimator
    return _PreparedFullShotNoise(
        e.observation_time,
        _connected_stokes_overlap(
            e.network,
            observation.frequencies,
            inclination(background),
        ),
    )
end

# Prepare `(prediction, shot)` together for a strategy so catalog preparation runs once.
_prepare_shot_noise(::NoShotNoise, background, observation) = (
    BackgroundSpectrum(background, observation.frequencies),
    _PreparedNoShotNoise(),
)

function _prepare_shot_noise(::FullShotNoise, background, observation)
    return (
        _observed_moments(background, observation),
        _full_prepared_shot_noise(background, observation),
    )
end

function _prepare_shot_noise(strategy::SegmentedShotNoise, background, observation)
    e = observation.estimator
    _contiguous(e.window, e.overlap) ||
        throw(ArgumentError(
            "SegmentedShotNoise requires contiguous segments with TophatWindow()",
        ))
    weight = _LagWeight(e.num_segments, strategy.lags === :all ? e.num_segments - 1 : 0)
    prediction = _weighted_moments(
        background,
        observation,
        observation.time_to_coalescence,
        weight,
    )
    return prediction, _full_prepared_shot_noise(background, observation)
end

function _prepare_shot_noise(strategy::FixedShotNoise, background, observation)
    (; estimator, frequencies, index, variance) = observation
    moments = _observed_moments(background, observation)
    moment = moments(strategy.fiducials).intensity_second_moment_rate
    overlap = _connected_stokes_overlap(
        estimator.network,
        frequencies,
        inclination(background),
    )
    shot_cov = _catalog_covariance(
        index,
        length(frequencies),
        estimator.observation_time,
        overlap,
        moment,
    )
    shot_diagonal = diag(shot_cov)
    shot_cov[diagind(shot_cov)] .+= variance.diag
    Σ = PDMat(Symmetric(shot_cov))
    prediction = moments.solver isa _CatalogMomentsSolver ?
        BackgroundSpectrum(moments.solver.prepared) :
        BackgroundSpectrum(background, frequencies)
    return prediction, _PreparedFixedShotNoise(Σ, shot_diagonal)
end

"""
    shot_noise_components(estimator, background, Λ::NamedTuple; mask = nothing, time_to_coalescence = IMRPhenomD())
        -> (; count, intensity, linear, circular)

Physical split of the [`FullShotNoise`](@ref) shot covariance of
`distribution(estimator, background; mask, shot_noise = FullShotNoise())` at `Λ`,
as `N × N` matrices over the same counted pair-major entries. The four terms sum to the
shot component of [`covariance_components`](@ref):

- `count`: the Poisson fluctuation of the number of mergers, ``\\mu\\mu^T / (\\mathcal{R} T)``
  for the mean ``\\mu`` and the total merger rate ``\\mathcal{R}``,
- `intensity`: the ``II`` contribution less `count`, the spread of source intensities,
- `linear`: the ``QQ + UU`` contribution, times `linear_weight`,
- `circular`: the ``VV`` contribution, times `circular_weight`.

The weights are the [`inclination_moments`](@ref) of `inclination(background)`, ``1/71`` and
``69/71`` for [`QuadrupolarInclination`](@ref).

Window timing follows [`distribution`](@ref). The count term uses the mean time weight of one.
Variation with crossing time contributes to `intensity`.

Every matrix is zero when the merger rate is zero. The diagnostic is computed on demand
and does not add work to regular families or likelihood evaluations. `background` must
support [`BackgroundMoments`](@ref) and have an [`inclination`](@ref) method.
"""
function shot_noise_components(
    e::CrossCorrelationEstimator,
    background,
    Λ::NamedTuple;
    mask = nothing,
    time_to_coalescence = IMRPhenomD(),
)
    observation = _prepare_observation(e; mask, time_to_coalescence)
    (; index, frequencies, overlap) = observation
    duration = e.observation_time
    moments = _observed_moments(background, observation)(Λ)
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
    (; linear_weight, circular_weight) = inclination_moments(inclination(background))
    stokes = orf(Stokes(), e.network, frequencies)
    weighted(term) = Symmetric(_catalog_covariance(index, nfreq, duration, term, moment))
    μ = _mean_pair_correlation(index, overlap, moments.strain_psd)
    count = Symmetric(μ * transpose(μ) ./ (rate * duration))
    intensity = Symmetric(weighted(stokes.II) - count)
    linear = weighted(linear_weight .* stokes.linear)
    circular = weighted(circular_weight .* stokes.VV)
    return (; count, intensity, linear, circular)
end

"""Preparation strategies for catalog shot noise in a Gaussian family from [`distribution`](@ref GWBackground.distribution)."""
module ShotNoise

using PhenomWaveforms: IMRPhenomD

"""Ignore catalog shot noise; include detector noise only."""
    struct None end

"""
    Evaluate the full population-dependent shot covariance at every proposal.

    Uneven time weighting requires `MonteCarlo` for `Full`, `Fixed` and `Projected`.
    """
    struct Full end

"""
        Segmented(; lags = :all, time_to_coalescence = IMRPhenomD())

    Shot covariance for contiguous rectangular segments. `lags = :all` includes correlations
    across segments and accounts for the finite observation. `lags = :zero` treats segments
    as independent. Intermediate cutoffs can make the covariance indefinite.

    By default `IMRPhenomD()` uses the catalog masses and aligned spins to compute seconds
    to the merger-ringdown amplitude peak, with zero time thereafter. Alternatively pass a
    thread-safe `time_to_coalescence(f, m₁, m₂)` returning seconds for frequency in Hz and
    detector-frame masses in solar masses.

    Each source contributes at the instant it crosses a frequency, and crossings are uniform in
    time within a frequency bin. Requires the `MonteCarlo` background and an estimator with
    `TophatWindow()` and no overlap.
    """
    struct Segmented{T}
    lags::Symbol
    time_to_coalescence::T

    function Segmented(;
        lags::Symbol = :all,
        time_to_coalescence::T = IMRPhenomD(),
    ) where {T}
        lags in (:all, :zero) || throw(ArgumentError("lags must be :all or :zero"))
        return new{T}(lags, time_to_coalescence)
    end
end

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
    background and `1 <= rank <= N`.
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

# Fixed and projected strategies prepare their own covariance separately.
_prepare_prediction(
    ::Union{ShotNoise.None, ShotNoise.Fixed, ShotNoise.Projected},
    background,
    observation,
) = BackgroundSpectrum(background, observation.frequencies)
_prepare_prediction(::ShotNoise.Full, background, observation) = _observed_moments(
    background,
    observation,
)

_prepare_shot_noise(::ShotNoise.None, background, observation) = _NoShotNoise()

function _prepare_shot_noise(::ShotNoise.Full, background, observation)
    (; network, frequencies, duration) = observation
    return _FullShotNoise(
        duration,
        _connected_stokes_overlap(network, frequencies, inclination(background)),
    )
end

function _prepare_shot_noise(strategy::ShotNoise.Fixed, background, observation)
    (; network, frequencies, duration, index, variance) = observation
    moment = _observed_moments(background, observation)(
        strategy.fiducials,
    ).intensity_second_moment_rate
    overlap = _connected_stokes_overlap(network, frequencies, inclination(background))
    shot_cov = _catalog_covariance(index, length(frequencies), duration, overlap, moment)
    shot_diagonal = diag(shot_cov)
    shot_cov[diagind(shot_cov)] .+= variance.diag
    Σ = PDMat(Symmetric(shot_cov))
    return _FixedShotNoise(Σ, shot_diagonal)
end

_prepare_shot_noise(::ShotNoise.Projected, background, observation) = throw(ArgumentError(
    "ShotNoise.Projected requires a CBCBackground with MonteCarlo, got $(_background_name(background))",
))

function _prepare_shot_noise(
    strategy::ShotNoise.Projected,
    background::CBCBackground{<:MonteCarlo},
    observation,
)
    (; network, frequencies, duration, index, variance) = observation
    n = length(index)
    r = strategy.rank
    1 <= r <= n || throw(ArgumentError("projection rank must be between 1 and $n, got $r"))
    nfreq = length(frequencies)
    overlap = _connected_stokes_overlap(network, frequencies, inclination(background))
    std = sqrt.(variance.diag)
    whitening = inv.(std)

    (; prepared, gram) = _observed_moments(background, observation).solver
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
    shot_noise_components(estimator, background, Λ::NamedTuple; mask = nothing, time_to_coalescence = IMRPhenomD())
        -> (; count, intensity, linear, circular)

Physical split of the `ShotNoise.Full()` shot covariance of `distribution(estimator,
background; mask, shot_noise = ShotNoise.Full())` at `Λ`,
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
    (; index, duration, frequencies, overlap) = observation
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

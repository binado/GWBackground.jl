# Low-rank projected shot noise: whitened fiducial eigenbasis preparation, reduced node
# contractions, and the reduced-rank Gaussian distribution `_ProjectedNormal`.

_prepare_shot_noise(::ProjectedShotNoise, background, observation) = throw(ArgumentError(
    "ProjectedShotNoise requires a CBCBackground with MonteCarlo, got $(_background_name(background))",
))

function _prepare_shot_noise(
    strategy::ProjectedShotNoise,
    background::CBCBackground{<:MonteCarlo},
    observation,
)
    (; estimator, frequencies, index, variance) = observation
    duration = estimator.observation_time
    n = length(index)
    r = strategy.rank
    1 <= r <= n || throw(ArgumentError("projection rank must be between 1 and $n, got $r"))
    nfreq = length(frequencies)
    overlap = _connected_stokes_overlap(
        estimator.network,
        frequencies,
        inclination(background),
    )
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

    shot = _PreparedProjectedShotNoise(basis, nodes, std, sum(log, variance.diag))
    return BackgroundSpectrum(prepared), shot
end

_mean_spectrum_nodes(prepared::_MonteCarloPrepared) = _inclination_moments(prepared).mean .*
    prepared.precomputed

function _reduced_shot_covariance(shot::_PreparedProjectedShotNoise, weights)
    r = size(shot.basis, 2)
    return Symmetric(reshape(_matvec(shot.nodes, weights), r, r))
end

# Mean, reduced shot covariance and total rate at `Λ` from the fixed node responses.
function _projected_prediction(
    shot::_PreparedProjectedShotNoise,
    prepared::_MonteCarloPrepared,
    Λ::NamedTuple,
)
    state = _redshift_integrand(prepared, Λ)
    sol = _distance_solution(prepared, state)
    return (;
        strain_psd = _inclination_moments(prepared).mean .*
            _matvec(prepared.precomputed, state.kernel),
        reduced = _reduced_shot_covariance(
            shot,
            _second_moment_weights(prepared, state, sol),
        ),
        observer_merger_rate = _observer_merger_rate(prepared, state, sol),
    )
end

function _dense_projected_shot(basis, std, reduced)
    scaled = std .* basis
    return Symmetric(scaled * reduced * transpose(scaled))
end

function _projected_logpdf(shot::_PreparedProjectedShotNoise, factor, residual)
    x = residual ./ shot.detector_std
    y = _matvec(transpose(shot.basis), x)
    complement = x - _matvec(shot.basis, y)
    sqmahal = sum(abs2, complement) + sum(abs2, factor.L \ y)
    logdetcov = shot.detector_logdet + logdet(factor)
    return -(length(residual) * log(2π) + logdetcov + sqmahal) / 2
end

# Only the methods the package uses are defined: logpdf, rand and the first two moments.
struct _ProjectedNormal{M <: AbstractVector, B <: Symmetric, F <: Cholesky} <:
    ContinuousMultivariateDistribution
    μ::M
    reduced::B
    factor::F
    shot::_PreparedProjectedShotNoise
end

Base.length(d::_ProjectedNormal) = length(d.μ)
Distributions.mean(d::_ProjectedNormal) = d.μ

function Distributions.cov(d::_ProjectedNormal)
    shot = _dense_projected_shot(d.shot.basis, d.shot.detector_std, d.reduced)
    return Symmetric(shot + Diagonal(abs2.(d.shot.detector_std)))
end

function Distributions.var(d::_ProjectedNormal)
    basis = d.shot.basis
    whitened_shot = vec(sum(basis .* (basis * d.reduced); dims = 2))
    return abs2.(d.shot.detector_std) .* (1 .+ whitened_shot)
end

Distributions._logpdf(
    d::_ProjectedNormal,
    data::AbstractVector{<:Real},
) = _projected_logpdf(d.shot, d.factor, data .- d.μ)

function Distributions._rand!(rng::AbstractRNG, d::_ProjectedNormal, x::AbstractVector)
    (; basis, detector_std) = d.shot
    for i in eachindex(x)
        x[i] = randn(rng, eltype(x))
    end
    y = transpose(basis) * x
    x .+= basis * (d.factor.L * y - y)
    @. x = d.μ + detector_std * x
    return x
end

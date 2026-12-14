struct _CompressedMean{M <: AbstractMatrix, V <: AbstractVector, T <: Real}
    nodes::M
    data::V
    residual_norm2::T
end

# Prepared once per observation; `model` is the catalog the node responses came from.
struct _CompressedLikelihood{C <: CatalogModel, M <: _CompressedMean, T <: Real}
    model::C
    mean::M
    normalization::T
end

struct _CompressedProjectedLikelihood{C <: CatalogModel, M <: _CompressedMean, S <: ProjectedShotNoise, P, T <: Real}
    model::C
    mean::M
    shot::S
    projected::P
    normalization::T
end

# Catalogs whose intensity average does not depend on the hyperparameters.
const _UniformCatalog = CatalogModel{<:Any, <:Any, <:Any, <:GWBackground._UniformContraction}
# Observations whose covariance factor does not depend on the hyperparameters.
const _CompressibleNoise = Union{
    DetectorNoise, DetectorAndShotNoise{<:FixedShotNoise}, DetectorAndShotNoise{<:ProjectedShotNoise},
}

@doc raw"""
    _compress_mean(W, b)

Store the whitened mean-node matrix ``W`` and data ``b`` in coordinates from a
Householder QR, so that ``\lVert b - Wa \rVert^2`` costs ``O(K^2)`` per proposal.
See the "Noise models" page of the user guide for the derivation.
""" function _compress_mean(W, b)
    factor = qr(W)
    R = factor.R
    k = size(R, 1)
    rotated = factor.Q' * b
    return _CompressedMean(R, rotated[1:k], sum(abs2, view(rotated, (k + 1):length(rotated))))
end

function _residual_norm2(mean::_CompressedMean, a)
    residual = mean.data - GWBackground._contract_intensity(mean.nodes, a)
    return mean.residual_norm2 + sum(abs2, residual)
end

_prepare_likelihood(model, obs, data) = nothing

function _prepare_likelihood(model::_UniformCatalog, obs::_CompressibleNoise, data)
    detector = obs isa DetectorNoise ? obs : obs.detector
    length(data) == length(detector.index) ||
        throw(DimensionMismatch("data must have one entry per counted pair and frequency"))
    nodes = if obs isa DetectorAndShotNoise{<:ProjectedShotNoise}
        _check_projected_model(obs.shot, model)
        obs.shot.mean_nodes
    else
        _mean_spectrum_nodes(model)
    end
    response = Matrix{Float64}(undef, length(data), size(nodes, 2))
    for k in axes(nodes, 2)
        response[:, k] = _mean_cross_power(detector, view(nodes, :, k))
    end
    return _prepare_compressed(model, obs, response, data)
end

# For detector-only or fixed noise the covariance is ``LL^T``; whiten the data and each
# mean-node response once so that ``-2 loglike = |b - W a|^2 + c``.
function _prepare_compressed(model, obs::DetectorNoise, F, data)
    σ = sqrt.(obs.variance.diag)
    mean = _compress_mean(F ./ σ, data ./ σ)
    normalization = sum(log, obs.variance.diag) + length(data) * log(2π)
    return _CompressedLikelihood(model, mean, normalization)
end

function _prepare_compressed(model, obs::DetectorAndShotNoise{<:FixedShotNoise}, F, data)
    covariance = obs.shot.covariance
    L = cholesky(covariance).L
    mean = _compress_mean(L \ F, L \ data)
    normalization = logdet(covariance) + length(data) * log(2π)
    return _CompressedLikelihood(model, mean, normalization)
end

# Whiten by detector noise, keep the retained modes `U' * W` and `U' * b` as they are, and
# compress only the complement of the basis.
function _prepare_compressed(model, obs::DetectorAndShotNoise{<:ProjectedShotNoise}, F, data)
    shot = obs.shot
    W = F ./ shot.detector_std
    b = data ./ shot.detector_std
    U = shot.basis
    projected = (; nodes = U' * W, data = U' * b)
    mean = _compress_mean(W - U * projected.nodes, b - U * projected.data)
    normalization = shot.detector_logdet + length(data) * log(2π)
    return _CompressedProjectedLikelihood(model, mean, shot, projected, normalization)
end

const _Compressed = Union{_CompressedLikelihood, _CompressedProjectedLikelihood}

# Returns `(; total_merger_rate, loglikelihood)` and the importance ESS for one proposal.
function _evaluate_compressed(likelihood::_Compressed, Λ; strict = true)
    model = likelihood.model
    cosmo, rate, ratio, a = GWBackground._kernel_state(model, Λ)
    merger_rate = GWBackground._total_merger_rate(model, cosmo, rate)
    ess = GWBackground._relative_ess(model.weighting, nothing; strict)
    score = all(isfinite, a) ? _compressed_logpdf(likelihood, cosmo, ratio, a) : -Inf
    return (; total_merger_rate = merger_rate, loglikelihood = isfinite(score) ? score : -Inf), ess
end

function _compressed_logpdf(likelihood::_CompressedLikelihood, cosmo, ratio, a)
    norm2 = _residual_norm2(likelihood.mean, a)
    return -0.5 * (norm2 + likelihood.normalization)
end

@doc raw"""
    _compressed_logpdf(likelihood, cosmo, ratio, a)

Normalized log density for projected shot noise. With ``K(\Lambda) = I + B(\Lambda)`` the
covariance along the retained modes, ``-2\ell = \lVert x_\perp\rVert^2 +
\lVert L_K^{-1} y\rVert^2 + \log\det K + c``. See the "Noise models" page of the user guide.
""" function _compressed_logpdf(likelihood::_CompressedProjectedLikelihood, cosmo, ratio, a)
    model = likelihood.model
    weights = GWBackground._second_moment_weights(model, cosmo, a, ratio)
    B = _reduced_shot_covariance(likelihood.shot, weights)
    all(isfinite, B) || return -Inf
    factor = cholesky(B + I; check = false)
    issuccess(factor) || return -Inf
    projected = likelihood.projected
    y = projected.data - GWBackground._contract_intensity(projected.nodes, a)
    norm2 = _residual_norm2(likelihood.mean, a) + sum(abs2, factor.L \ y)
    return -0.5 * (norm2 + logdet(factor) + likelihood.normalization)
end

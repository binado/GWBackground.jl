struct _CompressedMean{M <: AbstractMatrix, V <: AbstractVector, T <: Real}
    nodes::M
    data::V
    residual_norm2::T
end

# Prepared once per observation; `model` is the catalog the node responses came from.
struct _CompressedLikelihood{
        C <: CompactBinaryBackground, M <: _CompressedMean, T <: Real,
    } <: _AbstractCrossCorrelationLikelihood
    model::C
    mean::M
    normalization::T
end

struct _CompressedProjectedLikelihood{
        C <: CompactBinaryBackground,
        M <: _CompressedMean,
        S <: Union{ProjectedShotNoise, _CrossCorrelationProjectedShotNoise},
        P,
        T <: Real,
    } <: _AbstractCrossCorrelationLikelihood
    model::C
    mean::M
    shot::S
    projected::P
    normalization::T
end

# Catalogs whose intensity average does not depend on the hyperparameters.
const _UniformCatalog = CompactBinaryBackground{<:Any, <:Any, <:Any, <:_UniformContraction}
const _PreparedUniformCatalog = _PreparedCompactBinaryBackground{<:_UniformCatalog}
# Observations whose covariance factor does not depend on the hyperparameters.
const _CompressibleNoise = Union{
    DetectorNoise, DetectorAndShotNoise{<:FixedShotNoise}, DetectorAndShotNoise{<:ProjectedShotNoise},
}
const _CompressibleCrossCorrelationShot = Union{
    _NoShotNoise, _CrossCorrelationFixedShotNoise, _CrossCorrelationProjectedShotNoise,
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
    residual = mean.data - _contract_intensity(mean.nodes, a)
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
        _mean_spectrum_nodes(_prepare_background(model, detector.frequencies))
    end
    response = Matrix{Float64}(undef, length(data), size(nodes, 2))
    for k in axes(nodes, 2)
        response[:, k] = _mean_cross_power(detector, view(nodes, :, k))
    end
    return _prepare_compressed(model, obs, response, data)
end

function _build_likelihood(
        correlation::CrossCorrelationModel{
            <:_PreparedUniformCatalog, <:_CompressibleCrossCorrelationShot,
        },
        x::Vector{Float64}
    )
    prepared = correlation.background
    model = prepared.background
    nodes = if correlation.shot isa _CrossCorrelationProjectedShotNoise
        correlation.shot.mean_nodes
    else
        _mean_spectrum_nodes(prepared)
    end
    F = Matrix{Float64}(undef, length(x), size(nodes, 2))
    for k in axes(nodes, 2)
        F[:, k] = _mean_cross_power(correlation, view(nodes, :, k))
    end
    return _prepare_compressed(model, correlation, F, x)
end

# For detector-only or fixed noise the covariance is ``LL^T``; whiten the data and each
# mean-node response once so that ``-2 loglike = |b - W a|^2 + c``.
function _compress_diagonal(model, diag_var, F, data)
    σ = sqrt.(diag_var)
    mean = _compress_mean(F ./ σ, data ./ σ)
    normalization = sum(log, diag_var) + length(data) * log(2π)
    return _CompressedLikelihood(model, mean, normalization)
end

function _compress_fixed(model, covariance, F, data)
    L = covariance.chol.L
    mean = _compress_mean(L \ F, L \ data)
    normalization = logdet(covariance) + length(data) * log(2π)
    return _CompressedLikelihood(model, mean, normalization)
end

# Whiten by detector noise, keep the retained modes `U' * W` and `U' * b` as they are, and
# compress only the complement of the basis.
function _compress_projected(model, shot, F, data)
    W = F ./ shot.detector_std
    b = data ./ shot.detector_std
    U = shot.basis
    projected = (; nodes = U' * W, data = U' * b)
    mean = _compress_mean(W - U * projected.nodes, b - U * projected.data)
    normalization = shot.detector_logdet + length(data) * log(2π)
    return _CompressedProjectedLikelihood(model, mean, shot, projected, normalization)
end

_prepare_compressed(model, obs::DetectorNoise, F, data) =
    _compress_diagonal(model, obs.variance.diag, F, data)
_prepare_compressed(model, obs::DetectorAndShotNoise{<:FixedShotNoise}, F, data) =
    _compress_fixed(model, obs.shot.covariance, F, data)
_prepare_compressed(model, obs::DetectorAndShotNoise{<:ProjectedShotNoise}, F, data) =
    _compress_projected(model, obs.shot, F, data)

_prepare_compressed(model, corr::CrossCorrelationModel{<:Any, _NoShotNoise}, F, data) =
    _compress_diagonal(model, corr.variance.diag, F, data)
_prepare_compressed(
    model, corr::CrossCorrelationModel{<:Any, <:_CrossCorrelationFixedShotNoise}, F, data
) = _compress_fixed(model, corr.shot.covariance, F, data)
_prepare_compressed(
    model, corr::CrossCorrelationModel{<:Any, _CrossCorrelationProjectedShotNoise}, F, data
) = _compress_projected(model, corr.shot, F, data)

const _Compressed = Union{_CompressedLikelihood, _CompressedProjectedLikelihood}

function _evaluate_likelihood(ℒ::_Compressed, Λ::NamedTuple)
    result, ess = _evaluate_compressed(ℒ, Λ; strict = false)
    return (;
        loglikelihood = result.loglikelihood,
        total_merger_rate = result.total_merger_rate,
        importance_relative_ess = ess,
    )
end

# Returns `(; total_merger_rate, loglikelihood)` and the importance ESS for one proposal.
function _evaluate_compressed(likelihood::_Compressed, Λ; strict = true)
    model = likelihood.model
    cosmo, rate, ratio, a = _kernel_state(model, Λ)
    merger_rate = _total_merger_rate(model, cosmo, rate)
    ess = _relative_ess(model.weighting, nothing; strict)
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
    weights = _second_moment_weights(model, cosmo, a, ratio)
    B = _reduced_shot_covariance(likelihood.shot, weights)
    all(isfinite, B) || return -Inf
    factor = cholesky(B + I; check = false)
    issuccess(factor) || return -Inf
    projected = likelihood.projected
    y = projected.data - _contract_intensity(projected.nodes, a)
    norm2 = _residual_norm2(likelihood.mean, a) + sum(abs2, factor.L \ y)
    return -0.5 * (norm2 + logdet(factor) + likelihood.normalization)
end

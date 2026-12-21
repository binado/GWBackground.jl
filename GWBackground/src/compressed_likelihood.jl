struct _CompressedMean{M <: AbstractMatrix, V <: AbstractVector, T <: Real}
    nodes::M
    data::V
    residual_norm2::T
end

# Prepared once per observation; `model` is the catalog the node responses came from.
struct _CompressedLikelihood{
    C <: CompactBinaryBackground,
    M <: _CompressedMean,
    T <: Real,
} <:
    _AbstractLikelihood
    model::C
    mean::M
    normalization::T
end

struct _CompressedProjectedLikelihood{
    C <: CompactBinaryBackground,
    M <: _CompressedMean,
    P,
    T <: Real,
} <:
    _AbstractLikelihood
    model::C
    mean::M
    shot::_ProjectedShotNoise
    projected::P
    normalization::T
end

# Catalogs whose intensity average does not depend on the hyperparameters.
const _UniformCatalog = CompactBinaryBackground{<:Any, <:Any, <:Any, <:_UniformContraction}
const _PreparedUniformCatalog = _PreparedCompactBinaryBackground{<:_UniformCatalog}
# The mean can be compressed after whitening. For projected noise, compress the
# complement of the fixed basis and keep the population-dependent modes separately.
const _CompressibleShotNoise = Union{_NoShotNoise, _FixedShotNoise, _ProjectedShotNoise}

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
    return _CompressedMean(
        R,
        rotated[1:k],
        sum(abs2, view(rotated, (k + 1):length(rotated))),
    )
end

function _residual_norm2(mean::_CompressedMean, a)
    residual = mean.data - _contract_intensity(mean.nodes, a)
    return mean.residual_norm2 + sum(abs2, residual)
end

function _build_likelihood(
    family::_CrossCorrelationFamily{<:_PreparedUniformCatalog, <:_CompressibleShotNoise},
    x::Vector{Float64},
)
    prepared = family.background
    model = prepared.background
    nodes = if family.shot isa _ProjectedShotNoise
        family.shot.mean_nodes
    else
        _mean_spectrum_nodes(prepared)
    end
    F = Matrix{Float64}(undef, length(x), size(nodes, 2))
    for k in axes(nodes, 2)
        F[:, k] = _mean_cross_power(family, view(nodes, :, k))
    end
    return _prepare_compressed(model, family, F, x)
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

_prepare_compressed(
    model,
    family::_CrossCorrelationFamily{<:Any, _NoShotNoise},
    F,
    data,
) = _compress_diagonal(model, family.variance.diag, F, data)
_prepare_compressed(
    model,
    family::_CrossCorrelationFamily{<:Any, <:_FixedShotNoise},
    F,
    data,
) = _compress_fixed(model, family.shot.covariance, F, data)
_prepare_compressed(
    model,
    family::_CrossCorrelationFamily{<:Any, _ProjectedShotNoise},
    F,
    data,
) = _compress_projected(model, family.shot, F, data)

const _Compressed = Union{_CompressedLikelihood, _CompressedProjectedLikelihood}

function _evaluate_likelihood(ℒ::_Compressed, Λ::NamedTuple)
    model = ℒ.model
    cosmo, rate, ratio, a = _kernel_state(model, Λ)
    distances = _redshift_distances(cosmo, model.redshift)
    merger_rate = _total_merger_rate(model, distances.differential_comoving_volume, rate)
    ess = _relative_ess(model.weighting, nothing; strict = false)
    score = all(isfinite, a) ?
        _compressed_logpdf(ℒ, distances.luminosity_distance, ratio, a) :
        -Inf
    return (;
        loglikelihood = isfinite(score) ? score : -Inf,
        total_merger_rate = merger_rate,
        importance_relative_ess = ess,
    )
end

function _compressed_logpdf(
    likelihood::_CompressedLikelihood,
    luminosity_distances,
    ratio,
    a,
)
    norm2 = _residual_norm2(likelihood.mean, a)
    return -0.5 * (norm2 + likelihood.normalization)
end

@doc raw"""
    _compressed_logpdf(likelihood, luminosity_distances, ratio, a)

Normalized log density for projected shot noise. With ``K(\Lambda) = I + B(\Lambda)`` the
covariance along the retained modes, ``-2\ell = \lVert x_\perp\rVert^2 +
\lVert L_K^{-1} y\rVert^2 + \log\det K + c``. See the "Noise models" page of the user guide.
`luminosity_distances` is the on-grid luminosity distance of the cosmology solution.
""" function _compressed_logpdf(
    likelihood::_CompressedProjectedLikelihood,
    luminosity_distances,
    ratio,
    a,
)
    model = likelihood.model
    weights = _second_moment_weights(model, luminosity_distances, a, ratio)
    B = _reduced_shot_covariance(likelihood.shot, weights)
    all(isfinite, B) || return -Inf
    factor = cholesky(B + I; check = false)
    issuccess(factor) || return -Inf
    projected = likelihood.projected
    y = projected.data - _contract_intensity(projected.nodes, a)
    norm2 = _residual_norm2(likelihood.mean, a) + sum(abs2, factor.L \ y)
    return -0.5 * (norm2 + logdet(factor) + likelihood.normalization)
end

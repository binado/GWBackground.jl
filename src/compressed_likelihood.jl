struct _CompressedMean{M <: AbstractMatrix, V <: AbstractVector, T <: Real}
    nodes::M
    data::V
    residual_norm2::T
end

# Prepared once per observation; `prepared` is the catalog the node responses came from.
struct _CompressedLikelihood{
    C <: _PreparedIntensityCatalog,
    M <: _CompressedMean,
    T <: Real,
} <:
    _AbstractLikelihood
    prepared::C
    mean::M
    normalization::T
end

struct _CompressedProjectedLikelihood{
    C <: _PreparedIntensityCatalog,
    M <: _CompressedMean,
    P,
    T <: Real,
} <:
    _AbstractLikelihood
    prepared::C
    mean::M
    shot::_ProjectedShotNoise
    projected::P
    normalization::T
end

# Catalogs whose intensity average does not depend on the hyperparameters.
const _UniformCatalogSpectrum = BackgroundSpectrum{
    <:_CatalogSpectrumSolver{
        <:_PreparedIntensityCatalog{<:Any, <:Any, <:Any, <:Any, _EqualWeightDraws},
    },
}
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
    residual = mean.data - _matvec(mean.nodes, a)
    return mean.residual_norm2 + sum(abs2, residual)
end

function _build_likelihood(
    family::_CrossCorrelationFamily{<:_UniformCatalogSpectrum, <:_CompressibleShotNoise},
    x::Vector{Float64},
)
    prepared = family.prediction.solver.prepared
    nodes = if family.shot isa _ProjectedShotNoise
        family.shot.mean_nodes
    else
        _mean_spectrum_nodes(prepared)
    end
    F = Matrix{Float64}(undef, length(x), size(nodes, 2))
    for k in axes(nodes, 2)
        F[:, k] = _mean_pair_correlation(family, view(nodes, :, k))
    end
    return _prepare_compressed(prepared, family, F, x)
end

# For detector-only or fixed noise the covariance is ``LL^T``; whiten the data and each
# mean-node response once so that ``-2 loglike = |b - W a|^2 + c``.
function _compress_diagonal(prepared, diag_var, F, data)
    σ = sqrt.(diag_var)
    mean = _compress_mean(F ./ σ, data ./ σ)
    normalization = sum(log, diag_var) + length(data) * log(2π)
    return _CompressedLikelihood(prepared, mean, normalization)
end

function _compress_fixed(prepared, covariance, F, data)
    L = covariance.chol.L
    mean = _compress_mean(L \ F, L \ data)
    normalization = logdet(covariance) + length(data) * log(2π)
    return _CompressedLikelihood(prepared, mean, normalization)
end

# Whiten by detector noise, keep the retained modes `U' * W` and `U' * b` as they are, and
# compress only the complement of the basis.
function _compress_projected(prepared, shot, F, data)
    W = F ./ shot.detector_std
    b = data ./ shot.detector_std
    U = shot.basis
    projected = (; nodes = U' * W, data = U' * b)
    mean = _compress_mean(W - U * projected.nodes, b - U * projected.data)
    normalization = shot.detector_logdet + length(data) * log(2π)
    return _CompressedProjectedLikelihood(prepared, mean, shot, projected, normalization)
end

_prepare_compressed(
    prepared,
    family::_CrossCorrelationFamily{<:Any, _NoShotNoise},
    F,
    data,
) = _compress_diagonal(prepared, family.variance.diag, F, data)
_prepare_compressed(
    prepared,
    family::_CrossCorrelationFamily{<:Any, <:_FixedShotNoise},
    F,
    data,
) = _compress_fixed(prepared, family.shot.covariance, F, data)
_prepare_compressed(
    prepared,
    family::_CrossCorrelationFamily{<:Any, _ProjectedShotNoise},
    F,
    data,
) = _compress_projected(prepared, family.shot, F, data)

const _Compressed = Union{_CompressedLikelihood, _CompressedProjectedLikelihood}

function _evaluate_likelihood(ℒ::_Compressed, Λ::NamedTuple)
    prepared = ℒ.prepared
    state = _redshift_integrand(prepared, Λ)
    sol = _distance_solution(prepared, state)
    score = all(isfinite, state.kernel) ? _compressed_logpdf(ℒ, state, sol) : -Inf
    return (;
        loglikelihood = isfinite(score) ? score : -Inf,
        observer_merger_rate = _observer_merger_rate(prepared, state, sol),
        importance_relative_ess = 1.0,
    )
end

function _compressed_logpdf(likelihood::_CompressedLikelihood, state, sol)
    norm2 = _residual_norm2(likelihood.mean, state.kernel)
    return -0.5 * (norm2 + likelihood.normalization)
end

@doc raw"""
    _compressed_logpdf(likelihood, state, sol)

Normalized log density for projected shot noise. With ``K(\Lambda) = I + B(\Lambda)`` the
covariance along the retained modes, ``-2\ell = \lVert x_\perp\rVert^2 +
\lVert L_K^{-1} y\rVert^2 + \log\det K + c``. See the "Noise models" page of the user guide.
`state` holds the redshift kernel at ``\Lambda`` and `sol` the cosmology solution on its nodes.
""" function _compressed_logpdf(likelihood::_CompressedProjectedLikelihood, state, sol)
    a = state.kernel
    weights = _second_moment_weights(likelihood.prepared, state, sol)
    B = _reduced_shot_covariance(likelihood.shot, weights)
    all(isfinite, B) || return -Inf
    factor = cholesky(B + I; check = false)
    issuccess(factor) || return -Inf
    projected = likelihood.projected
    y = projected.data - _matvec(projected.nodes, a)
    norm2 = _residual_norm2(likelihood.mean, a) + sum(abs2, factor.L \ y)
    return -0.5 * (norm2 + logdet(factor) + likelihood.normalization)
end

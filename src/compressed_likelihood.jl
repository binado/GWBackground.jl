# Prepared once per observation; `prepared` is the catalog the node responses came from,
# `nodes`/`data`/`residual_norm2` are the QR-compressed whitened mean coordinates, and
# `projected` is `nothing` for static covariances or `(; shot, nodes, data)` for projected noise.
struct _CompressedLikelihood{C <: _PreparedCatalog, P} <: _AbstractLikelihood
    prepared::C
    nodes::Matrix{Float64}
    data::Vector{Float64}
    residual_norm2::Float64
    normalization::Float64
    projected::P
end

# Catalogs whose intensity average does not depend on the hyperparameters.
const _UniformCatalogSpectrum = BackgroundSpectrum{<:_MonteCarloPrepared}

@doc raw"""
    _compress_qr(W, b)

Store the whitened mean-node matrix ``W`` and data ``b`` in coordinates from a
Householder QR, so that ``\lVert b - Wa \rVert^2`` costs ``O(K^2)`` per proposal.
See the "Noise models" page of the user guide for the derivation.
""" function _compress_qr(W, b)
    factor = qr(W)
    R = Matrix{Float64}(factor.R)
    k = size(R, 1)
    rotated = factor.Q' * b
    return R, rotated[1:k], sum(abs2, view(rotated, (k + 1):length(rotated)))
end

function _residual_norm2(nodes, data, residual_norm2, a)
    return residual_norm2 + sum(abs2, data - _matvec(nodes, a))
end

_residual_norm2(ℒ::_CompressedLikelihood, a) = _residual_norm2(
    ℒ.nodes,
    ℒ.data,
    ℒ.residual_norm2,
    a,
)

function _build_likelihood(
    family::_CrossCorrelationFamily{<:_UniformCatalogSpectrum, <:_CompressibleShotNoise},
    x::Vector{Float64},
)
    prepared = family.prediction.solver
    nodes = _mean_spectrum_nodes(prepared)
    F = Matrix{Float64}(undef, length(x), size(nodes, 2))
    for k in axes(nodes, 2)
        F[:, k] = _mean_pair_correlation(family, view(nodes, :, k))
    end
    return _prepare_compressed(family.shot, prepared, family, F, x)
end

# For detector-only or fixed noise the covariance is ``LL^T``; whiten the data and each
# mean-node response once so that ``-2 loglike = |b - W a|^2 + c``.
function _prepare_compressed(::_PreparedNoShotNoise, prepared, family, F, data)
    diag_var = family.variance.diag
    σ = sqrt.(diag_var)
    R, b, residual_norm2 = _compress_qr(F ./ σ, data ./ σ)
    normalization = sum(log, diag_var) + length(data) * log(2π)
    return _CompressedLikelihood(prepared, R, b, residual_norm2, normalization, nothing)
end

function _prepare_compressed(shot::_PreparedFixedShotNoise, prepared, _, F, data)
    Σ = shot.covariance
    L = Σ.chol.L
    R, b, residual_norm2 = _compress_qr(L \ F, L \ data)
    normalization = logdet(Σ) + length(data) * log(2π)
    return _CompressedLikelihood(prepared, R, b, residual_norm2, normalization, nothing)
end

# Whiten by detector noise, keep the retained modes `U' * W` and `U' * b` as they are, and
# compress only the complement of the basis.
function _prepare_compressed(shot::_PreparedProjectedShotNoise, prepared, _, F, data)
    W = F ./ shot.detector_std
    b = data ./ shot.detector_std
    U = shot.basis
    projected_nodes = U' * W
    projected_data = U' * b
    R, comp_b, residual_norm2 = _compress_qr(
        W - U * projected_nodes,
        b - U * projected_data,
    )
    normalization = shot.detector_logdet + length(data) * log(2π)
    projected = (; shot, nodes = projected_nodes, data = projected_data)
    return _CompressedLikelihood(
        prepared,
        R,
        comp_b,
        residual_norm2,
        normalization,
        projected,
    )
end

function _evaluate_likelihood(ℒ::_CompressedLikelihood, Λ::NamedTuple)
    prepared = ℒ.prepared
    state = _redshift_integrand(prepared, Λ)
    sol = _distance_solution(prepared, state)
    score = all(isfinite, state.kernel) ?
        _compressed_logpdf(ℒ.projected, ℒ, state, sol) :
        -Inf
    return (;
        loglikelihood = isfinite(score) ? score : -Inf,
        observer_merger_rate = _observer_merger_rate(prepared, state, sol),
        importance_relative_ess = 1.0,
    )
end

function _compressed_logpdf(::Nothing, ℒ::_CompressedLikelihood, state, sol)
    return -0.5 * (_residual_norm2(ℒ, state.kernel) + ℒ.normalization)
end

@doc raw"""
    _compressed_logpdf(projected, ℒ, state, sol)

Normalized log density for projected shot noise. With ``K(\Lambda) = I + B(\Lambda)`` the
covariance along the retained modes, ``-2\ell = \lVert x_\perp\rVert^2 +
\lVert L_K^{-1} y\rVert^2 + \log\det K + c``. See the "Noise models" page of the user guide.
`state` holds the redshift kernel at ``\Lambda`` and `sol` the cosmology solution on its nodes.
""" function _compressed_logpdf(projected::NamedTuple, ℒ::_CompressedLikelihood, state, sol)
    a = state.kernel
    weights = _second_moment_weights(ℒ.prepared, state, sol)
    B = _reduced_shot_covariance(projected.shot, weights)
    all(isfinite, B) || return -Inf
    factor = cholesky(B + I; check = false)
    issuccess(factor) || return -Inf
    y = projected.data - _matvec(projected.nodes, a)
    norm2 = _residual_norm2(ℒ, a) + sum(abs2, factor.L \ y)
    return -0.5 * (norm2 + logdet(factor) + ℒ.normalization)
end

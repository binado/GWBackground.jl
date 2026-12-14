struct _CompressedMean{M <: AbstractMatrix, V <: AbstractVector, T <: Real}
    nodes::M
    data::V
    residual_norm2::T
end

struct _CompressedLikelihood{M <: _CompressedMean, P, T <: Real}
    mean::M
    projected::P
    normalization::T
end

@doc raw"""
    _compress_mean(W, b)

Store the whitened mean-node matrix ``W`` and data ``b`` in coordinates from a
Householder QR. With ``W = Q_1 R`` and ``Q = [Q_1\; Q_2]`` orthogonal,

```math
\lVert b - Wa \rVert^2 =
\lVert Q_1^{\mathsf{T}} b - Ra \rVert^2 + \lVert Q_2^{\mathsf{T}} b \rVert^2.
```

Apply the implicit ``Q^{\mathsf{T}}`` once and keep the last term as a scalar.
The two squared norms avoid cancellation from expanding the residual as a quadratic.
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

function _prepare_likelihood(
        model::CatalogModel,
        obs::Union{DetectorNoise, DetectorAndShotNoise{<:FixedShotNoise}, DetectorAndShotNoise{<:ProjectedShotNoise}},
        data
    )
    model.weighting isa GWBackground._UniformContraction || return nothing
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
    return _prepare_compressed(obs, response, data)
end

@doc raw"""
    _prepare_compressed(obs, F, data)

For detector-only or fixed noise, the total covariance is ``LL^{\mathsf{T}}``.
Whiten the observation and each mean-node response once. If ``a`` holds the
proposal's redshift quadrature weights, then

```math
\begin{aligned}
b &= L^{-1} d, & W &= L^{-1} F, \\
-2\ell(a) &= \lVert b - Wa \rVert^2 + c, &
c &= \log\det(LL^{\mathsf{T}}) + n\log(2\pi).
\end{aligned}
```

Compress the whitened residual with the QR of ``W``.
""" function _prepare_compressed(obs::DetectorNoise, F, data)
    σ = sqrt.(obs.variance.diag)
    mean = _compress_mean(F ./ σ, data ./ σ)
    normalization = sum(log, obs.variance.diag) + length(data) * log(2π)
    return _CompressedLikelihood(mean, nothing, normalization)
end

function _prepare_compressed(obs::DetectorAndShotNoise{<:FixedShotNoise}, F, data)
    covariance = obs.shot.covariance
    L = cholesky(covariance).L
    mean = _compress_mean(L \ F, L \ data)
    normalization = logdet(covariance) + length(data) * log(2π)
    return _CompressedLikelihood(mean, nothing, normalization)
end

@doc raw"""
    _prepare_compressed(obs::DetectorAndShotNoise{<:ProjectedShotNoise}, F, data)

Whiten by detector noise and split ``b - Wa`` into the fiducial basis ``U`` and
its orthogonal complement. With ``P = UU^{\mathsf{T}}``, retain

```math
\begin{aligned}
y(a) &= U^{\mathsf{T}} b - (U^{\mathsf{T}} W)a, \\
x_\perp(a) &= (I - P)b - (I-P)Wa.
\end{aligned}
```

Store the projected data and response directly. QR-compress the complementary
data and response once to evaluate ``\lVert x_\perp(a)\rVert^2`` at each proposal.
""" function _prepare_compressed(obs::DetectorAndShotNoise{<:ProjectedShotNoise}, F, data)
    shot = obs.shot
    W = F ./ shot.detector_std
    b = data ./ shot.detector_std
    U = shot.basis
    projected = (; nodes = U' * W, data = U' * b)
    mean = _compress_mean(W - U * projected.nodes, b - U * projected.data)
    normalization = shot.detector_logdet + length(data) * log(2π)
    return _CompressedLikelihood(mean, projected, normalization)
end

_evaluate(model, Λ, obs, ::Nothing; strict = true) = _evaluate(model, Λ, obs; strict)

function _evaluate(model::CatalogModel, Λ, obs, likelihood::_CompressedLikelihood; strict = true)
    cosmo, rate, ratio, a = GWBackground._kernel_state(model, Λ)
    merger_rate = GWBackground._total_merger_rate(model, cosmo, rate)
    ess = GWBackground._relative_ess(model.weighting, nothing; strict)
    score = all(isfinite, a) ? _compressed_logpdf(likelihood, obs, model, cosmo, ratio, a) : -Inf
    return (; total_merger_rate = merger_rate, loglikelihood = isfinite(score) ? score : -Inf), ess
end

function _compressed_logpdf(
        likelihood::_CompressedLikelihood, ::Union{DetectorNoise, DetectorAndShotNoise{<:FixedShotNoise}},
        model, cosmo, ratio, a
    )
    norm2 = _residual_norm2(likelihood.mean, a)
    return -0.5 * (norm2 + likelihood.normalization)
end

@doc raw"""
    _compressed_logpdf(likelihood, obs, model, cosmo, ratio, a)

For projected shot noise, let ``K(\Lambda) = I + B(\Lambda)`` be the covariance along the
retained modes and ``L_K`` its Cholesky factor. The normalized log density is

```math
\begin{aligned}
-2\ell(\Lambda) &= \lVert x_\perp(a) \rVert^2 + \lVert L_K^{-1} y(a) \rVert^2 \\
                &\quad + \log\det K(\Lambda) + c_N, \\
c_N             &= \log\det N + n\log(2\pi).
\end{aligned}
```

Here ``a = a(\Lambda)`` holds the mean redshift weights. The retained covariance
also depends on the distance factors in the shot weights.
""" function _compressed_logpdf(
        likelihood::_CompressedLikelihood, obs::DetectorAndShotNoise{<:ProjectedShotNoise},
        model, cosmo, ratio, a
    )
    weights = GWBackground._second_moment_weights(model, cosmo, a, ratio)
    B = _reduced_shot_covariance(obs.shot, weights)
    all(isfinite, B) || return -Inf
    factor = try
        cholesky(B + I)
    catch err
        err isa PosDefException || rethrow()
        return -Inf
    end
    projected = likelihood.projected
    y = projected.data - GWBackground._contract_intensity(projected.nodes, a)
    norm2 = _residual_norm2(likelihood.mean, a) + sum(abs2, factor.L \ y)
    return -0.5 * (norm2 + logdet(factor) + likelihood.normalization)
end

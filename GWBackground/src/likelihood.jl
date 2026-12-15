abstract type _AbstractLikelihood end

struct _DirectLikelihood{
        C <: CrossCorrelationModel, V <: AbstractVector{Float64},
    } <: _AbstractLikelihood
    correlation::C
    data::V
end

function _counted_data(correlation::CrossCorrelationModel, X::AbstractMatrix{<:Real})
    x = convert(Vector{Float64}, cross_correlation_vector(correlation, X))
    all(isfinite, x) ||
        throw(ArgumentError("cross-correlation data must be finite on all counted entries"))
    return x
end

_direct_likelihood(correlation::CrossCorrelationModel, X::AbstractMatrix{<:Real}) =
    _DirectLikelihood(correlation, _counted_data(correlation, X))

_build_likelihood(correlation::CrossCorrelationModel, x::Vector{Float64}) =
    _DirectLikelihood(correlation, x)

"""
    likelihood(correlation::CrossCorrelationModel, X::AbstractMatrix{<:Real})

Bind a `(npair, nfreq)` cross-correlation data matrix `X` to `correlation` and return a
reusable likelihood object supporting `loglikelihood(ℒ, Λ)`.
"""
likelihood(correlation::CrossCorrelationModel, X::AbstractMatrix{<:Real}) =
    _build_likelihood(correlation, _counted_data(correlation, X))

Distributions.loglikelihood(ℒ::_AbstractLikelihood, Λ::NamedTuple) =
    _evaluate_likelihood(ℒ, Λ).loglikelihood

function _evaluate_correlation(
        correlation::CrossCorrelationModel{<:Any, _NoShotNoise},
        Λ::NamedTuple
    )
    spectrum = spectral_density(correlation.background, Λ)
    return (;
        spectrum,
        shot = nothing,
        total_merger_rate = nothing,
        importance_relative_ess = nothing,
    )
end

function _evaluate_correlation(
        correlation::CrossCorrelationModel{<:_PreparedCompactBinaryBackground, <:_FixedShotNoise},
        Λ::NamedTuple
    )
    return _evaluate_catalog(correlation, Λ, Val(false))
end

function _evaluate_correlation(
        correlation::CrossCorrelationModel{<:_PreparedCompactBinaryBackground, _NoShotNoise},
        Λ::NamedTuple
    )
    return _evaluate_catalog(correlation, Λ, Val(false))
end

function _evaluate_correlation(
        correlation::CrossCorrelationModel{<:_PreparedCompactBinaryBackground, _FullShotNoise},
        Λ::NamedTuple
    )
    return _evaluate_catalog(correlation, Λ, Val(true))
end

function _evaluate_catalog(correlation, Λ, need_second_moment)
    moments, ess = _catalog_moments(correlation.background, Λ, need_second_moment; strict = false)
    return (;
        spectrum = moments.spectral_density,
        shot = moments.intensity_second_moment,
        total_merger_rate = moments.total_merger_rate,
        importance_relative_ess = ess,
    )
end

function _evaluate_correlation(
        correlation::CrossCorrelationModel{
            <:_PreparedCompactBinaryBackground, _ProjectedShotNoise,
        },
        Λ::NamedTuple
    )
    bg = correlation.background.background
    shot = correlation.shot
    cosmo, rate, ratio, kernel = _kernel_state(bg, Λ)
    weights = _second_moment_weights(bg, cosmo, kernel, ratio)
    reduced = _reduced_shot_covariance(shot, weights)
    spectrum = _contract_intensity(shot.mean_nodes, kernel)
    merger_rate = _total_merger_rate(bg, cosmo, rate)
    ess = _relative_ess(bg.weighting, nothing; strict = false)
    return (;
        spectrum,
        shot = reduced,
        total_merger_rate = merger_rate,
        importance_relative_ess = ess,
    )
end

function _direct_loglikelihood(
        correlation::CrossCorrelationModel{<:Any, _NoShotNoise},
        residual,
        ::Nothing
    )
    diag_var = correlation.variance.diag
    sqmahal = sum(abs2.(residual) ./ diag_var)
    logdetcov = sum(log, diag_var)
    return -(length(residual) * log(2π) + logdetcov + sqmahal) / 2
end

function _direct_loglikelihood(
        correlation::CrossCorrelationModel{<:Any, <:_FixedShotNoise},
        residual,
        ::Nothing
    )
    Σ = correlation.shot.covariance
    sqmahal = sum(abs2, Σ.chol.L \ residual)
    return -(length(residual) * log(2π) + logdet(Σ) + sqmahal) / 2
end

function _direct_loglikelihood(
        correlation::CrossCorrelationModel{<:Any, _FullShotNoise},
        residual,
        moment::AbstractMatrix{<:Real}
    )
    cov = _full_covariance(correlation, moment)
    all(isfinite, cov) || return -Inf
    factor = cholesky(cov; check = false)
    issuccess(factor) || return -Inf
    sqmahal = sum(abs2, factor.L \ residual)
    return -(length(residual) * log(2π) + logdet(factor) + sqmahal) / 2
end

function _direct_loglikelihood(
        correlation::CrossCorrelationModel{<:Any, _ProjectedShotNoise},
        residual,
        reduced::Symmetric
    )
    all(isfinite, reduced) || return -Inf
    factor = cholesky(reduced + I; check = false)
    issuccess(factor) || return -Inf
    shot = correlation.shot
    x = residual ./ shot.detector_std
    y = _contract_intensity(transpose(shot.basis), x)
    complement = x - _contract_intensity(shot.basis, y)
    sqmahal = sum(abs2, complement) + sum(abs2, factor.L \ y)
    logdetcov = shot.detector_logdet + logdet(factor)
    return -(length(residual) * log(2π) + logdetcov + sqmahal) / 2
end

function _evaluate_likelihood(ℒ::_DirectLikelihood, Λ::NamedTuple)
    correlation = ℒ.correlation
    eval = _evaluate_correlation(correlation, Λ)
    μ = _mean_cross_power(correlation, eval.spectrum)
    ess = eval.importance_relative_ess
    score = if all(isfinite, μ) && (ess === nothing || isfinite(ess))
        _direct_loglikelihood(correlation, ℒ.data .- μ, eval.shot)
    else
        -Inf
    end
    return (;
        loglikelihood = isfinite(score) ? score : -Inf,
        total_merger_rate = eval.total_merger_rate,
        importance_relative_ess = ess,
    )
end

"""
    amplitude_weights(correlation::CrossCorrelationModel, Λ::NamedTuple)

Inverse-variance weights for an overall amplitude under detector noise alone (`ShotNoise.None()`).
"""
function amplitude_weights(
        correlation::CrossCorrelationModel{<:Any, _NoShotNoise}, Λ::NamedTuple
    )
    μ = _mean_cross_power(correlation, spectral_density(correlation.background, Λ))
    projected = correlation.variance \ μ
    return projected ./ dot(projected, μ)
end

"""`w · observed` for one flattened realization."""
function amplitude_estimate(weights::AbstractVector{<:Real}, observed::AbstractVector{<:Real})
    return dot(weights, observed)
end

"""`wᵀ Σ w`."""
function amplitude_variance(weights::AbstractVector{<:Real}, covariance::AbstractMatrix{<:Real})
    return dot(weights, covariance * weights)
end

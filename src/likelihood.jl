abstract type _AbstractLikelihood end

struct _DirectLikelihood{C <: _CrossCorrelationFamily, V <: AbstractVector{Float64}} <:
    _AbstractLikelihood
    family::C
    data::V
end

function _counted_data(family::_CrossCorrelationFamily, X::AbstractMatrix{<:Real})
    x = convert(Vector{Float64}, cross_correlation_vector(family, X))
    all(isfinite, x) ||
        throw(ArgumentError("cross-correlation data must be finite on all counted entries"))
    return x
end

_direct_likelihood(
    family::_CrossCorrelationFamily,
    X::AbstractMatrix{<:Real},
) = _DirectLikelihood(family, _counted_data(family, X))

_build_likelihood(family::_CrossCorrelationFamily, x::Vector{Float64}) = _DirectLikelihood(
    family,
    x,
)

"""
    likelihood(family, measurement::CrossCorrelationMeasurement)
    likelihood(family, X::AbstractMatrix{<:Real})

Bind data to a Gaussian `family` from [`distribution`](@ref) and return a reusable
likelihood object supporting `loglikelihood(ℒ, Λ)`.

A full [`CrossCorrelationMeasurement`](@ref) must carry exactly the estimator's detector
pairs, in order, and frequency bands (`ArgumentError` otherwise); its matrix is then bound
as `X`. Select a sub-network with [`select_network`](@ref) first. Segment counts are metadata and do not enter the
likelihood. A `(npair, nfreq)` matrix `X` must follow [`detector_pairs`](@ref) order of the
estimator's network; only its counted entries are used and they must be finite. Families predicted with
[`MonteCarlo`](@ref) are compressed automatically except for [`FullShotNoise`](@ref) and [`SegmentedShotNoise`](@ref).
"""
function likelihood(family::_CrossCorrelationFamily, m::CrossCorrelationMeasurement)
    m.pairs == family.pairs ||
        throw(ArgumentError(
            "measurement detector pairs $(m.pairs) must match the family's $(family.pairs)",
        ))
    m.bands == family.bands ||
        throw(ArgumentError("measurement frequency bands must match the estimator's bands"))
    return likelihood(family, m.X)
end

likelihood(family::_CrossCorrelationFamily, X::AbstractMatrix{<:Real}) = _build_likelihood(
    family,
    _counted_data(family, X),
)

Distributions.loglikelihood(ℒ::_AbstractLikelihood, Λ::NamedTuple) = _evaluate_likelihood(
    ℒ,
    Λ,
).loglikelihood

# Prediction, shot-noise term and diagnostics for one direct likelihood evaluation. The
# shot-noise term is the second moment, or the reduced covariance for projected noise.
function _evaluate_correlation(::_PreparedShotNoise, family, Λ::NamedTuple)
    prediction = _evaluate(family.prediction, Λ)
    return (;
        spectrum = prediction.strain_psd,
        shot = prediction.intensity_second_moment_rate,
        prediction.observer_merger_rate,
        prediction.importance_relative_ess,
    )
end

function _evaluate_correlation(shot::_PreparedProjectedShotNoise, family, Λ::NamedTuple)
    prediction = _projected_prediction(shot, family.prediction.solver, Λ)
    return (;
        spectrum = prediction.strain_psd,
        shot = prediction.reduced,
        prediction.observer_merger_rate,
        importance_relative_ess = 1.0,
    )
end

function _direct_loglikelihood(::_PreparedNoShotNoise, family, residual, ::Nothing)
    diag_var = family.variance.diag
    sqmahal = sum(abs2.(residual) ./ diag_var)
    logdetcov = sum(log, diag_var)
    return -(length(residual) * log(2π) + logdetcov + sqmahal) / 2
end

function _direct_loglikelihood(shot::_PreparedFixedShotNoise, family, residual, ::Nothing)
    Σ = shot.covariance
    sqmahal = sum(abs2, Σ.chol.L \ residual)
    return -(length(residual) * log(2π) + logdet(Σ) + sqmahal) / 2
end

function _direct_loglikelihood(
    shot::_PreparedFullShotNoise,
    family,
    residual,
    moment::AbstractMatrix{<:Real},
)
    cov = _full_covariance(shot, family, moment)
    all(isfinite, cov) || return -Inf
    factor = cholesky(cov; check = false)
    issuccess(factor) || return -Inf
    sqmahal = sum(abs2, factor.L \ residual)
    return -(length(residual) * log(2π) + logdet(factor) + sqmahal) / 2
end

function _direct_loglikelihood(
    shot::_PreparedProjectedShotNoise,
    family,
    residual,
    reduced::Symmetric,
)
    all(isfinite, reduced) || return -Inf
    factor = cholesky(reduced + I; check = false)
    issuccess(factor) || return -Inf
    return _projected_logpdf(shot, factor, residual)
end

function _evaluate_likelihood(ℒ::_DirectLikelihood, Λ::NamedTuple)
    family = ℒ.family
    eval = _evaluate_correlation(family.shot, family, Λ)
    μ = _mean_pair_correlation(family, eval.spectrum)
    ess = eval.importance_relative_ess
    score = if all(isfinite, μ) && (ess === nothing || isfinite(ess))
        _direct_loglikelihood(family.shot, family, ℒ.data .- μ, eval.shot)
    else
        -Inf
    end
    return (;
        loglikelihood = isfinite(score) ? score : -Inf,
        observer_merger_rate = eval.observer_merger_rate,
        importance_relative_ess = ess,
    )
end

"""
    amplitude_weights(family, Λ::NamedTuple)
    amplitude_weights(μ::AbstractVector, Σ::AbstractMatrix)

Minimum-variance weights `w = Σ⁻¹μ / (μᵀΣ⁻¹μ)` for an overall amplitude, normalized to unit
response `wᵀμ = 1`. The family method uses the mean and covariance of `family(Λ)` for every
shot-noise strategy: diagonal division for [`NoShotNoise`](@ref), a dense solve for
[`FullShotNoise`](@ref) and [`SegmentedShotNoise`](@ref), the cached factor for
[`FixedShotNoise`](@ref) and a reduced solve in the whitened basis for
[`ProjectedShotNoise`](@ref), which never rebuilds the dense covariance. The matrix method
reuses an already computed mean and covariance. The amplitude estimate from a data vector `x`
is `dot(w, x)`, with variance `dot(w, Σ, w)`.

Throws an `ArgumentError` when the response `μᵀΣ⁻¹μ` is zero or not finite, and a
`DimensionMismatch` when `μ` and `Σ` disagree in size.
"""
amplitude_weights(family::_CrossCorrelationFamily, Λ::NamedTuple) = _amplitude_weights(
    family.shot,
    family,
    Λ,
)

_amplitude_weights(::_PreparedShotNoise, family, Λ::NamedTuple) = _amplitude_weights(family(
    Λ,
))

function _amplitude_weights(shot::_PreparedFixedShotNoise, family, Λ::NamedTuple)
    μ = _mean_pair_correlation(family, family.prediction(Λ))
    return _normalized_weights(μ, shot.covariance \ μ)
end

function amplitude_weights(μ::AbstractVector{<:Real}, Σ::AbstractMatrix{<:Real})
    size(Σ) == (length(μ), length(μ)) ||
        throw(DimensionMismatch(
            "covariance must be $(length(μ)) × $(length(μ)) to match the mean",
        ))
    return _normalized_weights(μ, Σ \ μ)
end

_amplitude_weights(d::MvNormal) = _normalized_weights(mean(d), d.Σ \ mean(d))

# Σ = D (I + B R Bᵀ) D with orthonormal `B`, so Σ⁻¹μ = D⁻¹ (m - B (y - (I + R)⁻¹ y)) for
# m = D⁻¹μ and y = Bᵀm.
function _amplitude_weights(d::_ProjectedNormal)
    (; basis, detector_std) = d.shot
    m = d.μ ./ detector_std
    y = _matvec(transpose(basis), m)
    solved = m - _matvec(basis, y - d.factor \ y)
    return _normalized_weights(d.μ, solved ./ detector_std)
end

function _normalized_weights(μ::AbstractVector, solved::AbstractVector)
    response = dot(μ, solved)
    isfinite(response) && !iszero(response) ||
        throw(ArgumentError("amplitude response μᵀΣ⁻¹μ must be finite and nonzero"))
    return solved ./ response
end

# Public shot-noise strategies (`AbstractShotNoise`) and their prepared representations
# (`_PreparedShotNoise`), shared across family construction and likelihood evaluation.

"""
    AbstractShotNoise

Supertype of the catalog shot-noise strategies accepted by [`distribution`](@ref):
[`NoShotNoise`](@ref), [`FullShotNoise`](@ref), [`FixedShotNoise`](@ref),
[`ProjectedShotNoise`](@ref), and [`SegmentedShotNoise`](@ref).
"""
abstract type AbstractShotNoise end

"""
    NoShotNoise()

Ignore catalog shot noise; include detector noise only.
"""
struct NoShotNoise <: AbstractShotNoise end

"""
    FullShotNoise()

Evaluate the full population-dependent shot covariance at every proposal.

Uneven time weighting requires [`MonteCarlo`](@ref) for [`FullShotNoise`](@ref),
[`FixedShotNoise`](@ref), and [`ProjectedShotNoise`](@ref).
"""
struct FullShotNoise <: AbstractShotNoise end

"""
    SegmentedShotNoise(; lags = :all)

Shot covariance for contiguous rectangular segments. `lags = :all` includes correlations
across segments and accounts for the finite observation. `lags = :zero` treats segments
as independent. Intermediate cutoffs can make the covariance indefinite.

Each source contributes at the instant it crosses a frequency, and crossings are uniform in
time within a frequency bin. The crossing-time model is set with the `time_to_coalescence`
keyword of [`distribution`](@ref). Requires the [`MonteCarlo`](@ref) background and an
estimator with `TophatWindow()` and no overlap.
"""
struct SegmentedShotNoise <: AbstractShotNoise
    lags::Symbol

    function SegmentedShotNoise(; lags::Symbol = :all)
        lags in (:all, :zero) || throw(ArgumentError("lags must be :all or :zero"))
        return new(lags)
    end
end

"""
    FixedShotNoise(Λ₀::NamedTuple)

Evaluate and factorize the detector-plus-shot covariance at `Λ₀`.
The mean continues to vary with the population.
"""
struct FixedShotNoise{P <: NamedTuple} <: AbstractShotNoise
    fiducials::P
end

"""
    ProjectedShotNoise(Λ₀::NamedTuple; rank = 40)

Project the population-dependent covariance onto the leading `rank` modes of
the detector-whitened shot covariance at `Λ₀`. Requires the [`MonteCarlo`](@ref)
background and `1 <= rank <= N`.
"""
struct ProjectedShotNoise{P <: NamedTuple} <: AbstractShotNoise
    fiducials::P
    rank::Int
end

function ProjectedShotNoise(fiducials::NamedTuple; rank = 40)
    rank isa Integer || throw(ArgumentError("projection rank must be an integer"))
    return ProjectedShotNoise(fiducials, Int(rank))
end

# Prepared shot-noise state held inside `_CrossCorrelationFamily`. Subtypes of
# `_CompressibleShotNoise` support QR compression of the mean for `MonteCarlo` catalogs.
abstract type _PreparedShotNoise end
abstract type _CompressibleShotNoise <: _PreparedShotNoise end

struct _PreparedNoShotNoise <: _CompressibleShotNoise end

struct _PreparedFullShotNoise <: _PreparedShotNoise
    duration::Float64
    connected::Array{Float64, 4}
end

struct _PreparedFixedShotNoise{T <: Real, P <: PDMat{T}} <: _CompressibleShotNoise
    covariance::P
    shot_diagonal::Vector{T}
end

struct _PreparedProjectedShotNoise <: _CompressibleShotNoise
    basis::Matrix{Float64}
    nodes::Matrix{Float64}
    detector_std::Vector{Float64}
    detector_logdet::Float64
end

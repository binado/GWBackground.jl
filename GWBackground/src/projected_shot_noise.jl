_mean_spectrum_nodes(prepared::_PreparedCompactBinaryBackground) = INCLINATION_MEAN .*
    prepared.node_intensity

function _reduced_shot_covariance(shot, weights)
    r = size(shot.basis, 2)
    return Symmetric(reshape(_contract_intensity(shot.nodes, weights), r, r))
end

function _dense_projected_shot(basis, std, reduced)
    scaled = std .* basis
    return Symmetric(scaled * reduced * transpose(scaled))
end

# Only the methods the package uses are defined: logpdf, rand and the first two moments.
struct _ProjectedNormal{M <: AbstractVector, B <: Symmetric, F <: Cholesky} <:
    ContinuousMultivariateDistribution
    μ::M
    reduced::B
    factor::F
    basis::Matrix{Float64}
    detector_std::Vector{Float64}
    detector_logdet::Float64
end

Base.length(d::_ProjectedNormal) = length(d.μ)
Distributions.mean(d::_ProjectedNormal) = d.μ

function Distributions.cov(d::_ProjectedNormal)
    shot = _dense_projected_shot(d.basis, d.detector_std, d.reduced)
    return Symmetric(shot + Diagonal(abs2.(d.detector_std)))
end

function Distributions.var(d::_ProjectedNormal)
    whitened_shot = vec(sum(d.basis .* (d.basis * d.reduced); dims = 2))
    return abs2.(d.detector_std) .* (1 .+ whitened_shot)
end

function Distributions._logpdf(d::_ProjectedNormal, data::AbstractVector{<:Real})
    x = (data .- d.μ) ./ d.detector_std
    y = _contract_intensity(transpose(d.basis), x)
    complement = x - _contract_intensity(d.basis, y)
    sqmahal = sum(abs2, complement) + sum(abs2, d.factor.L \ y)
    logdetcov = d.detector_logdet + logdet(d.factor)
    return -(length(d) * log(2π) + logdetcov + sqmahal) / 2
end

function Distributions._rand!(rng::AbstractRNG, d::_ProjectedNormal, x::AbstractVector)
    for i in eachindex(x)
        x[i] = randn(rng, eltype(x))
    end
    y = transpose(d.basis) * x
    x .+= d.basis * (d.factor.L * y - y)
    @. x = d.μ + d.detector_std * x
    return x
end

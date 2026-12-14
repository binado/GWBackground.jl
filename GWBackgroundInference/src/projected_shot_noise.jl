function _prepare_shot_noise(
        strategy::ShotNoise.Projected, detector, network, frequencies, sky, observation_time
    )
    model = strategy.model
    model.weighting isa GWBackground._UniformContraction ||
        throw(ArgumentError("ShotNoise.Projected requires a catalog with UniformWeights()"))
    model.frequencies == frequencies ||
        throw(ArgumentError("ShotNoise.Projected requires the same observed frequencies as its catalog model"))
    n = length(detector.index)
    r = strategy.rank
    1 <= r <= n || throw(ArgumentError("projection rank must be between 1 and $n, got $r"))

    full = _prepare_shot_noise(ShotNoise.Full(), detector, network, frequencies, sky, observation_time)
    overlap = full.shot.overlaps.connected
    std = sqrt.(detector.variance.diag)
    whitening = inv.(std)
    gram = GWBackground._gram(model.weighting, model, nothing)
    cosmo, _, ratio, kernel = GWBackground._kernel_state(model, strategy.fiducials)
    weights = GWBackground._second_moment_weights(model, cosmo, kernel, ratio)
    moment = GWBackground._second_moment_from_gram(model, gram, weights)
    scratch = _catalog_covariance(full, moment, overlap)
    scratch .*= whitening .* transpose(whitening)
    all(isfinite, scratch) || throw(ArgumentError("fiducial whitened shot covariance must be finite"))
    modes = eigen!(Symmetric(scratch), (n - r + 1):n)
    basis = reverse(modes.vectors; dims = 2)

    # Project each node in the same counted pair-major coordinates and reuse the
    # large work arrays. Columns hold vectorized r × r matrices.
    nodes = Matrix{Float64}(undef, r^2, length(weights))
    applied = similar(basis)
    for node in eachindex(weights)
        fill!(moment, 0)
        GWBackground._add_node_second_moment!(moment, model, gram, node, INCLINATION_RAW_SECOND_MOMENT)
        _catalog_covariance!(scratch, full, moment, overlap)
        scratch .*= whitening .* transpose(whitening)
        mul!(applied, scratch, basis)
        mul!(reshape(view(nodes, :, node), r, r), transpose(basis), applied)
    end

    shot = ProjectedShotNoise(model, basis, nodes, _mean_spectrum_nodes(model), std, sum(log, detector.variance.diag))
    return DetectorAndShotNoise(detector, shot)
end

# Reduced moments belong to the specific prepared basis that produced them.
struct _ProjectedMoments{S <: AbstractVector, M <: Symmetric, R <: Real}
    spectral_density::S
    shot_covariance::M
    total_merger_rate::R
    basis::Matrix{Float64}
end

_mean_spectrum_nodes(model) = INCLINATION_MEAN .*
    GWBackground._node_intensity(model, GWBackground._mean_intensity(model.weighting, model, nothing))

function _check_projected_model(shot::ProjectedShotNoise, model)
    model === shot.model || throw(ArgumentError("use the same catalog model that prepared ShotNoise.Projected"))
    return nothing
end

function _reduced_shot_covariance(shot::ProjectedShotNoise, weights)
    r = size(shot.basis, 2)
    return Symmetric(reshape(GWBackground._contract_intensity(shot.nodes, weights), r, r))
end

function _evaluate(model::AbstractBackgroundModel, Λ, obs::DetectorAndShotNoise{<:ProjectedShotNoise}; strict = true)
    shot = obs.shot
    _check_projected_model(shot, model)

    cosmo, rate, ratio, kernel = GWBackground._kernel_state(shot.model, Λ)
    weights = GWBackground._second_moment_weights(shot.model, cosmo, kernel, ratio)
    reduced = _reduced_shot_covariance(shot, weights)
    spectrum = GWBackground._contract_intensity(shot.mean_nodes, kernel)
    merger_rate = GWBackground._total_merger_rate(shot.model, cosmo, rate)
    ess = GWBackground._relative_ess(shot.model.weighting, nothing; strict)
    return _ProjectedMoments(spectrum, reduced, merger_rate, shot.basis), ess
end

_finite_moments(m::_ProjectedMoments) = all(isfinite, m.spectral_density) && all(isfinite, m.shot_covariance)

function mean_cross_power(obs::DetectorAndShotNoise{<:ProjectedShotNoise}, m::_ProjectedMoments)
    obs.shot.basis === m.basis || throw(ArgumentError("projected moments belong to a different observation"))
    return _mean_cross_power(obs.detector, m.spectral_density)
end

function _dense_projected_shot(basis, std, reduced)
    scaled = std .* basis
    return Symmetric(scaled * reduced * transpose(scaled))
end

function covariance_components(obs::DetectorAndShotNoise{<:ProjectedShotNoise}, m::_ProjectedMoments)
    obs.shot.basis === m.basis || throw(ArgumentError("projected moments belong to a different observation"))
    shot = _dense_projected_shot(m.basis, obs.shot.detector_std, m.shot_covariance)
    return (; detector = obs.detector.variance, shot)
end

function covariance(obs::DetectorAndShotNoise{<:ProjectedShotNoise}, m::_ProjectedMoments)
    components = covariance_components(obs, m)
    return Symmetric(components.shot + components.detector)
end

struct _ProjectedNormal{M <: AbstractVector, B <: Symmetric, F <: Cholesky} <: AbstractMvNormal
    μ::M
    reduced::B
    factor::F
    basis::Matrix{Float64}
    detector_std::Vector{Float64}
    detector_logdet::Float64
end

function distribution(obs::DetectorAndShotNoise{<:ProjectedShotNoise}, m::_ProjectedMoments)
    μ = mean_cross_power(obs, m)
    factor = cholesky(m.shot_covariance + I)
    return _ProjectedNormal(μ, m.shot_covariance, factor, m.basis, obs.shot.detector_std, obs.shot.detector_logdet)
end

Base.length(d::_ProjectedNormal) = length(d.μ)
Base.eltype(::Type{_ProjectedNormal{M, B, F}}) where {M, B, F} = promote_type(eltype(M), eltype(B))
Distributions.partype(d::_ProjectedNormal) = eltype(d)
Distributions.mean(d::_ProjectedNormal) = d.μ
Distributions.logdetcov(d::_ProjectedNormal) = d.detector_logdet + logdet(d.factor)

function Distributions.cov(d::_ProjectedNormal)
    shot = _dense_projected_shot(d.basis, d.detector_std, d.reduced)
    return Symmetric(shot + Diagonal(abs2.(d.detector_std)))
end

function Distributions.var(d::_ProjectedNormal)
    whitened_shot = vec(sum(d.basis .* (d.basis * d.reduced); dims = 2))
    return abs2.(d.detector_std) .* (1 .+ whitened_shot)
end

Distributions.invcov(d::_ProjectedNormal) = inv(Distributions.cov(d))

function Distributions.sqmahal(d::_ProjectedNormal, data::AbstractVector)
    x = (data .- d.μ) ./ d.detector_std
    y = GWBackground._contract_intensity(transpose(d.basis), x)
    complement = x - GWBackground._contract_intensity(d.basis, y)
    return sum(abs2, complement) + sum(abs2, d.factor.L \ y)
end

function Distributions.sqmahal!(result::AbstractVector, d::_ProjectedNormal, data::AbstractMatrix)
    for column in axes(data, 2)
        result[column] = Distributions.sqmahal(d, view(data, :, column))
    end
    return result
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

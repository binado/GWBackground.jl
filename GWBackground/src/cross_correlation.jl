struct _NoShotNoise end

struct _FullShotNoise
    duration::Float64
    connected::Array{Float64, 4}
end

struct _CrossCorrelationFixedShotNoise{T <: Real, P <: PDMat{T}}
    covariance::P
    shot_diagonal::Vector{T}
end

struct _CrossCorrelationProjectedShotNoise
    basis::Matrix{Float64}
    nodes::Matrix{Float64}
    mean_nodes::Matrix{Float64}
    detector_std::Vector{Float64}
    detector_logdet::Float64
end

"""
    CrossCorrelationModel(
        background::AbstractBackground,
        network::Network,
        frequencies;
        observation_time::Real,
        mask = nothing,
        shot_noise = ShotNoise.None(),
        sky = nothing,
    )

Bind a background model, detector network, frequency grid, observation time (in Julian
years), analysis mask, and shot-noise strategy into a reusable Gaussian cross-correlation
likelihood model.

Counted `(pair, frequency)` entries are those with finite detector noise that are kept by
`mask` (`nothing`, a `Bool` vector of length `F`, or a `Bool` matrix of size `(P, F)` in
[`detector_pairs`](@ref) order), stored in pair-major order (pair outermost, frequency
innermost). Convert a `(P, F)` data matrix to a counted vector with
[`cross_correlation_vector`](@ref).

`shot_noise` selects `ShotNoise.None()`, `ShotNoise.Full()`, `ShotNoise.Fixed(Λ₀)`, or
`ShotNoise.Projected(Λ₀; rank = 40)`. All non-`None` options require `sky isa SkySample`
and a background supporting [`intensity_second_moment`](@ref)
([`CompactBinaryBackground`](@ref)); `ShotNoise.Projected` additionally requires
[`UniformWeights`](@ref) and `1 <= rank <= N`.
"""
struct CrossCorrelationModel{B, S}
    background::B
    frequencies::Vector{Float64}
    overlap::Matrix{Float64}
    analysis_mask::BitMatrix
    index::Vector{Int}
    variance::Diagonal{Float64, Vector{Float64}}
    shot::S
end

_validate_shot_noise(::ShotNoise.None, ::AbstractBackground, ::Any, ::Int) = nothing

function _validate_shot_noise(
        ::Union{ShotNoise.Full, ShotNoise.Fixed}, background::AbstractBackground, sky, ::Int
    )
    sky isa SkySample || throw(ArgumentError("shot noise requires a SkySample via `sky`"))
    background isa CompactBinaryBackground || throw(
        ArgumentError(
            "shot noise requires a background supporting intensity_second_moment (CompactBinaryBackground)"
        )
    )
    return nothing
end

function _validate_shot_noise(
        strategy::ShotNoise.Projected, background::AbstractBackground, sky, n::Int
    )
    sky isa SkySample || throw(ArgumentError("shot noise requires a SkySample via `sky`"))
    background isa CompactBinaryBackground || throw(
        ArgumentError(
            "shot noise requires a background supporting intensity_second_moment (CompactBinaryBackground)"
        )
    )
    background.weighting isa _UniformContraction ||
        throw(ArgumentError("ShotNoise.Projected requires a CompactBinaryBackground with UniformWeights()"))
    r = strategy.rank
    1 <= r <= n || throw(ArgumentError("projection rank must be between 1 and $n, got $r"))
    return nothing
end

_need_gram(::ShotNoise.None) = Val(false)
_need_gram(::ShotNoise.Full) = Val(true)
_need_gram(::ShotNoise.Fixed) = Val(false)
_need_gram(::ShotNoise.Projected) = Val(true)

function _connected_stokes_overlap(network, frequencies, sky)
    stokes = stokes_overlap_reduction_functions(network, frequencies, sky)
    connected = stokes.II
    @. connected = connected + (stokes.QQ + stokes.UU) / 71 + (69 / 71) * stokes.VV
    return connected
end

function _cc_catalog_covariance!(cov, index, nfreq, duration, overlap, moment)
    scale = NORMALIZED_ORF_SCALE^2 / duration
    @inbounds for (column, flat_column) in enumerate(index)
        other, other_bin = fldmod1(flat_column, nfreq)
        for (row, flat_row) in enumerate(index)
            pair, bin = fldmod1(flat_row, nfreq)
            cov[row, column] = scale * overlap[pair, bin, other, other_bin] * moment[bin, other_bin]
        end
    end
    return cov
end

function _cc_catalog_covariance(index, nfreq, duration, overlap, moment::AbstractMatrix)
    size(moment) == (nfreq, nfreq) ||
        throw(DimensionMismatch("intensity second moment must match the frequency grid"))
    T = promote_type(Float64, eltype(moment))
    n = length(index)
    cov = Matrix{T}(undef, n, n)
    return _cc_catalog_covariance!(cov, index, nfreq, duration, overlap, moment)
end

function _prepare_cc_shot_noise(
        ::ShotNoise.None, ::AbstractBackground, ::Any, ::Any, ::Any, ::Any, ::Any, ::Any, ::Any
    )
    return _NoShotNoise()
end

function _prepare_cc_shot_noise(
        ::ShotNoise.Full, ::AbstractBackground, ::Any, network, frequencies, sky, observation_time, ::Any, ::Any
    )
    return _FullShotNoise(year_to_second(observation_time), _connected_stokes_overlap(network, frequencies, sky))
end

function _prepare_cc_shot_noise(
        strategy::ShotNoise.Fixed,
        background::CompactBinaryBackground,
        ::Any,
        network,
        frequencies,
        sky,
        observation_time,
        index,
        variance
    )
    overlap = _connected_stokes_overlap(network, frequencies, sky)
    moment = intensity_second_moment(background, frequencies, strategy.fiducials)
    shot_cov = _cc_catalog_covariance(
        index, length(frequencies), year_to_second(observation_time), overlap, moment
    )
    shot_diagonal = diag(shot_cov)
    shot_cov[diagind(shot_cov)] .+= variance.diag
    Σ = PDMat(Symmetric(shot_cov))
    return _CrossCorrelationFixedShotNoise(Σ, shot_diagonal)
end

function _prepare_cc_shot_noise(
        strategy::ShotNoise.Projected,
        background::CompactBinaryBackground,
        prepared::_PreparedCompactBinaryBackground,
        network,
        frequencies,
        sky,
        observation_time,
        index,
        variance
    )
    n = length(index)
    r = strategy.rank
    nfreq = length(frequencies)
    duration = year_to_second(observation_time)
    overlap = _connected_stokes_overlap(network, frequencies, sky)
    std = sqrt.(variance.diag)
    whitening = inv.(std)

    gram = _gram(prepared, nothing)
    cosmo, _, ratio, kernel = _kernel_state(background, strategy.fiducials)
    weights = _second_moment_weights(background, cosmo, kernel, ratio)
    moment = _second_moment_from_gram(prepared, gram, weights)
    scratch = _cc_catalog_covariance(index, nfreq, duration, overlap, moment)
    scratch .*= whitening .* transpose(whitening)
    all(isfinite, scratch) || throw(ArgumentError("fiducial whitened shot covariance must be finite"))
    modes = eigen!(Symmetric(scratch), (n - r + 1):n)
    basis = reverse(modes.vectors; dims = 2)

    nodes = Matrix{Float64}(undef, r^2, length(weights))
    applied = similar(basis)
    for node in eachindex(weights)
        fill!(moment, 0)
        _add_node_second_moment!(moment, prepared, gram, node, INCLINATION_RAW_SECOND_MOMENT)
        _cc_catalog_covariance!(scratch, index, nfreq, duration, overlap, moment)
        scratch .*= whitening .* transpose(whitening)
        mul!(applied, scratch, basis)
        mul!(reshape(view(nodes, :, node), r, r), transpose(basis), applied)
    end

    return _CrossCorrelationProjectedShotNoise(
        basis, nodes, _mean_spectrum_nodes(prepared), std, sum(log, variance.diag)
    )
end

function CrossCorrelationModel(
        background::AbstractBackground,
        network::Network,
        frequencies;
        observation_time::Real,
        mask = nothing,
        shot_noise = ShotNoise.None(),
        sky = nothing
    )
    observation_time > 0 || throw(ArgumentError("observation_time must be positive"))
    pair_list = detector_pairs(network)
    isempty(pair_list) &&
        throw(ArgumentError("likelihood requires at least two detectors"))
    freq_vec = Float64.(collect(frequencies))
    npair = length(pair_list)
    nfreq = length(freq_vec)

    overlap = Matrix{Float64}(undef, npair, nfreq)
    for (i, (first, second)) in enumerate(pair_list)
        overlap[i, :] = overlap_reduction_function(
            network[first].detector, network[second].detector, freq_vec
        )
    end
    sigma = cross_correlation_standard_deviation(network, freq_vec; observation_time)
    any(isnan, sigma) && throw(
        ArgumentError(
            "pair noise standard deviations must not be NaN; check the detector PSDs over " *
                "the frequency grid"
        )
    )
    counted = isfinite.(sigma) .& _pair_mask(mask, npair, nfreq)
    any(counted) || throw(ArgumentError("no pair has a finite noise level in the analysis band"))
    all(>(0), sigma[counted]) ||
        throw(ArgumentError("pair noise standard deviations must be positive"))

    index = findall(vec(permutedims(counted)))
    variance = Diagonal(vec(permutedims(sigma))[index] .^ 2)

    _validate_shot_noise(shot_noise, background, sky, length(index))
    prepared = _prepare_background(background, freq_vec; need_gram = _need_gram(shot_noise))
    shot = _prepare_cc_shot_noise(
        shot_noise, background, prepared, network, freq_vec, sky, observation_time, index, variance
    )
    return CrossCorrelationModel(prepared, freq_vec, overlap, counted, index, variance, shot)
end

"""
    analysis_mask(correlation::CrossCorrelationModel) -> BitMatrix

The `(npair, nfreq)` matrix of entries counted in the data vector of `correlation`.
"""
analysis_mask(correlation::CrossCorrelationModel) = copy(correlation.analysis_mask)

"""
    cross_correlation_vector(correlation::CrossCorrelationModel, X::AbstractMatrix{<:Real}) -> Vector

Extract the counted entries of a `(npair, nfreq)` cross-correlation matrix in the
pair-major order of `correlation`.
"""
function cross_correlation_vector(
        correlation::CrossCorrelationModel, X::AbstractMatrix{<:Real}
    )
    size(X) == size(correlation.analysis_mask) || throw(
        DimensionMismatch(
            "cross-correlation matrix must be (npair, nfreq) = $(size(correlation.analysis_mask))"
        )
    )
    return vec(permutedims(X))[correlation.index]
end

"""
    expected_cross_correlation(correlation::CrossCorrelationModel, Λ::NamedTuple) -> Matrix
    expected_cross_correlation(correlation::CrossCorrelationModel)

Expected `(npair, nfreq)` cross-correlation matrix ``\\Gamma_{ab}(f) S_h(f \\mid \\Lambda)``
on the bound frequency grid. The one-argument form returns a reusable callable `Λ -> ...`.
"""
function expected_cross_correlation(correlation::CrossCorrelationModel, Λ::NamedTuple)
    spectrum = spectral_density(correlation.background, Λ)
    return correlation.overlap .* transpose(spectrum)
end

expected_cross_correlation(correlation::CrossCorrelationModel) =
    Λ -> expected_cross_correlation(correlation, Λ)

function _mean_cross_power(correlation::CrossCorrelationModel, spectrum::AbstractVector{<:Real})
    length(spectrum) == length(correlation.frequencies) ||
        throw(DimensionMismatch("spectral density must match the observation frequency grid"))
    return vec(transpose(correlation.overlap) .* spectrum)[correlation.index]
end

"""
    covariance(correlation::CrossCorrelationModel, Λ::NamedTuple)
    covariance(correlation::CrossCorrelationModel)

`N × N` covariance matrix of the pair-major counted cross-correlation vector at
hyperparameters `Λ`. The one-argument form returns a reusable callable `Λ -> ...`.
"""
covariance(correlation::CrossCorrelationModel) = Λ -> covariance(correlation, Λ)

covariance(correlation::CrossCorrelationModel{<:Any, _NoShotNoise}, ::NamedTuple) =
    correlation.variance

function covariance(correlation::CrossCorrelationModel{<:Any, _FullShotNoise}, Λ::NamedTuple)
    moment = intensity_second_moment(correlation.background, Λ)
    cov = _cc_catalog_covariance(
        correlation.index,
        length(correlation.frequencies),
        correlation.shot.duration,
        correlation.shot.connected,
        moment,
    )
    cov[diagind(cov)] .+= correlation.variance.diag
    return Symmetric(cov)
end

covariance(
    correlation::CrossCorrelationModel{<:Any, <:_CrossCorrelationFixedShotNoise}, ::NamedTuple
) = correlation.shot.covariance

function covariance(
        correlation::CrossCorrelationModel{<:Any, _CrossCorrelationProjectedShotNoise},
        Λ::NamedTuple
    )
    components = covariance_components(correlation, Λ)
    return Symmetric(components.shot + components.detector)
end

"""
    covariance_components(correlation::CrossCorrelationModel, Λ::NamedTuple) -> (; detector, shot)

Named `N × N` covariance matrices `(; detector, shot)` in pair-major counted order.
Their sum equals `covariance(correlation, Λ)`. For `ShotNoise.None()`, `shot` is zero.
"""
function covariance_components(
        correlation::CrossCorrelationModel{<:Any, _NoShotNoise}, ::NamedTuple
    )
    n = length(correlation.index)
    return (; detector = correlation.variance, shot = Diagonal(zeros(Float64, n)))
end

function covariance_components(
        correlation::CrossCorrelationModel{<:Any, _FullShotNoise}, Λ::NamedTuple
    )
    moment = intensity_second_moment(correlation.background, Λ)
    shot = Symmetric(
        _cc_catalog_covariance(
            correlation.index,
            length(correlation.frequencies),
            correlation.shot.duration,
            correlation.shot.connected,
            moment,
        )
    )
    return (; detector = correlation.variance, shot)
end

function covariance_components(
        correlation::CrossCorrelationModel{<:Any, <:_CrossCorrelationFixedShotNoise},
        ::NamedTuple
    )
    shot = Matrix(correlation.shot.covariance)
    shot[diagind(shot)] = correlation.shot.shot_diagonal
    return (; detector = correlation.variance, shot = Symmetric(shot))
end

function covariance_components(
        correlation::CrossCorrelationModel{<:Any, _CrossCorrelationProjectedShotNoise},
        Λ::NamedTuple
    )
    bg = correlation.background.background
    cosmo, _, ratio, kernel = _kernel_state(bg, Λ)
    weights = _second_moment_weights(bg, cosmo, kernel, ratio)
    reduced = _reduced_shot_covariance(correlation.shot, weights)
    shot = _dense_projected_shot(correlation.shot.basis, correlation.shot.detector_std, reduced)
    return (; detector = correlation.variance, shot)
end

"""
    distribution(correlation::CrossCorrelationModel, Λ::NamedTuple)

Multivariate Gaussian distribution of the length-`N` pair-major counted cross-correlation
vector at hyperparameters `Λ`. Convert a `(npair, nfreq)` matrix (such as
`measurement.cross_correlation_estimator` from [`simulate_cross_correlation`](@ref)) with
[`cross_correlation_vector`](@ref) before calling `logpdf`.

Calling `rand(rng, distribution(correlation, Λ))` draws a length-`N` counted vector
directly, whereas [`simulate_cross_correlation`](@ref) returns a full-grid
[`CrossCorrelationMeasurement`](@ref). For `ShotNoise.Projected`, `logpdf` and `rand`
work in the reduced representation without rebuilding the dense `N × N` covariance.
"""
function distribution(correlation::CrossCorrelationModel{<:Any, _NoShotNoise}, Λ::NamedTuple)
    μ = _mean_cross_power(correlation, spectral_density(correlation.background, Λ))
    return MvNormal(μ, correlation.variance)
end

function distribution(correlation::CrossCorrelationModel{<:Any, _FullShotNoise}, Λ::NamedTuple)
    m = first(_catalog_moments(correlation.background, Λ, Val(true)))
    μ = _mean_cross_power(correlation, m.spectral_density)
    cov = _cc_catalog_covariance(
        correlation.index,
        length(correlation.frequencies),
        correlation.shot.duration,
        correlation.shot.connected,
        m.intensity_second_moment,
    )
    cov[diagind(cov)] .+= correlation.variance.diag
    return MvNormal(μ, Symmetric(cov))
end

function distribution(
        correlation::CrossCorrelationModel{<:Any, <:_CrossCorrelationFixedShotNoise},
        Λ::NamedTuple
    )
    μ = _mean_cross_power(correlation, spectral_density(correlation.background, Λ))
    Σ = correlation.shot.covariance
    T = promote_type(eltype(μ), eltype(Σ))
    return MvNormal{T, typeof(Σ), typeof(μ)}(μ, Σ)
end

function distribution(
        correlation::CrossCorrelationModel{<:Any, _CrossCorrelationProjectedShotNoise},
        Λ::NamedTuple
    )
    bg = correlation.background.background
    shot = correlation.shot
    cosmo, _, ratio, kernel = _kernel_state(bg, Λ)
    weights = _second_moment_weights(bg, cosmo, kernel, ratio)
    reduced = _reduced_shot_covariance(shot, weights)
    spectrum = _contract_intensity(shot.mean_nodes, kernel)
    μ = _mean_cross_power(correlation, spectrum)
    factor = cholesky(reduced + I)
    return _ProjectedNormal(μ, reduced, factor, shot.basis, shot.detector_std, shot.detector_logdet)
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

abstract type _AbstractCrossCorrelationLikelihood end

struct _DirectLikelihood{
        C <: CrossCorrelationModel, V <: AbstractVector{Float64},
    } <: _AbstractCrossCorrelationLikelihood
    correlation::C
    data::V
end

function _direct_likelihood(correlation::CrossCorrelationModel, X::AbstractMatrix{<:Real})
    x = convert(Vector{Float64}, cross_correlation_vector(correlation, X))
    all(isfinite, x) ||
        throw(ArgumentError("cross-correlation data must be finite on all counted entries"))
    return _DirectLikelihood(correlation, x)
end

_build_likelihood(correlation::CrossCorrelationModel, x::Vector{Float64}) =
    _DirectLikelihood(correlation, x)

"""
    likelihood(correlation::CrossCorrelationModel, X::AbstractMatrix{<:Real})

Bind a `(npair, nfreq)` cross-correlation data matrix `X` to `correlation` and return a
reusable likelihood object supporting `loglikelihood(ℒ, Λ)`.
"""
function likelihood(correlation::CrossCorrelationModel, X::AbstractMatrix{<:Real})
    x = convert(Vector{Float64}, cross_correlation_vector(correlation, X))
    all(isfinite, x) ||
        throw(ArgumentError("cross-correlation data must be finite on all counted entries"))
    return _build_likelihood(correlation, x)
end

Distributions.loglikelihood(ℒ::_AbstractCrossCorrelationLikelihood, Λ::NamedTuple) =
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

function _evaluate_compact_binary_mean_only(
        correlation::CrossCorrelationModel{<:_PreparedCompactBinaryBackground},
        Λ::NamedTuple
    )
    moments, ess = _catalog_moments(correlation.background, Λ, Val(false); strict = false)
    return (;
        spectrum = moments.spectral_density,
        shot = nothing,
        total_merger_rate = moments.total_merger_rate,
        importance_relative_ess = ess,
    )
end

function _evaluate_correlation(
        correlation::CrossCorrelationModel{<:_PreparedCompactBinaryBackground, _NoShotNoise},
        Λ::NamedTuple
    )
    return _evaluate_compact_binary_mean_only(correlation, Λ)
end

function _evaluate_correlation(
        correlation::CrossCorrelationModel{
            <:_PreparedCompactBinaryBackground, <:_CrossCorrelationFixedShotNoise,
        },
        Λ::NamedTuple
    )
    return _evaluate_compact_binary_mean_only(correlation, Λ)
end

function _evaluate_correlation(
        correlation::CrossCorrelationModel{<:_PreparedCompactBinaryBackground, _FullShotNoise},
        Λ::NamedTuple
    )
    moments, ess = _catalog_moments(correlation.background, Λ, Val(true); strict = false)
    return (;
        spectrum = moments.spectral_density,
        shot = moments.intensity_second_moment,
        total_merger_rate = moments.total_merger_rate,
        importance_relative_ess = ess,
    )
end

function _evaluate_correlation(
        correlation::CrossCorrelationModel{
            <:_PreparedCompactBinaryBackground, _CrossCorrelationProjectedShotNoise,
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
        data::AbstractVector{Float64},
        spectrum::AbstractVector{<:Real},
        ::Nothing
    )
    all(isfinite, spectrum) || return -Inf
    μ = _mean_cross_power(correlation, spectrum)
    all(isfinite, μ) || return -Inf
    diag_var = correlation.variance.diag
    sqmahal = sum(abs2.(data .- μ) ./ diag_var)
    logdetcov = sum(log, diag_var)
    score = -(length(data) * log(2π) + logdetcov + sqmahal) / 2
    return isfinite(score) ? score : -Inf
end

function _direct_loglikelihood(
        correlation::CrossCorrelationModel{<:Any, <:_CrossCorrelationFixedShotNoise},
        data::AbstractVector{Float64},
        spectrum::AbstractVector{<:Real},
        ::Nothing
    )
    all(isfinite, spectrum) || return -Inf
    μ = _mean_cross_power(correlation, spectrum)
    all(isfinite, μ) || return -Inf
    Σ = correlation.shot.covariance
    sqmahal = sum(abs2, Σ.chol.L \ (data .- μ))
    score = -(length(data) * log(2π) + logdet(Σ) + sqmahal) / 2
    return isfinite(score) ? score : -Inf
end

function _direct_loglikelihood(
        correlation::CrossCorrelationModel{<:Any, _FullShotNoise},
        data::AbstractVector{Float64},
        spectrum::AbstractVector{<:Real},
        moment::AbstractMatrix{<:Real}
    )
    (all(isfinite, spectrum) && all(isfinite, moment)) || return -Inf
    μ = _mean_cross_power(correlation, spectrum)
    all(isfinite, μ) || return -Inf
    cov = _cc_catalog_covariance(
        correlation.index,
        length(correlation.frequencies),
        correlation.shot.duration,
        correlation.shot.connected,
        moment,
    )
    cov[diagind(cov)] .+= correlation.variance.diag
    all(isfinite, cov) || return -Inf
    factor = cholesky(Symmetric(cov); check = false)
    issuccess(factor) || return -Inf
    sqmahal = sum(abs2, factor.L \ (data .- μ))
    score = -(length(data) * log(2π) + logdet(factor) + sqmahal) / 2
    return isfinite(score) ? score : -Inf
end

function _direct_loglikelihood(
        correlation::CrossCorrelationModel{<:Any, _CrossCorrelationProjectedShotNoise},
        data::AbstractVector{Float64},
        spectrum::AbstractVector{<:Real},
        reduced::Symmetric
    )
    (all(isfinite, spectrum) && all(isfinite, reduced)) || return -Inf
    μ = _mean_cross_power(correlation, spectrum)
    all(isfinite, μ) || return -Inf
    factor = cholesky(reduced + I; check = false)
    issuccess(factor) || return -Inf
    shot = correlation.shot
    x = (data .- μ) ./ shot.detector_std
    y = _contract_intensity(transpose(shot.basis), x)
    complement = x - _contract_intensity(shot.basis, y)
    sqmahal = sum(abs2, complement) + sum(abs2, factor.L \ y)
    logdetcov = shot.detector_logdet + logdet(factor)
    score = -(length(data) * log(2π) + logdetcov + sqmahal) / 2
    return isfinite(score) ? score : -Inf
end

function _evaluate_likelihood(ℒ::_DirectLikelihood, Λ::NamedTuple)
    eval = _evaluate_correlation(ℒ.correlation, Λ)
    if eval.importance_relative_ess !== nothing && !isfinite(eval.importance_relative_ess)
        return (;
            loglikelihood = -Inf,
            total_merger_rate = eval.total_merger_rate,
            importance_relative_ess = eval.importance_relative_ess,
        )
    end
    score = _direct_loglikelihood(ℒ.correlation, ℒ.data, eval.spectrum, eval.shot)
    return (;
        loglikelihood = score,
        total_merger_rate = eval.total_merger_rate,
        importance_relative_ess = eval.importance_relative_ess,
    )
end

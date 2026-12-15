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

_pair_mask(::Nothing, npair, nfreq) = trues(npair, nfreq)
function _pair_mask(mask::AbstractVector{Bool}, npair, nfreq)
    length(mask) == nfreq ||
        throw(DimensionMismatch("a mask vector must have one entry per frequency"))
    return trues(npair, nfreq) .& transpose(mask)
end
function _pair_mask(mask::AbstractMatrix{Bool}, npair, nfreq)
    size(mask) == (npair, nfreq) ||
        throw(DimensionMismatch("a mask matrix must be (npair, nfreq) = ($npair, $nfreq)"))
    return BitMatrix(mask)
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
    prepared = _prepare_background(background, freq_vec; need_gram = Val(shot_noise isa ShotNoise.Full))
    observation = (; network, frequencies = freq_vec, sky, duration = year_to_second(observation_time), index, variance)
    shot = _prepare_shot_noise(shot_noise, prepared, observation)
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
    _check_spectrum_length(correlation, spectrum)
    return correlation.overlap .* transpose(spectrum)
end

expected_cross_correlation(correlation::CrossCorrelationModel) =
    Λ -> expected_cross_correlation(correlation, Λ)

function _check_spectrum_length(correlation::CrossCorrelationModel, spectrum::AbstractVector{<:Real})
    length(spectrum) == length(correlation.frequencies) ||
        throw(DimensionMismatch("spectral density must match the observation frequency grid"))
    return nothing
end

function _mean_cross_power(correlation::CrossCorrelationModel, spectrum::AbstractVector{<:Real})
    _check_spectrum_length(correlation, spectrum)
    nfreq = length(correlation.frequencies)
    return map(correlation.index) do entry
        pair, bin = fldmod1(entry, nfreq)
        correlation.overlap[pair, bin] * spectrum[bin]
    end
end

function _full_shot_covariance(correlation::CrossCorrelationModel{<:Any, _FullShotNoise}, moment)
    shot = correlation.shot
    return _catalog_covariance(
        correlation.index, length(correlation.frequencies), shot.duration, shot.connected, moment
    )
end

function _full_covariance(correlation::CrossCorrelationModel{<:Any, _FullShotNoise}, moment)
    cov = _full_shot_covariance(correlation, moment)
    cov[diagind(cov)] .+= correlation.variance.diag
    return Symmetric(cov)
end

"""
    covariance(correlation::CrossCorrelationModel, Λ::NamedTuple)
    covariance(correlation::CrossCorrelationModel)

`N × N` covariance matrix of the pair-major counted cross-correlation vector at
hyperparameters `Λ`. The one-argument form returns a reusable callable `Λ -> ...`.
"""
covariance(correlation::CrossCorrelationModel) = Λ -> covariance(correlation, Λ)

covariance(correlation::CrossCorrelationModel{<:Any, _NoShotNoise}, ::NamedTuple) =
    copy(correlation.variance)

function covariance(correlation::CrossCorrelationModel{<:Any, _FullShotNoise}, Λ::NamedTuple)
    moment = intensity_second_moment(correlation.background, Λ)
    return _full_covariance(correlation, moment)
end

covariance(
    correlation::CrossCorrelationModel{<:Any, <:_FixedShotNoise}, ::NamedTuple
) = copy(correlation.shot.covariance.mat)

function covariance(
        correlation::CrossCorrelationModel{<:Any, _ProjectedShotNoise},
        Λ::NamedTuple
    )
    return Symmetric(_shot_component(correlation, Λ) + correlation.variance)
end

"""
    covariance_components(correlation::CrossCorrelationModel, Λ::NamedTuple) -> (; detector, shot)

Named `N × N` covariance matrices `(; detector, shot)` in pair-major counted order.
Their sum equals `covariance(correlation, Λ)`. For `ShotNoise.None()`, `shot` is zero.
"""
function covariance_components(correlation::CrossCorrelationModel, Λ::NamedTuple)
    return (; detector = copy(correlation.variance), shot = _shot_component(correlation, Λ))
end

function _shot_component(
        correlation::CrossCorrelationModel{<:Any, _NoShotNoise}, ::NamedTuple
    )
    n = length(correlation.index)
    return Diagonal(zeros(Float64, n))
end

function _shot_component(
        correlation::CrossCorrelationModel{<:Any, _FullShotNoise}, Λ::NamedTuple
    )
    moment = intensity_second_moment(correlation.background, Λ)
    return Symmetric(_full_shot_covariance(correlation, moment))
end

function _shot_component(
        correlation::CrossCorrelationModel{<:Any, <:_FixedShotNoise},
        ::NamedTuple
    )
    shot = Matrix(correlation.shot.covariance)
    shot[diagind(shot)] = correlation.shot.shot_diagonal
    return Symmetric(shot)
end

function _shot_component(
        correlation::CrossCorrelationModel{<:Any, _ProjectedShotNoise},
        Λ::NamedTuple
    )
    bg = correlation.background.background
    cosmo, _, ratio, kernel = _kernel_state(bg, Λ)
    weights = _second_moment_weights(bg, cosmo, kernel, ratio)
    reduced = _reduced_shot_covariance(correlation.shot, weights)
    return _dense_projected_shot(correlation.shot.basis, correlation.shot.detector_std, reduced)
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
    return MvNormal(μ, copy(correlation.variance))
end

function distribution(correlation::CrossCorrelationModel{<:Any, _FullShotNoise}, Λ::NamedTuple)
    m = first(_catalog_moments(correlation.background, Λ, Val(true)))
    μ = _mean_cross_power(correlation, m.spectral_density)
    return MvNormal(μ, _full_covariance(correlation, m.intensity_second_moment))
end

function distribution(
        correlation::CrossCorrelationModel{<:Any, <:_FixedShotNoise},
        Λ::NamedTuple
    )
    μ = _mean_cross_power(correlation, spectral_density(correlation.background, Λ))
    Σ = correlation.shot.covariance
    T = promote_type(eltype(μ), eltype(Σ))
    owned = PDMat(copy(Σ.mat), copy(Σ.chol))
    return MvNormal{T, typeof(owned), typeof(μ)}(μ, owned)
end

function distribution(
        correlation::CrossCorrelationModel{<:Any, _ProjectedShotNoise},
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

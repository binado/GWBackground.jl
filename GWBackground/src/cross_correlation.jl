"""
    distribution(
        estimator::CrossCorrelationEstimator,
        background::AbstractBackground;
        mask = nothing,
        shot_noise = ShotNoise.None(),
        sky = nothing,
    )

Prepare the Gaussian family of the counted cross-correlation vector for `background`
observed with `estimator`. The network, frequency grid and exposure come from the
estimator; shot-noise covariances use its total observing time `num_segments *
segment_duration` in seconds.

The returned family is callable: `family(Λ)` is the multivariate Gaussian law of the
length-`N` pair-major counted vector at hyperparameters `Λ`, so `rand(rng, family(Λ))`
draws a counted vector. A [`simulation`](@ref) bound to the same estimator instead draws a
full-grid [`CrossCorrelationMeasurement`](@ref). Bind data with
[`likelihood`](@ref)`(family, measurement)` or `likelihood(family, X)`. The family always
models detector variance, including when fitting a noise-free injection.

Counted `(pair, frequency)` entries are those with finite detector noise that are kept by
`mask` (`nothing`, a `Bool` vector of length `F`, or a `Bool` matrix of size `(P, F)` in
[`detector_pairs`](@ref) order), stored in pair-major order (pair outermost, frequency
innermost). Convert a `(P, F)` data matrix to a counted vector with
[`cross_correlation_vector`](@ref).

`shot_noise` selects `ShotNoise.None()`, `ShotNoise.Full()`, `ShotNoise.Fixed(Λ₀)`, or
`ShotNoise.Projected(Λ₀; rank = 40)`. All non-`None` options require `sky isa SkySample`
and a background supporting [`intensity_second_moment`](@ref)
([`CompactBinaryBackground`](@ref)); `ShotNoise.Projected` additionally requires
[`UniformWeights`](@ref) and `1 <= rank <= N`. For `ShotNoise.Projected`, `logpdf` and
`rand` on `family(Λ)` work in the reduced representation without rebuilding the dense
`N × N` covariance.
"""
function distribution(
    e::CrossCorrelationEstimator,
    background::AbstractBackground;
    mask = nothing,
    shot_noise = ShotNoise.None(),
    sky = nothing,
)
    prepared, observation = _prepare_observation(e, background; mask, shot_noise, sky)
    shot = _prepare_shot_noise(shot_noise, prepared, observation)
    (; frequencies, overlap, counted, index, variance) = observation
    return _CrossCorrelationFamily(
        prepared,
        frequencies,
        e.bands,
        detector_pairs(e.network),
        overlap,
        counted,
        index,
        variance,
        shot,
    )
end

# Gaussian family of the counted cross-correlation vector prepared once per estimator and
# background: overlap matrix, counted entries, detector variance and shot strategy.
struct _CrossCorrelationFamily{B, S, R <: Tuple}
    background::B
    frequencies::Vector{Float64}
    bands::R
    pairs::Vector{Tuple{Symbol, Symbol}}
    overlap::Matrix{Float64}
    analysis_mask::BitMatrix
    index::Vector{Int}
    variance::Diagonal{Float64, Vector{Float64}}
    shot::S
end

(family::_CrossCorrelationFamily)(Λ::NamedTuple) = _gaussian(family, Λ)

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

function _prepare_observation(
    e::CrossCorrelationEstimator,
    background::AbstractBackground;
    mask,
    shot_noise,
    sky,
)
    network = e.network
    freq_vec = frequencies(e)
    overlap = _pair_overlap_matrix(e)
    npair, nfreq = size(overlap)
    sigma = cross_correlation_standard_deviation(e)
    any(isnan, sigma) &&
        throw(ArgumentError(
            "pair noise standard deviations must not be NaN; check the detector PSDs over " *
                "the frequency grid",
        ))
    counted = isfinite.(sigma) .& _pair_mask(mask, npair, nfreq)
    any(counted) ||
        throw(ArgumentError("no pair has a finite noise level in the analysis band"))
    all(>(0), sigma[counted]) ||
        throw(ArgumentError("pair noise standard deviations must be positive"))

    index = findall(vec(permutedims(counted)))
    variance = Diagonal(vec(permutedims(sigma))[index].^2)

    _validate_shot_noise(shot_noise, background, sky, length(index))
    prepared = _prepare_background(
        background,
        freq_vec;
        need_gram = Val(shot_noise isa ShotNoise.Full),
    )
    duration = e.num_segments * e.segment_duration
    observation = (;
        network,
        frequencies = freq_vec,
        sky,
        duration,
        index,
        variance,
        overlap,
        counted,
    )
    return prepared, observation
end

"""
    analysis_mask(family) -> BitMatrix

The `(npair, nfreq)` matrix of entries counted in the data vector of `family`.
"""
analysis_mask(family::_CrossCorrelationFamily) = copy(family.analysis_mask)

"""
    cross_correlation_vector(family, X::AbstractMatrix{<:Real}) -> Vector

Extract the counted entries of a `(npair, nfreq)` cross-correlation matrix in the
pair-major order of `family`.
"""
function cross_correlation_vector(
    family::_CrossCorrelationFamily,
    X::AbstractMatrix{<:Real},
)
    size(X) == size(family.analysis_mask) ||
        throw(DimensionMismatch(
            "cross-correlation matrix must be (npair, nfreq) = $(size(family.analysis_mask))",
        ))
    return vec(permutedims(X))[family.index]
end

"""
    expected_cross_correlation(family, Λ::NamedTuple) -> Matrix
    expected_cross_correlation(family)

Expected `(npair, nfreq)` cross-correlation matrix ``\\Gamma_{ab}(f) S_h(f \\mid \\Lambda)``
on the bound frequency grid. The one-argument form returns a reusable callable `Λ -> ...`.
"""
function expected_cross_correlation(family::_CrossCorrelationFamily, Λ::NamedTuple)
    spectrum = spectral_density(family.background, Λ)
    _check_spectrum_length(family, spectrum)
    return family.overlap .* transpose(spectrum)
end

expected_cross_correlation(
    family::_CrossCorrelationFamily,
) = Λ -> expected_cross_correlation(family, Λ)

function _check_spectrum_length(
    family::_CrossCorrelationFamily,
    spectrum::AbstractVector{<:Real},
)
    length(spectrum) == length(family.frequencies) ||
        throw(DimensionMismatch(
            "spectral density must match the observation frequency grid",
        ))
    return nothing
end

function _mean_cross_power(
    family::_CrossCorrelationFamily,
    spectrum::AbstractVector{<:Real},
)
    _check_spectrum_length(family, spectrum)
    return _mean_cross_power(family.index, family.overlap, spectrum)
end

function _mean_cross_power(index, overlap, spectrum)
    nfreq = size(overlap, 2)
    return map(index) do entry
        pair, bin = fldmod1(entry, nfreq)
        overlap[pair, bin] * spectrum[bin]
    end
end

function _full_shot_covariance(
    family::_CrossCorrelationFamily{<:Any, _FullShotNoise},
    moment,
)
    shot = family.shot
    return _catalog_covariance(
        family.index,
        length(family.frequencies),
        shot.duration,
        shot.connected,
        moment,
    )
end

function _full_covariance(family::_CrossCorrelationFamily{<:Any, _FullShotNoise}, moment)
    cov = _full_shot_covariance(family, moment)
    cov[diagind(cov)] .+= family.variance.diag
    return Symmetric(cov)
end

"""
    covariance(family, Λ::NamedTuple)
    covariance(family)

`N × N` covariance matrix of the pair-major counted cross-correlation vector at
hyperparameters `Λ`. The one-argument form returns a reusable callable `Λ -> ...`.
"""
covariance(family::_CrossCorrelationFamily) = Λ -> covariance(family, Λ)

covariance(family::_CrossCorrelationFamily{<:Any, _NoShotNoise}, ::NamedTuple) = copy(
    family.variance,
)

function covariance(family::_CrossCorrelationFamily{<:Any, _FullShotNoise}, Λ::NamedTuple)
    moment = intensity_second_moment(family.background, Λ)
    return _full_covariance(family, moment)
end

covariance(family::_CrossCorrelationFamily{<:Any, <:_FixedShotNoise}, ::NamedTuple) = copy(
    family.shot.covariance.mat,
)

function covariance(
    family::_CrossCorrelationFamily{<:Any, _ProjectedShotNoise},
    Λ::NamedTuple,
)
    return Symmetric(_shot_component(family, Λ) + family.variance)
end

"""
    covariance_components(family, Λ::NamedTuple) -> (; detector, shot)

Named `N × N` covariance matrices `(; detector, shot)` in pair-major counted order.
Their sum equals `covariance(family, Λ)`. For `ShotNoise.None()`, `shot` is zero.
"""
function covariance_components(family::_CrossCorrelationFamily, Λ::NamedTuple)
    return (; detector = copy(family.variance), shot = _shot_component(family, Λ))
end

function _shot_component(family::_CrossCorrelationFamily{<:Any, _NoShotNoise}, ::NamedTuple)
    n = length(family.index)
    return Diagonal(zeros(Float64, n))
end

function _shot_component(
    family::_CrossCorrelationFamily{<:Any, _FullShotNoise},
    Λ::NamedTuple,
)
    moment = intensity_second_moment(family.background, Λ)
    return Symmetric(_full_shot_covariance(family, moment))
end

function _shot_component(
    family::_CrossCorrelationFamily{<:Any, <:_FixedShotNoise},
    ::NamedTuple,
)
    shot = Matrix(family.shot.covariance)
    shot[diagind(shot)] = family.shot.shot_diagonal
    return Symmetric(shot)
end

function _shot_component(
    family::_CrossCorrelationFamily{<:Any, _ProjectedShotNoise},
    Λ::NamedTuple,
)
    bg = family.background.background
    cosmo, _, ratio, kernel = _kernel_state(bg, Λ)
    distances = _redshift_distances(cosmo, bg.redshift)
    weights = _second_moment_weights(bg, distances.luminosity_distance, kernel, ratio)
    reduced = _reduced_shot_covariance(family.shot, weights)
    return _dense_projected_shot(family.shot.basis, family.shot.detector_std, reduced)
end

# Gaussian law of the counted vector at `Λ`; `family(Λ)` forwards here. Projected shot noise
# keeps the reduced representation instead of a dense `N × N` covariance.
function _gaussian(family::_CrossCorrelationFamily{<:Any, _NoShotNoise}, Λ::NamedTuple)
    μ = _mean_cross_power(family, spectral_density(family.background, Λ))
    return MvNormal(μ, copy(family.variance))
end

function _gaussian(family::_CrossCorrelationFamily{<:Any, _FullShotNoise}, Λ::NamedTuple)
    m = first(_catalog_moments(family.background, Λ, Val(true)))
    μ = _mean_cross_power(family, m.spectral_density)
    return MvNormal(μ, _full_covariance(family, m.intensity_second_moment))
end

function _gaussian(family::_CrossCorrelationFamily{<:Any, <:_FixedShotNoise}, Λ::NamedTuple)
    μ = _mean_cross_power(family, spectral_density(family.background, Λ))
    Σ = family.shot.covariance
    T = promote_type(eltype(μ), eltype(Σ))
    owned = PDMat(copy(Σ.mat), copy(Σ.chol))
    return MvNormal{T, typeof(owned), typeof(μ)}(μ, owned)
end

function _gaussian(
    family::_CrossCorrelationFamily{<:Any, _ProjectedShotNoise},
    Λ::NamedTuple,
)
    bg = family.background.background
    shot = family.shot
    cosmo, _, ratio, kernel = _kernel_state(bg, Λ)
    distances = _redshift_distances(cosmo, bg.redshift)
    weights = _second_moment_weights(bg, distances.luminosity_distance, kernel, ratio)
    reduced = _reduced_shot_covariance(shot, weights)
    spectrum = _contract_intensity(shot.mean_nodes, kernel)
    μ = _mean_cross_power(family, spectrum)
    factor = cholesky(reduced + I)
    return _ProjectedNormal(
        μ,
        reduced,
        factor,
        shot.basis,
        shot.detector_std,
        shot.detector_logdet,
    )
end

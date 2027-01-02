"""
    distribution(
        estimator::CrossCorrelationEstimator,
        background;
        mask = nothing,
        shot_noise = NoShotNoise(),
        time_to_coalescence = IMRPhenomD(),
    )

Prepare the Gaussian family of the counted cross-correlation vector for `background`
observed with `estimator`. The estimator sets the frequencies for [`BackgroundSpectrum`](@ref)
or [`BackgroundMoments`](@ref). The network, frequency
grid and exposure come from the estimator; shot-noise covariances use its total observing
time `observation_time` in seconds, and its window and overlap.

For [`SegmentedShotNoise`](@ref) and for uneven time weighting ([`FullShotNoise`](@ref),
[`FixedShotNoise`](@ref) and [`ProjectedShotNoise`](@ref) on windowed or overlapping
segments), [`MonteCarlo`](@ref) is required and `time_to_coalescence` sets the crossing-time
model. By default `IMRPhenomD()` uses catalog masses and aligned spins to compute time to the
merger-ringdown amplitude peak, zero thereafter. Alternatively supply a thread-safe
`time_to_coalescence(f, m₁, m₂)` returning seconds for Hz and detector-frame solar masses.

The returned family is callable: `family(Λ)` is the multivariate Gaussian law of the
length-`N` pair-major counted vector at hyperparameters `Λ`, so `rand(rng, family(Λ))`
draws a counted vector. [`simulate`](@ref) draws a
full-grid [`CrossCorrelationMeasurement`](@ref). Bind data with
[`likelihood`](@ref)`(family, measurement)` or `likelihood(family, X)`. The family always
models detector variance, including when fitting a noise-free injection.

Counted `(pair, frequency)` entries are those with finite detector noise that are kept by
`mask` (`nothing`, a `Bool` vector of length `F`, or a `Bool` matrix of size `(P, F)` in
[`detector_pairs`](@ref) order), stored in pair-major order (pair outermost, frequency
innermost). Convert a `(P, F)` data matrix to a counted vector with
[`cross_correlation_vector`](@ref).

`shot_noise` is an [`AbstractShotNoise`](@ref) strategy: [`NoShotNoise`](@ref)`()`,
[`FullShotNoise`](@ref)`()`, [`SegmentedShotNoise`](@ref)`()`, [`FixedShotNoise`](@ref)`(Λ₀)`,
or [`ProjectedShotNoise`](@ref)`(Λ₀; rank = 40)`. All non-[`NoShotNoise`](@ref) options
require a background that supports [`BackgroundMoments`](@ref) and has an
[`inclination`](@ref) method; [`SegmentedShotNoise`](@ref) and [`ProjectedShotNoise`](@ref)
additionally require [`MonteCarlo`](@ref), and the latter `1 <= rank <= N`. For
[`ProjectedShotNoise`](@ref), `logpdf` and `rand` on `family(Λ)` work in the reduced
representation without rebuilding the dense `N × N` covariance.
"""
function distribution(
    e::CrossCorrelationEstimator,
    background;
    mask = nothing,
    shot_noise::AbstractShotNoise = NoShotNoise(),
    time_to_coalescence = IMRPhenomD(),
)
    observation = _prepare_observation(e; mask, time_to_coalescence)
    (; frequencies, overlap, counted, index, variance) = observation
    prediction, shot = _prepare_shot_noise(shot_noise, background, observation)
    return _CrossCorrelationFamily(
        prediction,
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
# prediction: spectrum or moments, overlap matrix, counted entries, detector variance and shot strategy.
struct _CrossCorrelationFamily{P, S <: _PreparedShotNoise, R <: Tuple}
    prediction::P
    frequencies::Vector{Float64}
    bands::R
    pairs::Vector{Tuple{Symbol, Symbol}}
    overlap::Matrix{Float64}
    analysis_mask::BitMatrix
    index::Vector{Int}
    variance::Diagonal{Float64, Vector{Float64}}
    shot::S
end

(family::_CrossCorrelationFamily)(Λ::NamedTuple) = _gaussian(family.shot, family, Λ)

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
    e::CrossCorrelationEstimator;
    mask,
    time_to_coalescence = IMRPhenomD(),
)
    freq_vec = frequencies(e)
    overlap = _pair_overlap_matrix(e)
    npair, nfreq = size(overlap)
    weight = _overlap_weight(e)
    sigma = _pair_uncertainty(e, _noise_time(e, weight))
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

    return (;
        estimator = e,
        frequencies = freq_vec,
        weight,
        time_to_coalescence,
        index,
        variance,
        overlap,
        counted,
    )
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

Expected `(npair, nfreq)` cross-correlation matrix ``\\Gamma_{ab}(f) S_h(f \\mid \\Lambda)``
on the bound frequency grid.
"""
function expected_cross_correlation(family::_CrossCorrelationFamily, Λ::NamedTuple)
    spectrum = _spectral_density(family.prediction, Λ)
    _check_spectrum_length(family, spectrum)
    return family.overlap .* transpose(spectrum)
end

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

function _mean_pair_correlation(
    family::_CrossCorrelationFamily,
    spectrum::AbstractVector{<:Real},
)
    _check_spectrum_length(family, spectrum)
    return _mean_pair_correlation(family.index, family.overlap, spectrum)
end

function _mean_pair_correlation(index, overlap, spectrum)
    nfreq = size(overlap, 2)
    return map(index) do entry
        pair, bin = fldmod1(entry, nfreq)
        overlap[pair, bin] * spectrum[bin]
    end
end

function _full_shot_covariance(shot::_PreparedFullShotNoise, family, moment)
    return _catalog_covariance(
        family.index,
        length(family.frequencies),
        shot.duration,
        shot.connected,
        moment,
    )
end

function _full_covariance(shot::_PreparedFullShotNoise, family, moment)
    cov = _full_shot_covariance(shot, family, moment)
    cov[diagind(cov)] .+= family.variance.diag
    return Symmetric(cov)
end

"""
    covariance_components(family, Λ::NamedTuple) -> (; detector, shot)

Named `N × N` covariance matrices `(; detector, shot)` in pair-major counted order.
Their sum equals `cov(family(Λ))`. For [`NoShotNoise`](@ref), `shot` is zero.
"""
function covariance_components(family::_CrossCorrelationFamily, Λ::NamedTuple)
    return (;
        detector = copy(family.variance),
        shot = _shot_component(family.shot, family, Λ),
    )
end

function _shot_component(::_PreparedNoShotNoise, family, ::NamedTuple)
    n = length(family.index)
    return Diagonal(zeros(Float64, n))
end

function _shot_component(shot::_PreparedFullShotNoise, family, Λ::NamedTuple)
    moment = family.prediction(Λ).intensity_second_moment_rate
    return Symmetric(_full_shot_covariance(shot, family, moment))
end

function _shot_component(
    shot::_PreparedFixedShotNoise,
    ::_CrossCorrelationFamily,
    ::NamedTuple,
)
    matrix = Matrix(shot.covariance)
    matrix[diagind(matrix)] = shot.shot_diagonal
    return Symmetric(matrix)
end

function _shot_component(shot::_PreparedProjectedShotNoise, family, Λ::NamedTuple)
    reduced = _projected_prediction(shot, family.prediction.solver, Λ).reduced
    return _dense_projected_shot(shot.basis, shot.detector_std, reduced)
end

# Gaussian law of the counted vector at `Λ`; `family(Λ)` forwards here. Projected shot noise
# keeps the reduced representation instead of a dense `N × N` covariance.
function _gaussian(::_PreparedNoShotNoise, family, Λ::NamedTuple)
    μ = _mean_pair_correlation(family, family.prediction(Λ))
    return MvNormal(μ, copy(family.variance))
end

function _gaussian(shot::_PreparedFullShotNoise, family, Λ::NamedTuple)
    m = family.prediction(Λ)
    μ = _mean_pair_correlation(family, m.strain_psd)
    return MvNormal(μ, _full_covariance(shot, family, m.intensity_second_moment_rate))
end

function _gaussian(shot::_PreparedFixedShotNoise, family, Λ::NamedTuple)
    μ = _mean_pair_correlation(family, family.prediction(Λ))
    Σ = shot.covariance
    T = promote_type(eltype(μ), eltype(Σ))
    owned = PDMat(copy(Σ.mat), copy(Σ.chol))
    return MvNormal{T, typeof(owned), typeof(μ)}(μ, owned)
end

function _gaussian(shot::_PreparedProjectedShotNoise, family, Λ::NamedTuple)
    (; strain_psd, reduced) = _projected_prediction(shot, family.prediction.solver, Λ)
    μ = _mean_pair_correlation(family, strain_psd)
    factor = cholesky(reduced + I)
    return _ProjectedNormal(μ, reduced, factor, shot)
end

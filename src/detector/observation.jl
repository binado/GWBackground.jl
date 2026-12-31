"""
    frequency_bin_width(frequencies)

Return the spacing in Hz of a uniform frequency grid. The grid must have at least
two bins.
"""
frequency_bin_width(frequencies::AbstractVector{<:Real}) = step(_uniform_band(frequencies))

# √(2 T Δf) for a uniform grid and an observation time in seconds or as a quantity.
function _bin_scale(f, observation_time)
    T = _seconds(observation_time)
    T > 0 || throw(ArgumentError("observation_time must be positive"))
    return sqrt(2 * T * frequency_bin_width(f))
end

"""
    spectrum_uncertainty(Sₑ, f; observation_time) -> Vector{Float64}

Per-bin noise standard deviation ``\\sigma_i = S_{\\mathrm{eff}, i} / \\sqrt{2 T \\Delta f}`` of
the network estimate of ``S_h``, from the network [`effective_psd`](@ref) `Sₑ` on the uniform
grid `f` in Hz. `observation_time` is in seconds (or a quantity).
"""
function spectrum_uncertainty(
    Sₑ::AbstractVector{<:Real},
    f::AbstractVector{<:Real};
    observation_time::_RealOrQuantity,
)
    return Sₑ ./ _bin_scale(f, observation_time)
end

"""
    pair_correlation_uncertainty(S₁, S₂, f; observation_time) -> Vector{Float64}

Detector-only cross-correlation noise standard deviation of one detector pair with noise
PSDs `S₁` and `S₂`, ``\\sigma_i = \\sqrt{S_1 S_2} / ((2/5) \\sqrt{2 T \\Delta f})``.
"""
function pair_correlation_uncertainty(
    S₁::AbstractVector{<:Real},
    S₂::AbstractVector{<:Real},
    f::AbstractVector{<:Real};
    observation_time::_RealOrQuantity,
)
    scale = ISOTROPIC_DETECTOR_RESPONSE * _bin_scale(f, observation_time)
    return @. sqrt(S₁ * S₂) / scale
end

const _GAUSS_LEGENDRE = gausslegendre(3)

# Whether the table of `curve` covers a bin, up to roundoff in the bin edges.
function _covers(curve::InterpolatedPSD, center, width)
    tolerance = 1.0e-9 * width
    return first(curve.frequencies) <= center - width / 2 + tolerance &&
        center + width / 2 - tolerance <= last(curve.frequencies)
end

# Weight of the mode at `f` in the average over a bin, so that a spectrum `∝ f^spectral_index`
# averages to its value at the center.
_mode_weight(f, center, spectral_index) = (f / center)^(-spectral_index)

# Mean of `_mode_weight(f)² curve₁(f) curve₂(f)` over a bin, `Inf` if a table does not cover it.
# The curves are smooth between the points of their tables, so the quadrature runs over each
# interval between consecutive points and resolves lines much narrower than the bin.
function _mean_noise_product(
    curve₁::InterpolatedPSD,
    curve₂::InterpolatedPSD,
    center,
    width,
    spectral_index,
)
    _covers(curve₁, center, width) && _covers(curve₂, center, width) || return Inf
    x₁, x₂ = curve₁.frequencies, curve₂.frequencies
    low = max(center - width / 2, first(x₁), first(x₂))
    high = min(center + width / 2, last(x₁), last(x₂))
    inside(x) = view(x, (searchsortedlast(x, low) + 1):(searchsortedfirst(x, high) - 1))
    edges = sort!([low; inside(x₁); inside(x₂); high])
    nodes, weights = _GAUSS_LEGENDRE
    total = 0.0
    for i in 2:length(edges)
        middle, half = (edges[i] + edges[i - 1]) / 2, (edges[i] - edges[i - 1]) / 2
        for (x, w) in zip(nodes, weights)
            f = middle + half * x
            weighted = _mode_weight(f, center, spectral_index)^2 * curve₁(f) * curve₂(f)
            total += half * w * weighted
        end
    end
    return total / (high - low)
end

# Mean noise products of every detector pair in the bins of the uniform grid `f`, `(npair, nfreq)`.
function _mean_noise_products(
    network::Network,
    f::AbstractVector{<:Real},
    spectral_index::Real,
)
    width = frequency_bin_width(f)
    return [
        _mean_noise_product(network[a].psd, network[b].psd, center, width, spectral_index)
        for (a, b) in detector_pairs(network), center in f
    ]
end

"""
    pair_correlation_uncertainty(network, f; observation_time, spectral_index = 0.0) -> Matrix{Float64}

Detector-only per-pair cross-correlation noise standard deviations with shape
`(npair, nfreq)` in [`detector_pairs`](@ref) order, for data averaged over the bins centered on
the uniform grid `f` with weights ``w = (f/f_c)^{-\\alpha}``, where ``\\alpha`` is `spectral_index` (see
[`CrossCorrelationEstimator`](@ref)),

```math
\\sigma_{ab}^2 = \\left(\\frac{5}{2}\\right)^2 \\frac{\\langle w^2 S_a S_b \\rangle_{\\mathrm{bin}}}{2 T \\Delta f},
```

so a noise line raises the uncertainty of its bin wherever in the bin it lies. Bins that a
noise curve does not fully cover have infinite uncertainty.
"""
function pair_correlation_uncertainty(
    network::Network,
    f::AbstractVector{<:Real};
    observation_time::_RealOrQuantity,
    spectral_index::Real = 0.0,
)
    pairs = detector_pairs(network)
    isempty(pairs) &&
        throw(ArgumentError("pair_correlation_uncertainty requires at least two detectors"))
    scale = ISOTROPIC_DETECTOR_RESPONSE * _bin_scale(f, observation_time)
    return sqrt.(_mean_noise_products(network, f, spectral_index)) ./ scale
end

"""
    network_spectral_density_estimator(X, network, f; spectral_index = 0.0) -> Vector{Float64}

Inverse-variance combination of per-pair cross-correlation estimators
``X_{ab}(f) = \\Gamma_{ab}(f)\\,\\bar{C}^{\\mathrm{draft}}_{ab}(f)``. Its mean is
``S_h(f\\mid\\Lambda)`` when ``\\mathbb{E}[X_{ab}(f)\\mid\\Lambda] = \\Gamma_{ab}(f) S_h(f\\mid\\Lambda)``.
The variances are those of averages over the bins of the uniform grid `f`, as in
[`pair_correlation_uncertainty`](@ref)`(network, f; observation_time, spectral_index)`. Only pairs with finite noise and nonzero overlap
contribute. Bins with no contributing pairs return `0.0`.
"""
function network_spectral_density_estimator(
    X::AbstractMatrix{<:Real},
    network::Network,
    f::AbstractVector{<:Real};
    spectral_index::Real = 0.0,
)
    pairs = detector_pairs(network)
    isempty(pairs) &&
        throw(ArgumentError(
            "network_spectral_density_estimator requires at least two detectors",
        ))
    size(X) == (length(pairs), length(f)) ||
        throw(DimensionMismatch("X must have shape (npair, nfreq)"))
    noise = _mean_noise_products(network, f, spectral_index)
    numerator = zeros(length(f))
    denominator = zeros(length(f))
    for (p, (a, b)) in enumerate(pairs)
        γ = orf(network[a].detector, network[b].detector, f)
        for i in eachindex(f)
            w = γ[i] / noise[p, i]
            iszero(w) && continue
            numerator[i] += w * X[p, i]
            denominator[i] += w * γ[i]
        end
    end
    return [d > 0 ? n / d : 0.0 for (n, d) in zip(numerator, denominator)]
end

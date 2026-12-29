"""
    frequency_bin_width(frequencies)

Return the spacing in Hz of a uniform frequency grid. The grid must have at least
two bins. For a nonuniform grid, use [`bin_widths`](@ref).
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

"""
    pair_correlation_uncertainty(network, f; observation_time) -> Matrix{Float64}

Detector-only per-pair cross-correlation noise standard deviations with shape
`(npair, nfreq)` in [`detector_pairs`](@ref) order.
"""
function pair_correlation_uncertainty(
    network::Network,
    f::AbstractVector{<:Real};
    observation_time::_RealOrQuantity,
)
    pairs = detector_pairs(network)
    isempty(pairs) &&
        throw(ArgumentError("pair_correlation_uncertainty requires at least two detectors"))
    out = Matrix{Float64}(undef, length(pairs), length(f))
    for (p, (a, b)) in enumerate(pairs)
        S₁ = network[a].psd.(f; outside = :inf)
        S₂ = network[b].psd.(f; outside = :inf)
        out[p, :] = pair_correlation_uncertainty(S₁, S₂, f; observation_time)
    end
    return out
end

"""
    network_spectral_density_estimator(X, network, f) -> Vector{Float64}

Inverse-variance combination of per-pair cross-correlation estimators
``X_{ab}(f) = \\Gamma_{ab}(f)\\,\\bar{C}^{\\mathrm{draft}}_{ab}(f)``. Its mean is
``S_h(f\\mid\\Lambda)`` when ``\\mathbb{E}[X_{ab}(f)\\mid\\Lambda] = \\Gamma_{ab}(f) S_h(f\\mid\\Lambda)``.
Only pairs with finite noise PSDs and nonzero overlap contribute. Bins with
no contributing pairs return `0.0`.
"""
function network_spectral_density_estimator(
    X::AbstractMatrix{<:Real},
    network::Network,
    f::AbstractVector{<:Real},
)
    pairs = detector_pairs(network)
    isempty(pairs) &&
        throw(ArgumentError(
            "network_spectral_density_estimator requires at least two detectors",
        ))
    size(X) == (length(pairs), length(f)) ||
        throw(DimensionMismatch("X must have shape (npair, nfreq)"))
    numerator = zeros(length(f))
    denominator = zeros(length(f))
    for (p, (a, b)) in enumerate(pairs)
        first, second = network[a], network[b]
        γ = orf(first.detector, second.detector, f)
        S₁S₂ = first.psd.(f; outside = :inf) .* second.psd.(f; outside = :inf)
        for i in eachindex(f)
            w = γ[i] / S₁S₂[i]
            iszero(w) && continue
            numerator[i] += w * X[p, i]
            denominator[i] += w * γ[i]
        end
    end
    return [d > 0 ? n / d : 0.0 for (n, d) in zip(numerator, denominator)]
end

"""
    frequency_bin_width(frequencies)

Return the spacing in Hz of a uniform frequency grid. The grid must have at least
two bins. For a nonuniform grid, use [`bin_widths`](@ref).
"""
function frequency_bin_width(frequencies::AbstractVector{<:Real})
    f = Float64.(collect(frequencies))
    length(f) >= 2 || throw(ArgumentError("at least two frequency bins are required"))
    df = f[2] - f[1]
    for k in 2:length(f)
        d = f[k] - f[k - 1]
        tol = 1.0e-6 * max(abs(df), 1.0)
        abs(d - df) > tol &&
            throw(ArgumentError(
                "frequencies must be uniformly spaced for gaussian_bin_scale",
            ))
    end
    return df
end

"""
    gaussian_bin_scale(; effective_psd, frequencies, observation_time) -> Vector{Float64}

``\\sigma_i = S_{\\mathrm{eff}, i} / \\sqrt{2 T \\Delta f}``. `observation_time` is in
seconds (or a quantity).
"""
function gaussian_bin_scale(;
    effective_psd::AbstractVector{<:Real},
    frequencies::AbstractVector{<:Real},
    observation_time::_RealOrQuantity,
)
    duration = _seconds(observation_time)
    duration > 0 || throw(ArgumentError("observation_time must be positive"))
    df = frequency_bin_width(frequencies)
    # S_eff / sqrt(2 T Δf), with T in seconds.
    return effective_psd ./ sqrt(2.0 * duration * df)
end

"""
    cross_correlation_standard_deviation(psd_a, psd_b, frequencies; observation_time) -> Vector{Float64}

Detector-only cross-correlation noise standard deviation
``\\sigma_{ab,i} = \\sqrt{S_a S_b} / ((2/5) \\sqrt{2 T \\Delta f})``. `observation_time` is in
seconds (or a quantity).
"""
function cross_correlation_standard_deviation(
    psd_a::AbstractVector{<:Real},
    psd_b::AbstractVector{<:Real},
    frequencies::AbstractVector{<:Real};
    observation_time::_RealOrQuantity,
)
    duration = _seconds(observation_time)
    duration > 0 || throw(ArgumentError("observation_time must be positive"))
    df = frequency_bin_width(frequencies)
    scale = (2 / 5) * sqrt(2 * duration * df)
    return @. sqrt(psd_a * psd_b) / scale
end

"""
    cross_correlation_standard_deviation(network, frequencies; observation_time) -> Matrix{Float64}

Detector-only per-pair cross-correlation noise standard deviations with shape
`(npair, nfreq)` in [`detector_pairs`](@ref) order. `observation_time` is in
seconds (or a quantity).
"""
function cross_correlation_standard_deviation(
    network::Network,
    frequencies::AbstractVector{<:Real};
    observation_time::_RealOrQuantity,
)
    duration = _seconds(observation_time)
    duration > 0 || throw(ArgumentError("observation_time must be positive"))
    pair_list = detector_pairs(network)
    isempty(pair_list) &&
        throw(ArgumentError(
            "cross_correlation_standard_deviation requires at least two detectors",
        ))
    f = Float64.(collect(frequencies))
    sigma = Matrix{Float64}(undef, length(pair_list), length(f))
    for (index, (first, second)) in enumerate(pair_list)
        detector_1 = network[first]
        detector_2 = network[second]
        sigma[index, :] = cross_correlation_standard_deviation(
            psd.(f, detector_1.psd; outside = :inf),
            psd.(f, detector_2.psd; outside = :inf),
            f;
            observation_time = duration,
        )
    end
    return sigma
end

"""
    network_spectral_density_estimator(cross_correlation_estimator, network, frequencies) -> Vector{Float64}

Inverse-variance combination of per-pair cross-correlation estimators
``X_{ab}(f) = \\Gamma_{ab}(f)\\,\\bar{C}^{\\mathrm{draft}}_{ab}(f)``. Its mean is
``S_h(f\\mid\\Lambda)`` when ``\\mathbb{E}[X_{ab}(f)\\mid\\Lambda] = \\Gamma_{ab}(f) S_h(f\\mid\\Lambda)``.
Only pairs with finite noise PSDs and nonzero overlap contribute. Bins with
no contributing pairs return `0.0`.
"""
function network_spectral_density_estimator(
    cross_correlation_estimator::AbstractMatrix{<:Real},
    network::Network,
    frequencies::AbstractVector{<:Real},
)
    pair_list = detector_pairs(network)
    isempty(pair_list) &&
        throw(ArgumentError(
            "network_spectral_density_estimator requires at least two detectors",
        ))
    frequencies = Float64.(collect(frequencies))
    size(cross_correlation_estimator) == (length(pair_list), length(frequencies)) ||
        throw(DimensionMismatch(
            "cross_correlation_estimator must have shape (npair, nfreq)",
        ))
    numerator = zeros(length(frequencies))
    denominator = zeros(length(frequencies))
    for (index, (first, second)) in enumerate(pair_list)
        detector_1 = network[first]
        detector_2 = network[second]
        overlap = overlap_reduction_function(
            detector_1.detector,
            detector_2.detector,
            frequencies,
        )
        product = psd.(frequencies, detector_1.psd; outside = :inf) .*
            psd.(frequencies, detector_2.psd; outside = :inf)
        for bin in eachindex(frequencies)
            weight = overlap[bin] / product[bin]
            iszero(weight) && continue
            numerator[bin] += weight * cross_correlation_estimator[index, bin]
            denominator[bin] += weight * overlap[bin]
        end
    end
    spectrum = zeros(length(frequencies))
    for bin in eachindex(spectrum)
        if denominator[bin] > 0
            spectrum[bin] = numerator[bin] / denominator[bin]
        end
    end
    return spectrum
end

"""
    network_cross_power_std(effective_psd, frequencies; observation_time) -> Vector{Float64}

``\\sigma_i = S_{\\mathrm{eff}} / \\sqrt{2 T \\Delta f}``. `observation_time` is in
seconds (or a quantity).
"""
function network_cross_power_std(
    effective_psd::AbstractVector{<:Real},
    frequencies::AbstractVector{<:Real};
    observation_time::_RealOrQuantity,
)
    return gaussian_bin_scale(;
        effective_psd = effective_psd,
        frequencies = frequencies,
        observation_time = observation_time,
    )
end

# Normalized isotropic ORF from the detector response tensors.
# γ = 1 for co-located, co-aligned, L-shaped detectors. The closed form is the
# tensor contraction of Allen & Romano, Phys. Rev. D 59, 102001 (1999), eq. (75).
# A caller-supplied sky sample remains available for the same integral and for
# the generalized (frequency–frequency) overlap.

const NORMALIZED_ORF_SCALE = 5 / 2

"""
    SkySample(right_ascension, declination, weight)

Isotropic sky directions in radians. `weight` sums to one and is the measure
`dΩ / 4π`. Generalized overlaps are a function of this sample, so two calls
with the same sample agree without sharing a random stream.
"""
struct SkySample
    right_ascension::Vector{Float64}
    declination::Vector{Float64}
    weight::Vector{Float64}
    function SkySample(
        right_ascension::AbstractVector{<:Real},
        declination::AbstractVector{<:Real},
        weight::AbstractVector{<:Real},
    )
        length(right_ascension) == length(declination) == length(weight) ||
            throw(DimensionMismatch(
                "sky coordinates and weights must have the same length",
            ))
        weights = Float64.(weight)
        all(>=(0), weights) || throw(ArgumentError("sky weights must be non-negative"))
        abs(sum(weights) - 1) < 1.0e-8 || throw(ArgumentError("sky weights must sum to 1"))
        return new(Float64.(right_ascension), Float64.(declination), weights)
    end
end

function _sky_antenna(detector::Detector, sky::SkySample)
    n = length(sky.weight)
    plus = Vector{Float64}(undef, n)
    cross = Vector{Float64}(undef, n)
    delay = Vector{Float64}(undef, n)
    for k in 1:n
        ra, dec = sky.right_ascension[k], sky.declination[k]
        plus[k], cross[k] = antenna_pattern(ra, dec, 0.0, 0.0, detector)
        delay[k] = time_delay_from_geocenter(ra, dec, 0.0, detector)
    end
    return plus, cross, delay
end

# Spherical Bessel combinations in Allen & Romano eq. (76). The direct form
# cancels through O(α²), so a small separation uses the even series instead.
function _overlap_coefficients(α::Real)
    if abs(α) < 0.3
        α2 = α * α
        α4 = α2 * α2
        α6 = α4 * α2
        α8 = α4 * α4
        j0 = 1 - α2 / 6 + α4 / 120 - α6 / 5040 + α8 / 362880
        j1_over_α = 1 / 3 - α2 / 30 + α4 / 840 - α6 / 45360 + α8 / 3991680
        j2_over_α2 = 1 / 15 - α2 / 210 + α4 / 7560 - α6 / 498960 + α8 / 51891840
        return (
            5 * j0 - 10 * j1_over_α + 5 * j2_over_α2,
            -10 * j0 + 40 * j1_over_α - 50 * j2_over_α2,
            2.5 * j0 - 25 * j1_over_α + 87.5 * j2_over_α2,
        )
    end
    α2 = α * α
    sine = sin(α)
    cosine = cos(α)
    j0 = sine / α
    j1 = sine / α2 - cosine / α
    j2 = (3 / α2 - 1) * sine / α - 3 * cosine / α2
    inv = 1 / (2 * α2)
    return (
        inv * (10 * α2 * j0 - 20 * α * j1 + 10 * j2),
        inv * (-20 * α2 * j0 + 80 * α * j1 - 100 * j2),
        inv * (5 * α2 * j0 - 50 * α * j1 + 175 * j2),
    )
end

function _pair_contractions(first::Detector, second::Detector)
    left = detector_tensor(first)
    right = detector_tensor(second)
    separation = first.vertex - second.vertex
    distance = norm(separation)
    direction = distance == 0 ? zero(separation) : separation / distance
    contract = sum(left .* right)
    left_arm = ntuple(
        i -> left[i, 1] * direction[1] +
            left[i, 2] * direction[2] +
            left[i, 3] * direction[3],
        3,
    )
    right_arm = ntuple(
        i -> right[i, 1] * direction[1] +
            right[i, 2] * direction[2] +
            right[i, 3] * direction[3],
        3,
    )
    mixed = left_arm[1] * right_arm[1] +
        left_arm[2] * right_arm[2] +
        left_arm[3] * right_arm[3]
    quartic = (
        direction[1] * left_arm[1] + direction[2] * left_arm[2] + direction[3] * left_arm[3]
    ) *
        (
            direction[1] * right_arm[1] +
                direction[2] * right_arm[2] +
                direction[3] * right_arm[3]
        )
    return contract, mixed, quartic, distance
end

"""
    isotropic_overlap_reduction_function(first, second, frequencies) -> Vector{Float64}

Normalized overlap reduction function of two `GWDetectors.Detector`s. Vertex
elevation and arm tilt enter through `detector_tensor` and the vertex position. The
value is the Allen–Romano closed form, so it does not depend on a sky grid.
"""
function isotropic_overlap_reduction_function(
    first::Detector,
    second::Detector,
    frequencies::AbstractVector{<:Real},
)
    contract, mixed, quartic, distance = _pair_contractions(first, second)
    out = Vector{Float64}(undef, length(frequencies))
    for (i, frequency) in enumerate(frequencies)
        α = 2π * frequency * distance / SPEED_OF_LIGHT
        ρ1, ρ2, ρ3 = _overlap_coefficients(α)
        out[i] = ρ1 * contract + ρ2 * mixed + ρ3 * quartic
    end
    return out
end

"""
Quadrature of the same normalized overlap on `sky`. `weight` is `dΩ / 4π`.
The closed form above is the production value; pass a sky sample only to
compare a chosen quadrature.
"""
function isotropic_overlap_reduction_function(
    first::Detector,
    second::Detector,
    frequencies::AbstractVector{<:Real},
    sky::SkySample,
)
    plus_1, cross_1, delay_1 = _sky_antenna(first, sky)
    plus_2, cross_2, delay_2 = _sky_antenna(second, sky)
    geometric = @. plus_1 * plus_2 + cross_1 * cross_2
    relative_delay = delay_1 .- delay_2
    weight = sky.weight
    out = Vector{Float64}(undef, length(frequencies))
    for (i, frequency) in enumerate(frequencies)
        acc = 0.0
        @inbounds for k in eachindex(geometric)
            acc += weight[k] * geometric[k] * cos(2π * frequency * relative_delay[k])
        end
        out[i] = NORMALIZED_ORF_SCALE * acc
    end
    return out
end

# Unit-Stokes cross power carries a factor of 1/2, which cancels the factor
# of four multiplying the product of two responses in the generalized ORF.
_stokes_pattern(::Val{:I}, plus_a, cross_a, plus_b, cross_b) = (
    plus_a * plus_b + cross_a * cross_b,
    cos,
)
_stokes_pattern(::Val{:Q}, plus_a, cross_a, plus_b, cross_b) = (
    plus_a * plus_b - cross_a * cross_b,
    cos,
)
_stokes_pattern(::Val{:U}, plus_a, cross_a, plus_b, cross_b) = (
    plus_a * cross_b + cross_a * plus_b,
    cos,
)
_stokes_pattern(::Val{:V}, plus_a, cross_a, plus_b, cross_b) = (
    cross_a * plus_b - plus_a * cross_b,
    sin,
)

function _stokes_overlap(antenna, pairs, frequencies, sqrt_weight, stokes)
    npair, nfreq = length(pairs), length(frequencies)
    entries = npair * nfreq
    gram = zeros(entries, entries)
    batch_size = min(length(sqrt_weight), 256)
    response = Matrix{Float64}(undef, entries, batch_size)
    for directions in Iterators.partition(eachindex(sqrt_weight), batch_size)
        batch = @view response[:, 1:length(directions)]
        for (pair, (first, second)) in enumerate(pairs)
            plus_a, cross_a, delay_a = antenna[first]
            plus_b, cross_b, delay_b = antenna[second]
            @inbounds for (column, k) in enumerate(directions)
                pattern, phase = _stokes_pattern(
                    stokes,
                    plus_a[k],
                    cross_a[k],
                    plus_b[k],
                    cross_b[k],
                )
                amplitude = sqrt_weight[k] * pattern
                delay = 2π * (delay_a[k] - delay_b[k])
                for (bin, frequency) in enumerate(frequencies)
                    batch[pair + (bin - 1) * npair, column] = amplitude *
                        phase(delay * frequency)
                end
            end
        end
        BLAS.syrk!('U', 'N', 1.0, batch, 1.0, gram)
    end
    LinearAlgebra.copytri!(gram, 'U')
    return reshape(gram, npair, nfreq, npair, nfreq)
end

function _stokes_overlaps(network, frequencies, sky, components)
    antenna = Dict(
        name => _sky_antenna(network[name].detector, sky)
        for name in network.names
    )
    pairs = detector_pairs(network)
    sqrt_weight = sqrt.(sky.weight)
    return map(components) do stokes
        _stokes_overlap(antenna, pairs, frequencies, sqrt_weight, stokes)
    end
end

"""
    stokes_overlap_reduction_functions(network, frequencies, sky)

Generalized overlaps `(; II, QQ, UU, VV)` of the real pair cross powers.
Each array has indices `[pair, bin, other_pair, other_bin]` in [`detector_pairs`](@ref)
order and equals four times the sky average of the product of responses to unit
Stokes power at zero polarization angle. For `V` the response contains the sine
of the relative arrival phase. The other three responses contain its cosine.
Multiply by `NORMALIZED_ORF_SCALE^2` for pair spectra with mean `γ_ab S_h`.
"""
function stokes_overlap_reduction_functions(
    network::Network,
    frequencies::AbstractVector{<:Real},
    sky::SkySample,
)
    return _stokes_overlaps(
        network,
        frequencies,
        sky,
        (; II = Val(:I), QQ = Val(:Q), UU = Val(:U), VV = Val(:V)),
    )
end

"""Intensity component `II` of [`stokes_overlap_reduction_functions`](@ref)."""
function generalized_overlap_reduction_function(
    network::Network,
    frequencies::AbstractVector{<:Real},
    sky::SkySample,
)
    return only(_stokes_overlaps(network, frequencies, sky, (Val(:I),)))
end

"""
    overlap_reduction_function(detector_1, detector_2, frequencies)

Normalized isotropic ORF of one detector pair, including elevation and tilt.
"""
function overlap_reduction_function(
    detector_1::Detector,
    detector_2::Detector,
    frequencies::AbstractVector{<:Real},
)
    return isotropic_overlap_reduction_function(detector_1, detector_2, frequencies)
end

"""
    pairwise_overlap_reduction_function(detectors, frequencies)

`Γ[i, j, f]` with shape `(n_detector, n_detector, nfreq)`.
"""
function pairwise_overlap_reduction_function(
    detectors::AbstractVector{<:Detector},
    frequencies::AbstractVector{<:Real},
)
    det_list = collect(detectors)
    n = length(det_list)
    nfreq = length(frequencies)
    out = zeros(Float64, n, n, nfreq)
    for i in 1:n
        for j in i:n
            orf = overlap_reduction_function(det_list[i], det_list[j], frequencies)
            out[i, j, :] .= orf
            out[j, i, :] .= orf
        end
    end
    return out
end

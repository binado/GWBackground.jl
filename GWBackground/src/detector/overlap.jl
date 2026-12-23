# Normalized isotropic ORF from the detector response tensors.
# γ = 1 for co-located, co-aligned, L-shaped detectors. The closed form is the
# tensor contraction of Allen & Romano, Phys. Rev. D 59, 102001 (1999), eq. (75).
const NORMALIZED_ORF_SCALE = 5 / 2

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

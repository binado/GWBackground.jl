# g(f) = 0.16 Σ_{a<b} γ_ab² / (S_a S_b), where 0.16 = (2/5)² squares the 2/5
# isotropic detector response. The network variance is V(f) = 1/g(f) and
# effective_psd(f) = √V(f). `γ` is indexed `[a, b, f]` and `S` is `[f, a]`.
function _orf_psd_pairwise_weight(γ::AbstractArray{Float64, 3}, S::AbstractMatrix{Float64})
    n, _, nfreq = size(γ)
    size(S) == (nfreq, n) || throw(DimensionMismatch("PSDs must be (nfreq, n_detector)"))
    out = Vector{Float64}(undef, nfreq)
    @inbounds for k in 1:nfreq
        g = 0.0
        for a in 1:n, b in (a + 1):n
            g += γ[a, b, k]^2 / S[k, a] / S[k, b]
        end
        out[k] = ISOTROPIC_DETECTOR_RESPONSE^2 * g
    end
    return out
end

"""
    effective_psd(network, f) -> Vector{Float64}

Network effective noise spectral density ``S_{\\mathrm{eff}}(f)`` in Hz⁻¹,

```math
S_{\\mathrm{eff}}(f) = \\left(\\frac{2}{5}\\sqrt{\\sum_{a<b}\\frac{\\gamma_{ab}(f)^2}{S_a(f) S_b(f)}}\\right)^{-1}.
```

Squaring the bracket gives ``S_{\\mathrm{eff}}^{-2} = 0.16\\,\\sum_{a<b}\\gamma_{ab}^2/(S_a S_b)``, where ``0.16 = (2/5)^2``. Requires at least two detectors.
"""
function effective_psd(network::Network, f::AbstractVector{<:Real})
    length(network) >= 2 ||
        throw(ArgumentError("effective_psd requires at least two detectors"))
    γ = orf(network.detectors, f)
    S = [Float64(curve(fᵢ; outside = :inf)) for fᵢ in f, curve in network.psds]
    return inv.(sqrt.(_orf_psd_pairwise_weight(γ, S)))
end

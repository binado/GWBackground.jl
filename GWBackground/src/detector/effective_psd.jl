function _orf_psd_pairwise_weight(
    orf::AbstractArray{Float64, 3},
    psds::AbstractMatrix{Float64},
)
    # orf[i,j,f], psds[f, i] matches Python stacking on axis=-1
    # Returns g(f) = 0.16 Σ_{a<b} γ_ab² / (S_a S_b), where 0.16 = (2/5)² squares the
    # 2/5 inclination-average prefactor. The network variance is V(f) = 1/g(f) and
    # effective_psd(f) = sqrt(V(f)).
    nfreq = size(orf, 3)
    n_det = size(orf, 1)
    size(psds, 1) == nfreq || throw(DimensionMismatch("psds row count"))
    size(psds, 2) == n_det || throw(DimensionMismatch("psds column count"))
    out = Vector{Float64}(undef, nfreq)
    @inbounds for f in 1:nfreq
        acc = 0.0
        for i in 1:n_det
            si = 1.0 / psds[f, i]
            for j in (i + 1):n_det
                γ = orf[i, j, f]
                sj = 1.0 / psds[f, j]
                acc += si * γ^2 * sj
            end
        end
        out[f] = 0.16 * acc
    end
    return out
end

"""
    effective_psd(network, frequencies) -> Vector{Float64}

Network effective noise spectral density ``S_{\\mathrm{eff}}(f)`` in Hz⁻¹,

```math
S_{\\mathrm{eff}}(f) = \\left(\\frac{2}{5}\\sqrt{\\sum_{a<b}\\frac{\\gamma_{ab}(f)^2}{S_a(f) S_b(f)}}\\right)^{-1}.
```

Squaring the bracket gives ``S_{\\mathrm{eff}}^{-2} = 0.16\\,\\sum_{a<b}\\gamma_{ab}^2/(S_a S_b)``, where ``0.16 = (2/5)^2``. Requires at least two detectors.
"""
function effective_psd(network::Network, frequencies::AbstractVector{<:Real})
    length(network) >= 2 ||
        throw(ArgumentError("effective_psd requires at least two detectors"))
    f = Float64.(collect(frequencies))
    orf = pairwise_overlap_reduction_function(network.detectors, f)
    psd_vecs = [psd.(f, curve; outside = :inf) for curve in network.psds]
    psds = Matrix(reduce(hcat, psd_vecs)) # nfreq × n_det
    denom = _orf_psd_pairwise_weight(orf, psds)
    eff = similar(denom)
    @inbounds for i in eachindex(eff)
        if denom[i] == 0.0
            eff[i] = Inf
        else
            eff[i] = sqrt(1.0 / denom[i])
        end
    end
    return eff
end

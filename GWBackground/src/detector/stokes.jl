const _STOKES_LMAX = 8

# Long-wavelength tensors give even products of degree ≤8 for II and QQ+UU
# and ≤6 for VV. Multiplication by a harmonic raises the degree to at most 16.
# The azimuth sum removes all nonconstant Fourier modes, leaving a polynomial
# in sin(declination) that nine Gauss–Legendre nodes integrate exactly.
function _stokes_expansion(network, pairs, basis)
    L = _STOKES_LMAX
    nϕ = 2L + 1
    u, w = gausslegendre(L + 1)
    nsky = length(u) * nϕ
    nmodes = (L + 1)^2
    P = length(pairs)
    Y = Matrix{Float64}(undef, nmodes, nsky)
    W = Array{Float64}(undef, nsky, 3, P, P)
    for j in 0:(nϕ - 1), i in eachindex(u)
        s = length(u) * j + i
        ra, dec = 2π * j / nϕ, asin(u[i])
        n = SVector(cos(dec) * cos(ra), cos(dec) * sin(ra), u[i])
        # SpheriCart uses dΩ normalization. Absorb both sqrt(4π) factors here.
        Y[:, s] = (4π * w[i] / (2nϕ)) * basis(n)
        antenna = Dict(
            name => antenna_pattern(ra, dec, 0.0, 0.0, network[name].detector)
            for name in network.names
        )
        patterns = map(pairs) do (a, b)
            pa, xa = antenna[a]
            pb, xb = antenna[b]
            (pa * pb + xa * xb, pa * pb - xa * xb, pa * xb + xa * pb, xa * pb - pa * xb)
        end
        for r in eachindex(pairs), p in eachindex(pairs)
            a, b = patterns[p], patterns[r]
            W[s, 1, p, r] = a[1] * b[1]
            W[s, 2, p, r] = a[2] * b[2] + a[3] * b[3]
            W[s, 3, p, r] = a[4] * b[4]
        end
    end
    return reshape(Y * reshape(W, nsky, :), nmodes, 3, P, P)
end

function _stokes_transform(C, p, r, q, basis)
    x = norm(q)
    iszero(x) && return ntuple(k -> C[1, k, p, r] / sqrt(4π), Val(3))
    Y = basis(q)
    total = zero(SVector{3, Float64})
    for ℓ in 0:2:_STOKES_LMAX
        inner = zero(total)
        @inbounds for m in (ℓ^2 + 1):(ℓ + 1)^2
            inner += Y[m] * SVector(C[m, 1, p, r], C[m, 2, p, r], C[m, 3, p, r])
        end
        sign = iseven(ℓ ÷ 2) ? 1 : -1
        total += sign * sphericalbesselj(ℓ, x) * inner
    end
    return Tuple(total)
end

"""
    stokes_overlap_reduction_functions(network, frequencies)

Isotropic real cross-power overlaps `(; II, linear, VV)`, with `linear = QQ + UU`,
indexed by `[pair, bin, other_pair, other_bin]` in [`detector_pairs`](@ref) order.
The sky measure is `dΩ / 4π`. Multiply by `NORMALIZED_ORF_SCALE^2` for normalized pair spectra.

For long-wavelength detector tensors the invariant antenna products contain only
even spherical harmonics through degree eight. The plane-wave expansion weights
each degree by `(-1)^(ℓ/2) jℓ(|q|)` at the difference and sum of baseline phase
vectors. Cosine products add the transforms, while the sine product for VV
subtracts them. The projection grid is independent of frequency.
"""
function stokes_overlap_reduction_functions(
    network::Network,
    frequencies::AbstractVector{<:Real},
)
    pairs = detector_pairs(network)
    basis = SphericalHarmonics(_STOKES_LMAX; static = true)
    C = _stokes_expansion(network, pairs, basis)
    k = [
        2π /
            SPEED_OF_LIGHT *
            SVector{3, Float64}(network[a].detector.vertex - network[b].detector.vertex)
        for (a, b) in pairs
    ]
    P, F = length(pairs), length(frequencies)
    II, linear, VV = (Matrix{Float64}(undef, P * F, P * F) for _ in 1:3)
    Threads.@threads :greedy for col in 1:(P * F)
        j, r = fldmod1(col, P)
        kr = frequencies[j] * k[r]
        for row in 1:col
            i, p = fldmod1(row, P)
            kp = frequencies[i] * k[p]
            minus = _stokes_transform(C, p, r, kp - kr, basis)
            plus = _stokes_transform(C, p, r, kp + kr, basis)
            II[row, col] = II[col, row] = (minus[1] + plus[1]) / 2
            linear[row, col] = linear[col, row] = (minus[2] + plus[2]) / 2
            VV[row, col] = VV[col, row] = (minus[3] - plus[3]) / 2
        end
    end
    shape = (P, F, P, F)
    return (;
        II = reshape(II, shape),
        linear = reshape(linear, shape),
        VV = reshape(VV, shape),
    )
end

"""Intensity component `II` of [`stokes_overlap_reduction_functions`](@ref)."""
function generalized_overlap_reduction_function(
    network::Network,
    frequencies::AbstractVector{<:Real},
)
    return stokes_overlap_reduction_functions(network, frequencies).II
end

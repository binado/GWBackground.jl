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
        # SpheriCart harmonics are orthonormal under dΩ. The factor 4π = √4π · √4π
        # takes both this projection and the evaluation in `_stokes_transform`
        # to the dΩ / 4π normalization.
        Y[:, s] = (4π * w[i] / (2nϕ)) * basis(n)
        antenna = Dict(
            name => antenna_pattern(ra, dec, 0.0, 0.0, network[name].detector)
            for name in network.names
        )
        patterns = map(pairs) do (a, b)
            pa, xa = antenna[a]
            pb, xb = antenna[b]
            (;
                I = pa * pb + xa * xb,
                Q = pa * pb - xa * xb,
                U = pa * xb + xa * pb,
                V = xa * pb - pa * xb,
            )
        end
        for r in eachindex(pairs), p in eachindex(pairs)
            a, b = patterns[p], patterns[r]
            W[s, 1, p, r] = a.I * b.I
            W[s, 2, p, r] = a.Q * b.Q + a.U * b.U
            W[s, 3, p, r] = a.V * b.V
        end
    end
    C = reshape(Y * reshape(W, nsky, :), nmodes, 3, P, P)
    return [SVector{3}(view(C, m, :, p, r)) for m in 1:nmodes, p in 1:P, r in 1:P]
end

function _stokes_transform(C, p, r, q, basis)
    x = norm(q)
    iszero(x) && return C[1, p, r] / sqrt(4π)
    Y = basis(q)
    total = zero(SVector{3, Float64})
    for ℓ in 0:2:_STOKES_LMAX
        inner = zero(total)
        @inbounds for m in (ℓ^2 + 1):(ℓ + 1)^2
            inner += Y[m] * C[m, p, r]
        end
        sign = iseven(ℓ ÷ 2) ? 1 : -1
        total += sign * sphericalbesselj(ℓ, x) * inner
    end
    return total
end

"""
    Stokes()

Selects the Stokes-resolved overlaps in [`orf`](@ref)`(Stokes(), network, f)`.
"""
struct Stokes end

"""
    orf(Stokes(), network, f)

Isotropic real cross-power overlaps `(; II, linear, VV)` of the detector pairs, with
`f` in Hz. Arrays are indexed by `[pair, bin, other_pair, other_bin]` in
[`detector_pairs`](@ref) order.

For pair `(a, b)`, let `F₊` and `F×` be the antenna patterns at zero polarization
angle and `Δτ` the arrival-time difference between `a` and `b`. The pair responses
to unit Stokes power at a frequency `f` are

- `I`: `(F₊ᵃF₊ᵇ + F×ᵃF×ᵇ) cos(2πfΔτ)`
- `Q`: `(F₊ᵃF₊ᵇ - F×ᵃF×ᵇ) cos(2πfΔτ)`
- `U`: `(F₊ᵃF×ᵇ + F×ᵃF₊ᵇ) cos(2πfΔτ)`
- `V`: `(F×ᵃF₊ᵇ - F₊ᵃF×ᵇ) sin(2πfΔτ)`

Each overlap is the sky average, with measure `dΩ / 4π`, of the product of the two
pair responses. This is four times the average for responses that include the
factor 1/2 of unit Stokes cross power. `linear` is `QQ + UU`: `QQ` and `UU`
separately depend on the polarization basis, and the finite expansion holds for
their sum. Multiply by `NORMALIZED_ORF_SCALE^2` for normalized pair spectra.

For long-wavelength detector tensors the invariant antenna products contain only
even spherical harmonics through degree eight. The plane-wave expansion weights
each degree by `(-1)^(ℓ/2) jℓ(|q|)`, where `q` is the difference or sum of the two
pairs' baseline phase vectors `2πf (x_a - x_b) / c`. Cosine products add the two
transforms, while the sine product for `VV` subtracts them. The projection grid is
independent of frequency.
"""
function orf(::Stokes, network::Network, f::AbstractVector{<:Real})
    pairs = detector_pairs(network)
    basis = SphericalHarmonics(_STOKES_LMAX; static = true)
    C = _stokes_expansion(network, pairs, basis)
    k = [
        2π /
            SPEED_OF_LIGHT *
            SVector{3, Float64}(network[a].detector.vertex - network[b].detector.vertex)
        for (a, b) in pairs
    ]
    P, F = length(pairs), length(f)
    II, linear, VV = (Matrix{Float64}(undef, P * F, P * F) for _ in 1:3)
    Threads.@threads :greedy for col in 1:(P * F)
        j, r = fldmod1(col, P)
        kr = f[j] * k[r]
        for row in 1:col
            i, p = fldmod1(row, P)
            kp = f[i] * k[p]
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

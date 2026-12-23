using GWBackground: SkySample, _sky_antenna, detector_pairs
using FastGaussQuadrature: gausslegendre
using LinearAlgebra: BLAS, LinearAlgebra
function _gauss_sky(n_mu, n_phi)
    cosine, cosine_weight = gausslegendre(n_mu)
    n = n_mu * n_phi
    right_ascension = Vector{Float64}(undef, n)
    declination = Vector{Float64}(undef, n)
    weight = Vector{Float64}(undef, n)
    dφ = 2π / n_phi
    k = 1
    for i in 1:n_mu
        declination_i = asin(clamp(cosine[i], -1, 1))
        for j in 1:n_phi
            right_ascension[k] = (j - 0.5) * dφ
            declination[k] = declination_i
            weight[k] = cosine_weight[i] * dφ / (4π)
            k += 1
        end
    end
    return SkySample(right_ascension, declination, weight)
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

function gl_stokes(network, frequencies, n)
    s = _stokes_overlaps(
        network,
        frequencies,
        _gauss_sky(n, 2n),
        (; II = Val(:I), QQ = Val(:Q), UU = Val(:U), VV = Val(:V)),
    )
    return (; s.II, linear = s.QQ + s.UU, s.VV)
end

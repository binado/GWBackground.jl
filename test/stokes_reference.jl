using TestItems

@testmodule StokesReference begin
    export _gauss_sky,
        _sky_antenna,
        sampled_orf,
        _stokes_pattern,
        _stokes_overlap,
        gl_stokes,
        connected_stokes

    using GWBackground: NORMALIZED_ORF_SCALE, detector_pairs
    using GWDetectors: antenna_pattern, time_delay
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
        return (; right_ascension, declination, weight)
    end

    function _sky_antenna(detector, sky)
        n = length(sky.weight)
        plus = Vector{Float64}(undef, n)
        cross = Vector{Float64}(undef, n)
        delay = Vector{Float64}(undef, n)
        for k in 1:n
            ra, dec = sky.right_ascension[k], sky.declination[k]
            plus[k], cross[k] = antenna_pattern(ra, dec, 0.0, 0.0, detector)
            delay[k] = time_delay(ra, dec, 0.0, detector)
        end
        return plus, cross, delay
    end

    # Sky quadrature of the normalized overlap reduction function of one pair.
    function sampled_orf(first, second, frequencies, sky)
        plus_1, cross_1, delay_1 = _sky_antenna(first, sky)
        plus_2, cross_2, delay_2 = _sky_antenna(second, sky)
        geometric = @. sky.weight * (plus_1 * plus_2 + cross_1 * cross_2)
        delay = delay_1 .- delay_2
        return map(frequencies) do frequency
            NORMALIZED_ORF_SCALE * sum(@. geometric * cos(2π * frequency * delay))
        end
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

    function gl_stokes(network, frequencies, n)
        sky = _gauss_sky(n, 2n)
        antenna = Dict(
            name => _sky_antenna(network[name].detector, sky)
            for name in network.names
        )
        pairs = detector_pairs(network)
        sqrt_weight = sqrt.(sky.weight)
        overlap(stokes) = _stokes_overlap(antenna, pairs, frequencies, sqrt_weight, stokes)
        return (;
            II = overlap(Val(:I)),
            linear = overlap(Val(:Q)) + overlap(Val(:U)),
            VV = overlap(Val(:V)),
        )
    end

    connected_stokes(s) = @. s.II + s.linear / 71 + (69 / 71) * s.VV
end

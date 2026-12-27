function _write_intensity_column!(out, j, frequencies, params, generator)
    strain = polarizations(frequencies, params, generator)
    @inbounds for i in axes(out, 1)
        out[i, j] = abs2(strain[i, 1]) + abs2(strain[i, 2])
    end
    return nothing
end

"""
    intensity(frequencies, sources, generator) -> Matrix{Float64}

Stokes intensity `I = |h₊|² + |hₓ|²` for each source,
shape `(nfreq, nsource)`. `frequencies` is a
uniform `AbstractRange`. One `polarizations` evaluation per source.

Sources are evaluated in parallel across Julia threads, so `generator` must be safe to
share across tasks. `sources` hold events with the names of `GWSourceParameters.Catalog`. All of
them are converted and checked before any waveform is evaluated, so invalid binaries raise
their own error type. Errors raised inside `polarizations`, such as for a binary the model does
not support, reach the caller wrapped in a `TaskFailedException`.
"""
function intensity(
    frequencies::AbstractRange{<:Real},
    sources,
    generator::AbstractWaveformGenerator{FrequencyDomain},
)
    freq_range = range(
        Float64(first(frequencies));
        step = Float64(step(frequencies)),
        length = length(frequencies),
    )
    params = [CBCParameters(Catalog(), source) for source in sources]
    out = Matrix{Float64}(undef, length(freq_range), length(params))
    Threads.@threads :dynamic for j in eachindex(params)
        _write_intensity_column!(out, j, freq_range, params[j], generator)
    end
    return out
end

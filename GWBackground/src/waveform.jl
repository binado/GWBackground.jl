"""
    supports_tidal_parameters(generator) -> Bool

Whether `polarizations` accepts `lambda_1` and `lambda_2` for the generator.
"""
supports_tidal_parameters(generator::AbstractWaveformGenerator) = supports_tides(generator)

function _waveform_masses(source::NamedTuple)
    if haskey(source, :detector_frame_mass_1)
        return source.detector_frame_mass_1, source.detector_frame_mass_2
    elseif haskey(source, :source_frame_mass_1)
        scale = 1 + source.redshift
        return scale * source.source_frame_mass_1, scale * source.source_frame_mass_2
    end
    return source.mass_1, source.mass_2
end

"""
    waveform_parameters(source, generator)

Prepare a catalog source for the waveform generator; the result is backend-owned and
can be passed directly to `polarizations` or `polarizations!`.

Convert one source to checked physical binary parameters, then prepare the generator.
Masses are in solar masses and distance is in Mpc. Use `detector_frame_mass_1/2`, `source_frame_mass_1/2` with `redshift`, or
detector-frame `mass_1/2`, in that order. `spin_1z` and `spin_2z` map to signed
aligned spins (or magnitudes and tilts when present) and take precedence over
`a_1/2` and `tilt_1/2` for the corresponding component.
Bilby signed `chi_1/2` and eccentricity are also forwarded.
`theta_jn` falls back to `inclination` and defaults to face-on (`0`). `coa_phase` takes
precedence over `phase`, with a default of `0`. The angles are in radians.
Tidal and other model compatibility checks belong to the upstream generator.
"""
function waveform_parameters(source::NamedTuple, generator::AbstractWaveformGenerator)
    mass_1, mass_2 = _waveform_masses(source)
    params = (;
        mass_1,
        mass_2,
        luminosity_distance = source.luminosity_distance,
        theta_jn = get(source, :theta_jn, get(source, :inclination, 0.0)),
        phase = get(source, :coa_phase, get(source, :phase, 0.0)),
    )
    for key in (
            :a_1,
            :a_2,
            :tilt_1,
            :tilt_2,
            :phi_12,
            :phi_jl,
            :chi_1,
            :chi_2,
            :eccentricity,
            :lambda_1,
            :lambda_2,
        )
        if haskey(source, key)
            params = merge(params, NamedTuple{(key,)}((source[key],)))
        end
    end
    precessing = any(
        k -> haskey(source, k),
        (:a_1, :a_2, :tilt_1, :tilt_2, :phi_12, :phi_jl),
    )
    if haskey(source, :spin_1z)
        spin = source.spin_1z
        params = precessing ?
            merge(params, (; a_1 = abs(spin), tilt_1 = spin < 0 ? Float64(π) : 0.0)) :
            merge(params, (; chi_1 = spin))
    end
    if haskey(source, :spin_2z)
        spin = source.spin_2z
        params = precessing ?
            merge(params, (; a_2 = abs(spin), tilt_2 = spin < 0 ? Float64(π) : 0.0)) :
            merge(params, (; chi_2 = spin))
    end
    return waveform_parameters(generator, source_parameters(params))
end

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
share across tasks. Source parameters are validated serially before any waveform is
evaluated, so invalid sources raise their own error type. Errors raised inside
`polarizations` reach the caller wrapped in a `TaskFailedException`.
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
    params = [waveform_parameters(source, generator) for source in sources]
    out = Matrix{Float64}(undef, length(freq_range), length(params))
    Threads.@threads :dynamic for j in eachindex(params)
        _write_intensity_column!(out, j, freq_range, params[j], generator)
    end
    return out
end

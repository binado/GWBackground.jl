using FrequencyDomainWaveforms: IMRPhenomD, IMRPhenomXAS, IMRPhenomXAS_NRTidalv3, TaylorF2

"""
    supports_tidal_parameters(generator) -> Bool

Whether `polarizations` accepts `lambda_1` and `lambda_2` for the generator.
"""
supports_tidal_parameters(::AbstractWaveformGenerator) = false
supports_tidal_parameters(::IMRPhenomXAS_NRTidalv3) = true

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
    waveform_parameters(source, generator) -> NamedTuple

Convert one source to Bilby waveform parameters. Masses are in solar masses and distance
is in Mpc. Use `detector_frame_mass_1/2`, `source_frame_mass_1/2` with `redshift`, or
detector-frame `mass_1/2`, in that order. `spin_1z` and `spin_2z` map to spin magnitudes and
tilts and take precedence over `a_1/2` and `tilt_1/2` for the corresponding component.
`theta_jn` falls back to `inclination` and defaults to face-on (`0`). `coa_phase` takes
precedence over `phase`, with a default of `0`. The angles are in radians.
`lambda_1` and `lambda_2` default to zero and are forwarded when
[`supports_tidal_parameters`](@ref) is true. Other generators reject nonzero tides.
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
    for key in (:a_1, :a_2, :tilt_1, :tilt_2, :phi_12, :phi_jl)
        if haskey(source, key)
            params = merge(params, NamedTuple{(key,)}((source[key],)))
        end
    end
    if haskey(source, :spin_1z)
        spin = source.spin_1z
        params = merge(params, (; a_1 = abs(spin), tilt_1 = spin < 0 ? Float64(π) : 0.0))
    end
    if haskey(source, :spin_2z)
        spin = source.spin_2z
        params = merge(params, (; a_2 = abs(spin), tilt_2 = spin < 0 ? Float64(π) : 0.0))
    end
    lambda_1 = get(source, :lambda_1, 0.0)
    lambda_2 = get(source, :lambda_2, 0.0)
    if supports_tidal_parameters(generator)
        return merge(params, (; lambda_1, lambda_2))
    elseif !iszero(lambda_1) || !iszero(lambda_2)
        throw(ArgumentError(
            "$(approximant(generator)) requires zero tidal deformabilities",
        ))
    end
    return params
end

# These native aligned-spin generators create their waveform state per call.
_threaded_intensity_default(::AbstractWaveformGenerator) = false
_threaded_intensity_default(
    ::Union{TaylorF2, IMRPhenomD, IMRPhenomXAS, IMRPhenomXAS_NRTidalv3},
) = true

function _write_intensity_column!(out, j, frequencies, source, generator)
    strain = polarizations(frequencies, waveform_parameters(source, generator), generator)
    @inbounds for i in axes(out, 1)
        out[i, j] = abs2(strain[i, 1]) + abs2(strain[i, 2])
    end
    return nothing
end

"""
    intensity(frequencies, sources, generator; threaded) -> Matrix{Float64}

Stokes intensity `I = |h₊|² + |hₓ|²` for each source,
shape `(nfreq, nsource)`. `frequencies` is a
uniform `AbstractRange`. One `polarizations` evaluation per source.

With multiple Julia threads, vectors of sources are evaluated in parallel by
default for the native aligned-spin generators. Other generators default to
serial evaluation; pass `threaded = true` only if their `polarizations`
calls can safely share the generator across tasks. Use `threaded = false`
to force serial evaluation. Non-vector iterables always run serially.
"""
function intensity(
    frequencies::AbstractRange{<:Real},
    sources,
    generator::AbstractWaveformGenerator{FrequencyDomain};
    threaded::Bool = _threaded_intensity_default(generator),
)
    freq_range = range(
        Float64(first(frequencies));
        step = Float64(step(frequencies)),
        length = length(frequencies),
    )
    nsource = length(sources)
    out = Matrix{Float64}(undef, length(freq_range), nsource)
    if threaded && sources isa AbstractVector && Threads.nthreads() > 1 && nsource > 1
        start = firstindex(sources)
        Threads.@threads :dynamic for j in 1:nsource
            _write_intensity_column!(
                out,
                j,
                freq_range,
                sources[start + (j - 1)],
                generator,
            )
        end
    else
        for (j, source) in enumerate(sources)
            _write_intensity_column!(out, j, freq_range, source, generator)
        end
    end
    return out
end

# Reference intensity catalog: face-on intensities at one reference redshift and
# gravitational-wave luminosity distance.

"""
    ReferenceIntensityCatalog

Face-on intensities at one reference redshift and gravitational-wave luminosity
distance. `intensity` is `(nfreq, nsources)`. `intrinsic` holds the original draws, one
column per source parameter, and `proposal` is the `GWDistributions.Population` they were
drawn from. `inclination` is the model that turns face-on intensities into averages over
orientation, such as [`QuadrupolarInclination`](@ref); it must have an
[`inclination_moments`](@ref) method.
"""
struct ReferenceIntensityCatalog{S <: NamedTuple, P <: Population, M}
    frequencies::Vector{Float64}
    intensity::Matrix{Float64}
    intrinsic::S
    proposal::P
    inclination::M
    reference_redshift::Float64
    reference_distance::Float64

    function ReferenceIntensityCatalog(
        frequencies::Vector{Float64},
        intensity::Matrix{Float64},
        intrinsic::S,
        proposal::P,
        inclination::M,
        reference_redshift::Float64,
        reference_distance::Float64,
    ) where {S <: NamedTuple, P <: Population, M}
        inclination_moments(inclination) # a MethodError here means it is not a model
        length(frequencies) >= 2 ||
            throw(ArgumentError("reference frequencies must contain at least two points"))
        all(isfinite, frequencies) && all(>(0), frequencies) ||
            throw(ArgumentError("reference frequencies must be finite and positive"))
        all(k -> frequencies[k] > frequencies[k - 1], 2:length(frequencies)) ||
            throw(ArgumentError("reference frequencies must be strictly increasing"))
        size(intensity, 1) == length(frequencies) ||
            throw(DimensionMismatch("intensity rows must match the frequency grid"))
        all(isfinite, intensity) && all(>=(0), intensity) ||
            throw(ArgumentError("intensity must be finite and non-negative"))
        nsource = size(intensity, 2)
        _check_intrinsic_population(proposal)
        issetequal(keys(intrinsic), colnames(proposal)) ||
            throw(ArgumentError(
                "intrinsic columns $(keys(intrinsic)) must match the proposal columns " *
                    "$(colnames(proposal))",
            ))
        for values in intrinsic
            length(values) == nsource ||
                throw(DimensionMismatch("intrinsic columns must have one entry per source"))
        end
        isfinite(reference_redshift) && reference_redshift >= 0 ||
            throw(ArgumentError("reference_redshift must be finite and non-negative"))
        isfinite(reference_distance) && reference_distance > 0 ||
            throw(ArgumentError("reference_distance must be finite and positive"))
        return new{S, P, M}(
            frequencies,
            intensity,
            intrinsic,
            proposal,
            inclination,
            reference_redshift,
            reference_distance,
        )
    end
end

function ReferenceIntensityCatalog(;
    frequencies,
    intensity,
    intrinsic::NamedTuple,
    proposal::Population,
    inclination,
    reference_redshift::Real,
    reference_distance::Real,
)
    frequencies = Float64.(collect(frequencies))
    intensity = Matrix{Float64}(intensity)
    return ReferenceIntensityCatalog(
        frequencies,
        intensity,
        intrinsic,
        proposal,
        inclination,
        Float64(reference_redshift),
        Float64(reference_distance),
    )
end

# Face-on events at the reference redshift, one per row of the sample columns.
_reference_sources(samples::NamedTuple, redshift, luminosity_distance) = map(eachindex(
    first(samples),
)) do index
    source = NamedTuple{keys(samples)}(ntuple(k -> samples[k][index], length(samples)))
    return merge(source, (; redshift, luminosity_distance, theta_jn = 0.0))
end

"""
    ReferenceIntensityCatalog(frequencies, generator, samples; proposal, reference_redshift = 0.0, reference_distance = 1.0)
    ReferenceIntensityCatalog(rng, frequencies, generator, proposal, num_samples; reference_redshift = 0.0, reference_distance = 1.0)

Generate face-on intensities with [`intensity`](@ref) and store the [`inclination`](@ref)
model of `generator`; generators without one, such as precessing or higher-mode models,
raise a `MethodError`.

The waveform uses `reference_redshift` (default `0.0`) to convert `source_frame_mass_1` and
`source_frame_mass_2` to detector-frame masses. If `samples` supplies
`detector_frame_mass_1/2` or `mass_1/2` instead, those masses must already be in the
detector frame at `reference_redshift`. Waveforms are evaluated with `theta_jn = 0` at
`reference_distance` in Mpc (default `1.0`); that distance only sets the scale of the stored
intensities and cancels in predictions.

`samples` is a `NamedTuple` of equal-length columns or a `StructVector` of events drawn from
`proposal`, a `GWDistributions.Population` whose columns must match `samples` without a
redshift. The `rng` overload draws `num_samples` events from `proposal` directly. The
catalog stores the original sample columns, so [`ImportanceSampling`](@ref) scores proposal
and target in the same coordinates.
"""
function ReferenceIntensityCatalog(
    frequencies::AbstractRange{<:Real},
    generator::AbstractWaveformGenerator{FrequencyDomain},
    samples::NamedTuple;
    proposal::Population,
    reference_redshift::Real = 0.0,
    reference_distance::Real = 1.0,
)
    # Before any waveform is evaluated, so unsupported generators fail at once.
    inclination_model = inclination(generator)
    isempty(samples) && throw(ArgumentError("samples must contain at least one column"))
    nsource = length(first(samples))
    all(column -> length(column) == nsource, samples) ||
        throw(DimensionMismatch("all sample columns must have the same length"))
    isfinite(reference_redshift) && reference_redshift >= 0 ||
        throw(ArgumentError("reference_redshift must be finite and non-negative"))
    isfinite(reference_distance) && reference_distance > 0 ||
        throw(ArgumentError("reference_distance must be finite and positive"))
    sources = _reference_sources(samples, reference_redshift, reference_distance)
    return ReferenceIntensityCatalog(;
        frequencies = Float64.(collect(frequencies)),
        intensity = intensity(frequencies, sources, generator),
        intrinsic = samples,
        proposal,
        inclination = inclination_model,
        reference_redshift,
        reference_distance,
    )
end

function ReferenceIntensityCatalog(
    frequencies::AbstractRange{<:Real},
    generator::AbstractWaveformGenerator{FrequencyDomain},
    samples::StructVector{<:NamedTuple};
    kwargs...,
)
    return ReferenceIntensityCatalog(
        frequencies,
        generator,
        StructArrays.components(samples);
        kwargs...,
    )
end

function ReferenceIntensityCatalog(
    rng::AbstractRNG,
    frequencies::AbstractRange{<:Real},
    generator::AbstractWaveformGenerator{FrequencyDomain},
    proposal::Population,
    num_samples::Integer;
    reference_redshift::Real = 0.0,
    reference_distance::Real = 1.0,
)
    num_samples > 0 || throw(ArgumentError("num_samples must be positive"))
    _check_intrinsic_population(proposal)
    inclination(generator)
    samples = rand(rng, proposal, Int(num_samples))
    return ReferenceIntensityCatalog(
        frequencies,
        generator,
        samples;
        proposal,
        reference_redshift,
        reference_distance,
    )
end

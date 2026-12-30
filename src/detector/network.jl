# A detector network pairs each GWDetectors.Detector (geometry only) with the
# GWNoise.InterpolatedPSD that describes its sensitivity, under a unique name.

_load_curve(curve::InterpolatedPSD) = curve
_load_curve(name::Union{Symbol, AbstractString}) = InterpolatedPSD(name)

"""
    Network(names, detectors, psds)
    Network(names; psds = (;))

Detectors with unique names, each with its noise curve. [`detector_pairs`](@ref) walks
unordered pairs in sorted-name order.

The `names` form looks each name up in `GWDetectors.detectors` and takes its curve from
`GWDetectors.sensitivities`. `psds` is a `NamedTuple` (or `Dict`) from a name to a bundled
curve name (see `GWNoise.available_psds()`) or an `InterpolatedPSD` and overrides that default.

`network[:H1]` is the named tuple `(; detector, psd)` of one detector, and `network[[:H1, :V1]]`
the sub-network of those detectors, in that order.
"""
struct Network
    names::Vector{Symbol}
    detectors::Vector{Detector{Float64}}
    psds::Vector{InterpolatedPSD}
    function Network(
        names::AbstractVector{Symbol},
        detectors::AbstractVector{<:Detector},
        psds::AbstractVector{InterpolatedPSD},
    )
        length(names) == length(detectors) == length(psds) ||
            throw(DimensionMismatch("names, detectors and psds must have the same length"))
        isempty(names) && throw(ArgumentError("a network needs at least one detector"))
        allunique(names) ||
            throw(ArgumentError("detector names must be unique; got $(names)"))
        return new(collect(names), collect(Detector{Float64}, detectors), collect(psds))
    end
end

function Network(names; psds = (;))
    symbols = Symbol.(collect(names))
    detectors = map(symbols) do name
        haskey(GWDetectors.detectors, name) ||
            throw(ArgumentError("unknown detector name $(repr(name))"))
        GWDetectors.detectors[name]
    end
    curves = map(symbols) do name
        _load_curve(get(psds, name, GWDetectors.sensitivities[name]))
    end
    return Network(symbols, detectors, curves)
end

Base.length(network::Network) = length(network.names)

function Base.getindex(network::Network, name::Symbol)
    index = findfirst(==(name), network.names)
    index === nothing && throw(ArgumentError("network is missing detector $(repr(name))"))
    return (; detector = network.detectors[index], psd = network.psds[index])
end

function Base.getindex(network::Network, names::AbstractVector{Symbol})
    entries = [network[name] for name in names]
    return Network(names, [e.detector for e in entries], [e.psd for e in entries])
end

"""Unordered detector pairs, as name tuples, in sorted-name order."""
function detector_pairs(network::Network)
    names = sort(network.names)
    return [(names[i], names[j]) for i in eachindex(names) for j in (i + 1):length(names)]
end

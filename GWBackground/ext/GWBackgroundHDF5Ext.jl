module GWBackgroundHDF5Ext

using GWBackground: GWBackground, CrossCorrelationMeasurement, BACKGROUND_FORMAT_VERSION
using HDF5: attrs, h5open

# HDF5.jl reverses dimension order against the file's C layout. The file stores
# `pair_spectral_density` as `(pairs, frequencies)` as the Python writer does, so Julia
# holds the transpose `(frequencies, pairs)` while reading and writing.
function GWBackground._write_hdf5(
        path::AbstractString, measurement::CrossCorrelationMeasurement
    )
    h5open(path, "w") do file
        attrs(file)["format_version"] = BACKGROUND_FORMAT_VERSION
        file["frequencies"] = measurement.frequencies
        file["segment_counts"] = measurement.segment_counts
        file["pair_spectral_density"] = permutedims(measurement.cross_correlation_estimator)
    end
    return path
end

function GWBackground._read_hdf5(path::AbstractString, ::Type{CrossCorrelationMeasurement})
    return h5open(path, "r") do file
        haskey(attrs(file), "format_version") ||
            throw(ArgumentError("$path is missing the format_version attribute"))
        version = attrs(file)["format_version"]
        version == BACKGROUND_FORMAT_VERSION || throw(
            ArgumentError(
                "background format_version $(version) is not $(BACKGROUND_FORMAT_VERSION)"
            )
        )
        for key in ("frequencies", "pair_spectral_density", "segment_counts")
            haskey(file, key) ||
                throw(ArgumentError("$path is missing dataset $(repr(key))"))
        end
        frequencies = Float64.(read(file, "frequencies"))
        stored = Float64.(read(file, "pair_spectral_density"))
        size(stored, 1) == length(frequencies) || throw(
            ArgumentError(
                "$path: pair_spectral_density must be (pairs, frequencies) with " *
                    "$(length(frequencies)) frequencies, found size $(reverse(size(stored)))"
            )
        )
        CrossCorrelationMeasurement(
            frequencies, Matrix(permutedims(stored)), Int.(read(file, "segment_counts"))
        )
    end
end

end

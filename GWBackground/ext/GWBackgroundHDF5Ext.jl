module GWBackgroundHDF5Ext

using GWBackground: GWBackground, CrossCorrelationMeasurement, BACKGROUND_FORMAT_VERSION
using HDF5: attrs, h5open

const _DATASETS = (
    "frequencies", "band_lengths", "pair_a", "pair_b", "pair_spectral_density", "segment_counts",
)

# HDF5.jl reverses dimension order against the file's C layout. The file stores
# `pair_spectral_density` as `(pairs, frequencies)` as the Python writer does, so Julia
# holds the transpose `(frequencies, pairs)` while reading and writing.
function GWBackground._write_hdf5(
        path::AbstractString, measurement::CrossCorrelationMeasurement
    )
    h5open(path, "w") do file
        attrs(file)["format_version"] = BACKGROUND_FORMAT_VERSION
        file["frequencies"] = GWBackground.frequencies(measurement)
        file["band_lengths"] = Int64[length(band) for band in measurement.bands]
        file["pair_a"] = String[String(pair[1]) for pair in measurement.pairs]
        file["pair_b"] = String[String(pair[2]) for pair in measurement.pairs]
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
                "background format_version $(version) is not $(BACKGROUND_FORMAT_VERSION); " *
                    "regenerate the file from its source configuration"
            )
        )
        for key in _DATASETS
            haskey(file, key) ||
                throw(ArgumentError("$path is missing dataset $(repr(key))"))
        end
        centers = Float64.(read(file, "frequencies"))
        lengths = Int.(read(file, "band_lengths"))
        names_a = String.(read(file, "pair_a"))
        names_b = String.(read(file, "pair_b"))
        stored = Float64.(read(file, "pair_spectral_density"))

        all(>(0), lengths) && sum(lengths) == length(centers) || throw(
            ArgumentError(
                "$path: band_lengths $(lengths) must be positive and sum to the " *
                    "$(length(centers)) stored frequencies"
            )
        )
        length(names_a) == length(names_b) || throw(
            ArgumentError("$path: pair_a and pair_b must have the same length")
        )
        size(stored, 1) == length(centers) && size(stored, 2) == length(names_a) || throw(
            ArgumentError(
                "$path: pair_spectral_density must be (pairs, frequencies) = " *
                    "($(length(names_a)), $(length(centers))), found size $(reverse(size(stored)))"
            )
        )

        stops = cumsum(lengths)
        bands = Tuple(centers[(stop - len + 1):stop] for (stop, len) in zip(stops, lengths))
        pairs = Tuple{Symbol, Symbol}[Symbol.(pair) for pair in zip(names_a, names_b)]
        CrossCorrelationMeasurement(
            bands, pairs, Matrix(permutedims(stored)), Int.(read(file, "segment_counts"))
        )
    end
end

end

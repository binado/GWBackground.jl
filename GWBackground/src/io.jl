# Background HDF5 I/O. The format lives here; the HDF5 implementation is the
# `GWBackgroundHDF5Ext` package extension, loaded by `using HDF5`.

"""
    BACKGROUND_FORMAT_VERSION

Version of the background HDF5 layout written by `write(path, ::CrossCorrelationMeasurement)`
and the only version accepted by `read(path, CrossCorrelationMeasurement)`. Stored in each
file as the root attribute `format_version`.
"""
const BACKGROUND_FORMAT_VERSION = 3

# Implemented in ext/GWBackgroundHDF5Ext.jl.
function _write_hdf5 end
function _read_hdf5 end

"""
    write(path::AbstractString, measurement::CrossCorrelationMeasurement) -> path

Write `measurement` to the HDF5 file `path`, overwriting it. Format version 3
([`BACKGROUND_FORMAT_VERSION`](@ref)): the root attribute `format_version` and the datasets

- `frequencies`: all bin centers in band order,
- `band_lengths`: the number of centers of each band, in column order,
- `pair_a` and `pair_b`: UTF-8 detector names of each pair, in row order,
- `segment_counts`,
- `pair_spectral_density` (mapped from `measurement.cross_correlation_estimator`), stored
  as `(pairs, frequencies)`, the layout of the Python `astrogwb` writer; Julia holds the
  same array as `(npair, nfreq)`.

Requires `using HDF5`, which loads the `GWBackgroundHDF5Ext` extension. Without it
this throws a `MethodError` and leaves `path` untouched.
"""
Base.write(path::AbstractString, measurement::CrossCorrelationMeasurement) =
    _write_hdf5(path, measurement)

"""
    read(path::AbstractString, CrossCorrelationMeasurement) -> CrossCorrelationMeasurement

Read a format-version-3 HDF5 background written by `write(path, measurement)`, mapping the
on-disk `pair_spectral_density` dataset to `cross_correlation_estimator` and rebuilding the
bands from `frequencies` and `band_lengths`. Throws an `ArgumentError` if the
`format_version` attribute is missing or differs from [`BACKGROUND_FORMAT_VERSION`](@ref)
(version 2 files carry no pair identities: regenerate them from their source
configuration), if a dataset is missing, or if the pair labels, bands or array sizes are
inconsistent.

Requires `using HDF5`, which loads the `GWBackgroundHDF5Ext` extension.
"""
Base.read(path::AbstractString, ::Type{CrossCorrelationMeasurement}) =
    _read_hdf5(path, CrossCorrelationMeasurement)

function _register_io_error_hint()
    Base.Experimental.register_error_hint(MethodError) do io, exc, argtypes, kwargs
        if exc.f === _write_hdf5 || exc.f === _read_hdf5
            print(
                io,
                "\nBackground HDF5 I/O is provided by the GWBackgroundHDF5Ext package " *
                    "extension; run `using HDF5` to load it."
            )
        end
    end
    return nothing
end

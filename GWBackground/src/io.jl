# Background HDF5 I/O. The format lives here; the HDF5 implementation is the
# `GWBackgroundHDF5Ext` package extension, loaded by `using HDF5`.

"""
    BACKGROUND_FORMAT_VERSION

Version of the background HDF5 layout written by `write(path, ::BackgroundDraw)` and
the only version accepted by `read(path, BackgroundDraw)`. Stored in each file as the
root attribute `format_version`.
"""
const BACKGROUND_FORMAT_VERSION = 2

# Implemented in ext/GWBackgroundHDF5Ext.jl.
function _write_hdf5 end
function _read_hdf5 end

"""
    write(path::AbstractString, draw::BackgroundDraw) -> path

Write `draw` to the HDF5 file `path`, overwriting it. Format version 2
([`BACKGROUND_FORMAT_VERSION`](@ref)): the root attribute `format_version` and the
datasets `frequencies`, `segment_counts` and `pair_spectral_density`. The file stores
`pair_spectral_density` as `(pairs, frequencies)`, the layout of the Python `astrogwb`
writer; Julia holds the same array as `(npair, nfreq)`.

Requires `using HDF5`, which loads the `GWBackgroundHDF5Ext` extension. Without it
this throws a `MethodError` and leaves `path` untouched.
"""
Base.write(path::AbstractString, draw::BackgroundDraw) = _write_hdf5(path, draw)

"""
    read(path::AbstractString, BackgroundDraw) -> BackgroundDraw

Read a format-version-2 HDF5 background written by `write(path, draw)`.
Throws an `ArgumentError` if the `format_version` attribute is missing or differs from
[`BACKGROUND_FORMAT_VERSION`](@ref), or if any of the datasets `frequencies`,
`pair_spectral_density` and `segment_counts` is missing.

Requires `using HDF5`, which loads the `GWBackgroundHDF5Ext` extension.
"""
Base.read(path::AbstractString, ::Type{BackgroundDraw}) = _read_hdf5(path, BackgroundDraw)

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

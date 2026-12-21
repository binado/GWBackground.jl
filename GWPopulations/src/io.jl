# A population catalogue is a CSV file or an HDF5 group of one-dimensional
# columns. `distance` is the luminosity distance in Mpc and is renamed on read.

const _SKY_COLUMNS = ("right_ascension", "declination", "polarization_angle")
const _MASS_COLUMNS = (
    ("detector_frame_mass_1", "detector_frame_mass_2"),
    ("source_frame_mass_1", "source_frame_mass_2"),
)

function _as_catalogue(columns::Dict{String, Vector{Float64}}, source::AbstractString)
    isempty(columns) && throw(ArgumentError("$source holds no columns"))
    lengths = unique(length.(values(columns)))
    length(lengths) == 1 || throw(ArgumentError("$source columns have mismatched lengths"))
    return columns
end

function _read_csv_catalogue(path::AbstractString)
    return open(path, "r") do io
        eof(io) && throw(ArgumentError("$path holds no columns"))
        header_line = readline(io)
        isempty(strip(header_line)) && throw(ArgumentError("$path holds no columns"))
        header = String.(strip.(split(header_line, ",")))
        allunique(header) || throw(ArgumentError("$path has duplicate column names"))
        columns = Dict(name => Float64[] for name in header)
        for line in eachline(io)
            isempty(strip(line)) && continue
            values = strip.(split(line, ","))
            length(values) == length(header) ||
                throw(ArgumentError("$path has a row with $(length(values)) columns"))
            for (name, value) in zip(header, values)
                push!(columns[name], parse(Float64, value))
            end
        end
        _as_catalogue(columns, path)
    end
end

function _read_hdf5_catalogue(path::AbstractString, root::AbstractString)
    return h5open(path, "r") do file
        haskey(file, root) || throw(ArgumentError("$path has no $(repr(root)) catalogue"))
        node = file[root]
        columns = Dict{String, Vector{Float64}}()
        for name in keys(node)
            column = read(node[name])
            ndims(column) == 1 ||
                throw(ArgumentError("$path:$root/$name must be one-dimensional"))
            columns[String(name)] = Float64.(column)
        end
        _as_catalogue(columns, "$path:$root")
    end
end

"""
    read_population_file(path; root="source_parameters") -> NamedTuple

CSV and HDF5 catalogues. `distance` is renamed to `luminosity_distance`. The sky
columns and one mass pair are required.
"""
function read_population_file(
    path::AbstractString;
    root::AbstractString = "source_parameters",
)
    suffix = lowercase(splitext(path)[2])
    if suffix == ".csv"
        catalogue = _read_csv_catalogue(path)
    elseif suffix in (".h5", ".hdf5")
        catalogue = _read_hdf5_catalogue(path, root)
    else
        throw(ArgumentError(
            "unsupported catalogue format for $path: supports .csv, .h5, .hdf5",
        ))
    end
    missing_columns = [
        name
        for name in ("distance", _SKY_COLUMNS...)
        if !haskey(catalogue, name)
    ]
    isempty(missing_columns) ||
        throw(ArgumentError("$path is missing the columns $missing_columns"))
    any(all(haskey(catalogue, name) for name in pair) for pair in _MASS_COLUMNS) ||
        throw(ArgumentError(
            "$path needs detector_frame_mass_1/2 or source_frame_mass_1/2 columns",
        ))
    catalogue["luminosity_distance"] = pop!(catalogue, "distance")
    sorted_keys = sort!(collect(keys(catalogue)))
    names = Tuple(Symbol.(sorted_keys))
    return NamedTuple{names}(Tuple(catalogue[k] for k in sorted_keys))
end

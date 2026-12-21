using HDF5: create_group, h5open
using GWPopulations: read_population_file
using Test

function _write_columns(path, columns)
    return h5open(path, "w") do file
        group = create_group(file, "source_parameters")
        for (name, values) in columns
            group[name] = values
        end
    end
end

@testset "population catalogue round trip" begin
    columns = Dict(
        "distance" => [100.0, 250.0],
        "right_ascension" => [0.1, 1.2],
        "declination" => [-0.3, 0.4],
        "polarization_angle" => [0.0, 0.5],
        "source_frame_mass_1" => [30.0, 12.0],
        "source_frame_mass_2" => [20.0, 11.0],
    )
    csv_path = tempname() * ".csv"
    header = collect(keys(columns))
    open(csv_path, "w") do io
        println(io, join(header, ","))
        for row in 1:2
            println(io, join((columns[name][row] for name in header), ","))
        end
    end
    from_csv = read_population_file(csv_path)
    @test from_csv isa NamedTuple
    @test from_csv.luminosity_distance == columns["distance"]
    @test from_csv.source_frame_mass_1 == columns["source_frame_mass_1"]
    @test !haskey(from_csv, :distance)
    hdf5_path = tempname() * ".h5"
    _write_columns(hdf5_path, columns)
    from_hdf5 = read_population_file(hdf5_path)
    @test from_hdf5.luminosity_distance == columns["distance"]
    @test from_hdf5.declination == columns["declination"]
    @test_throws ArgumentError read_population_file(tempname() * ".txt")
    dup_csv = tempname() * ".csv"
    open(dup_csv, "w") do io
        println(
            io,
            "distance,distance,right_ascension,declination,polarization_angle,source_frame_mass_1,source_frame_mass_2",
        )
        println(io, "100,200,0.1,0.2,0.3,1.4,1.2")
    end
    @test_throws ArgumentError read_population_file(dup_csv)
    rm(csv_path)
    rm(hdf5_path)
    rm(dup_csv)
end

@testset "population catalogue rejects incomplete files" begin
    header(columns) = join(columns, ",")
    full = [
        "distance",
        "right_ascension",
        "declination",
        "polarization_angle",
        "source_frame_mass_1",
        "source_frame_mass_2",
    ]
    function write_csv(columns)
        path = tempname() * ".csv"
        open(path, "w") do io
            println(io, header(columns))
            println(io, join(fill("1.0", length(columns)), ","))
        end
        return path
    end
    # A missing sky or distance column names itself.
    for dropped in ("distance", "right_ascension", "declination", "polarization_angle")
        path = write_csv(filter(!=(dropped), full))
        @test_throws ArgumentError read_population_file(path)
        rm(path)
    end
    # Only one mass of the pair is not a mass pair.
    path = write_csv(filter(!=("source_frame_mass_2"), full))
    @test_throws ArgumentError read_population_file(path)
    rm(path)
    # Unsorted columns come back sorted and with `distance` renamed.
    path = write_csv(reverse(full))
    catalogue = read_population_file(path)
    @test collect(keys(catalogue)) == sort(collect(keys(catalogue)))
    @test haskey(catalogue, :luminosity_distance) && !haskey(catalogue, :distance)
    rm(path)
end

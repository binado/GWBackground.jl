using BackgroundCosmology: FlatLCDM, luminosity_distance
using GWBackground: GWBackground, CrossCorrelationMeasurement, ReferenceIntensityCatalog
using HDF5: HDF5, attrs, h5open
using Test

# Files written by the Python astrogwb writers (scripts/generate_astrogwb_fixtures.py).
# Both are non-square and every entry is distinct, so a transposed read cannot pass.
const _FIXTURES = joinpath(@__DIR__, "fixtures")

@testset "astrogwb background file orientation" begin
    fixture_path = joinpath(_FIXTURES, "astrogwb_background.h5")
    h5open(fixture_path, "r") do fixture
        @test attrs(fixture)["format_version"] == 2
        @test haskey(fixture, "pair_spectral_density")
        @test haskey(fixture, "frequencies")
        @test haskey(fixture, "segment_counts")
        @test size(fixture["pair_spectral_density"]) == (5, 3)
    end

    measurement = read(fixture_path, CrossCorrelationMeasurement)
    @test measurement.frequencies == [10.0, 20.0, 40.0, 80.0, 160.0]
    @test measurement.segment_counts == [3, 1, 4, 1]
    @test size(measurement.cross_correlation_estimator) == (3, 5)
    expected = [1.0e-3 * pair + 1.0e-5 * bin for pair in 1:3, bin in 1:5]
    @test measurement.cross_correlation_estimator ≈ expected rtol = 1.0e-14

    path = tempname() * ".h5"
    write(path, measurement)
    @test read(path, CrossCorrelationMeasurement).cross_correlation_estimator ==
        measurement.cross_correlation_estimator
    h5open(path, "r") do written
        @test attrs(written)["format_version"] == 2
        h5open(fixture_path, "r") do fixture
            @test size(written["pair_spectral_density"]) == size(fixture["pair_spectral_density"])
            @test read(written["pair_spectral_density"]) == read(fixture["pair_spectral_density"])
        end
    end
    rm(path)

    # A file whose spectrum is not (pairs, frequencies) is rejected, not silently transposed.
    h5open(path, "w") do file
        attrs(file)["format_version"] = GWBackground.BACKGROUND_FORMAT_VERSION
        file["frequencies"] = [10.0, 20.0]
        file["segment_counts"] = [1]
        file["pair_spectral_density"] = ones(3, 3)
    end
    @test_throws ArgumentError read(path, CrossCorrelationMeasurement)
    rm(path)
end

@testset "astrogwb reference catalog orientation and units" begin
    h5open(joinpath(_FIXTURES, "astrogwb_catalog.h5"), "r") do file
        # The file holds intensity as (frequencies, sources); HDF5.jl reverses it, so a reader
        # must transpose before building a ReferenceIntensityCatalog.
        stored = read(file, "intensity")
        @test size(stored) == (4, 6)
        intensity = Matrix(permutedims(stored))
        @test intensity ≈ [1.0e-40 * (bin + 0.1 * source) for bin in 1:6, source in 1:4] rtol = 1.0e-14

        redshift = read(file, "reference_redshift")
        distance = read(file, "reference_distance")
        # The distance is the gravitational-wave luminosity distance in Mpc.
        @test distance ≈ luminosity_distance(FlatLCDM(67.66, 0.3096), redshift) rtol = 1.0e-12
        catalog = ReferenceIntensityCatalog(;
            frequencies = read(file, "frequencies"),
            intensity,
            intrinsic = (
                mass_1 = read(file["intrinsic"], "source_frame_mass_1"),
                mass_2 = read(file["intrinsic"], "source_frame_mass_2"),
            ),
            proposal_log_prob = read(file, "proposal_log_prob"),
            reference_redshift = redshift,
            reference_distance = distance
        )
        @test size(catalog.intensity) == (6, 4)
        @test catalog.intrinsic.mass_1 == [30.0, 36.0, 12.0, 45.0]
    end
end

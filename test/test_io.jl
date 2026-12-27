using TestItems

@testsnippet MeasurementIOSetup begin
    using GWBackground:
        CrossCorrelationEstimator,
        CrossCorrelationMeasurement,
        Network,
        detector_pairs,
        frequencies,
        select_network
    using JLD2: JLD2
end

@testitem "measurement files" setup = [MeasurementIOSetup] begin
    @testset "measurement JLD2 round trip keeps bands, labels, data and counts" begin
        network = Network([:H1, :L1, :V1])
        kwargs = (; num_segments = 3, segment_duration = 10.0)
        estimator = vcat(
            CrossCorrelationEstimator(network, [10.0, 20.0, 30.0]; kwargs...),
            CrossCorrelationEstimator(network, 60.0:20.0:80.0; kwargs...),
        )
        X = [1.0e-3 * pair + 1.0e-5 * bin for pair in 1:3, bin in 1:5]
        measurement = CrossCorrelationMeasurement(estimator, X, [2, 0, 5])

        path = tempname() * ".jld2"
        JLD2.save_object(path, measurement)
        recovered = JLD2.load_object(path)
        rm(path)

        @test recovered isa CrossCorrelationMeasurement
        @test recovered.bands == measurement.bands
        @test detector_pairs(recovered) == detector_pairs(measurement)
        @test frequencies(recovered) == frequencies(measurement)
        @test recovered.X == measurement.X
        @test recovered.segment_counts == measurement.segment_counts

        # A reloaded measurement is still selectable by network.
        sub = select_network(recovered, Network([:H1, :V1]))
        @test detector_pairs(sub) == [(:H1, :V1)]
        @test sub.X == X[2:2, :]
    end
end

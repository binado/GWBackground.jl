using TestItems

@testsnippet ExportsSetup begin
    # An exported name is owned by GWBackground, or is an upstream function that
    # GWBackground extends with a method defined in its own source.
    function _owned_or_extended(name::Symbol)
        Base.binding_module(GWBackground, name) === GWBackground && return true
        value = getfield(GWBackground, name)
        value isa Function || return false
        return any(m -> m.module === GWBackground, methods(value))
    end
end

@testitem "exported names" setup = [ExportsSetup] begin
    @testset "exports are owned or extended by GWBackground" begin
        foreign = filter(!_owned_or_extended, names(GWBackground))
        @test isempty(foreign)
    end

    @testset "composable estimator workflow is exported" begin
        exported = names(GWBackground)
        for name in (
                :CrossCorrelationEstimator,
                :CrossCorrelationMeasurement,
                :NoShotNoise,
                :FullShotNoise,
                :FixedShotNoise,
                :ProjectedShotNoise,
                :SegmentedShotNoise,
                :frequencies,
                :detector_pairs,
                :select_network,
                :shot_noise_components,
                :amplitude_weights,
                :covariance_components,
                :likelihood,
                :distribution,
            )
            @test name in exported
        end
        estimator_type = GWBackground.CrossCorrelationEstimator
        @test which(vcat, (estimator_type,)).module === GWBackground
        @test which(vcat, (estimator_type, estimator_type)).module === GWBackground
        @test which(vcat, (estimator_type, estimator_type, estimator_type)).module ===
            GWBackground
        measurement_type = GWBackground.CrossCorrelationMeasurement
        @test which(frequencies, (measurement_type,)).module === GWBackground
        @test which(detector_pairs, (measurement_type,)).module === GWBackground
        @test which(select_network, (measurement_type, GWBackground.Network)).module ===
            GWBackground
        @test !hasfield(estimator_type, :frequencies) &&
            !hasfield(measurement_type, :frequencies)
    end

    @testset "low-level helpers are public but not exported" begin
        for name in (
                :AbstractCBCAlgorithm,
                :AbstractShotNoise,
                :QuadrupolarInclination,
                :draw_num_events_per_segment,
                :split_events_into_segments,
                :with_luminosity_distance,
            )
            @test Base.ispublic(GWBackground, name)
            @test !Base.isexported(GWBackground, name)
        end
        for T in (
                GWBackground.NoShotNoise,
                GWBackground.FullShotNoise,
                GWBackground.FixedShotNoise,
                GWBackground.ProjectedShotNoise,
                GWBackground.SegmentedShotNoise,
            )
            @test T <: GWBackground.AbstractShotNoise
        end
    end
end

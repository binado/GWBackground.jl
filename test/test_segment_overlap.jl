using TestItems

@testitem "overlap harmonics" begin
    using AbstractWaveforms: HannWindow, PlanckWindow, SineWindow, TophatWindow
    using GWBackground: _OverlapWeight, _overlap_harmonics
    using Statistics: mean
    import AbstractWaveforms
    struct ZeroWindow <: AbstractWaveforms.AbstractWindow end
    AbstractWaveforms.window_weight(::ZeroWindow, x) = zero(x)
    @testset "window normalization" begin
        @test_throws ArgumentError _overlap_harmonics(ZeroWindow(), 0.5)
    end

    # Summed squared windows at the time `t`, in units of the segment duration.
    time_weight(window, stride, t) = sum(
        abs2(window(t - k * stride))
        for k in floor(Int, (t - 1) / stride):ceil(Int, t / stride)
    )

    @testset "vanish when segments weight time evenly" begin
        for (window, stride) in (
                (TophatWindow(), 1.0),
                (TophatWindow(), 0.5),
                (SineWindow(), 0.5),
                (HannWindow(), 0.25),
                (HannWindow(), 1 / 32),
            )
            @test isempty(_overlap_harmonics(window, stride))
        end
        @test _overlap_harmonics(HannWindow(), 0.5) ≈ [1 / 18]
    end

    @testset "match the average over time" begin
        for (window, stride) in (
                (HannWindow(), 0.5),
                (HannWindow(), 0.4),
                (SineWindow(), 0.6),
                (PlanckWindow(0.2, 0.3), 0.5),
            )
            t = range(0, stride; length = 2001)[1:(end - 1)]
            G = time_weight.(Ref(window), stride, t)
            weight = _OverlapWeight(_overlap_harmonics(window, stride), stride)
            for x in (0.0, 0.13, 1.7)
                shifted = time_weight.(Ref(window), stride, t .+ x)
                @test weight(x, 0.0, 0.0) ≈ mean(G .* shifted) / mean(G)^2 rtol = 1.0e-5
            end
            # Crossing times spread over the two bins.
            a, b = 0.21, 0.08
            nodes = ((1:60) .- 30.5) ./ 30
            spread = mean(weight(0.3 + a * s + b * r, 0.0, 0.0) for s in nodes, r in nodes)
            @test weight(0.3, a, b) ≈ spread rtol = 1.0e-4
        end
    end
end

@testitem "windowed estimator" setup = [SegmentedSetup] begin
    using AbstractWaveforms: HannWindow, SineWindow, TophatWindow
    using GWBackground: pair_correlation_uncertainty, snr, spectrum_uncertainty

    network = Network([:H1, :L1])
    build(f; kwargs...) = CrossCorrelationEstimator(
        network,
        f;
        num_segments = 100,
        segment_duration = 192.0,
        kwargs...,
    )
    contiguous = build(20.0:1.0:30.0; num_segments = 50)
    hann = build(20.0:1.0:30.0; window = HannWindow(), overlap = 0.5)
    sine = build(20.0:1.0:30.0; window = SineWindow(), overlap = 0.5)

    @testset "exposure and noise" begin
        @test contiguous.window === TophatWindow() && iszero(contiguous.overlap)
        @test hann.observation_time == sine.observation_time == contiguous.observation_time
        reference = pair_correlation_uncertainty(contiguous)
        rectangular = build(20.0:1.0:30.0; overlap = 0.25)
        @test pair_correlation_uncertainty(rectangular) ≈ sqrt(1.125 * 50 / 75) .* reference
        @test pair_correlation_uncertainty(sine) ≈ reference
        @test pair_correlation_uncertainty(hann) ≈ sqrt(19 / 18) .* reference
        @test spectrum_uncertainty(hann) ≈ sqrt(19 / 18) .* spectrum_uncertainty(contiguous)
        @test snr(ones(11), hann) ≈ snr(ones(11), contiguous) / sqrt(19 / 18)
    end

    @testset "composition" begin
        high = build(40.0:1.0:50.0; window = HannWindow(), overlap = 0.5)
        both = vcat(hann, high)
        @test both.window === HannWindow() && both.overlap == 0.5
        @test_throws "same segmentation" vcat(hann, build(40.0:1.0:50.0; overlap = 0.5))
        @test_throws "same segmentation" vcat(
            hann,
            build(40.0:1.0:50.0; window = HannWindow()),
        )
        for overlap in (-0.1, 1.0, NaN)
            @test_throws "overlap must be in [0, 1)" build(20.0:1.0:30.0; overlap)
        end
    end
end

@testitem "windowed shot covariance" setup = [SegmentedSetup, BackgroundModels] begin
    using AbstractWaveforms: HannWindow, SineWindow
    using GWBackground: project_background, shot_noise_components
    using PhenomWaveforms: TaylorF2
    using LinearAlgebra: diag

    background = _bns_background()
    # Segments much longer than the bins take to cross, and others much shorter.
    build(;
        num_segments = 400,
        segment_duration = 192.0,
        kwargs...,
    ) = CrossCorrelationEstimator(
        Network([:H1, :L1, :V1]),
        6.0:4.0:46.0;
        num_segments,
        segment_duration,
        kwargs...,
    )
    hann(; kwargs...) = build(; window = HannWindow(), overlap = 0.5, kwargs...)
    full = _shot(build(; num_segments = 200), background, ShotNoise.Full())

    @testset "even weighting leaves `Full` unchanged" begin
        sine = build(; window = SineWindow(), overlap = 0.5)
        @test _shot(sine, background, ShotNoise.Full()) ≈ full
    end

    @testset "uneven weighting" begin
        windowed = _shot(hann(), background, ShotNoise.Full())
        ratio = diag(windowed) ./ diag(full)
        @test issymmetric(windowed)
        @test all(1 .<= ratio .<= 19 / 18 + 1.0e-9)
        # Low frequencies take many strides to cross a bin, high ones a fraction of one.
        @test ratio[1] < 1.005
        @test ratio[11] ≈ 19 / 18 rtol = 1.0e-3
        long = _shot(hann(; segment_duration = 1.0e7), background, ShotNoise.Full())
        reference = build(; num_segments = 200, segment_duration = 1.0e7)
        @test long ≈ 19 / 18 .* _shot(reference, background, ShotNoise.Full()) rtol = 1.0e-6
    end

    @testset "strategies agree" begin
        windowed = _shot(hann(), background, ShotNoise.Full())
        @test _shot(hann(), background, ShotNoise.Fixed(_SEGMENT_Λ)) ≈ windowed
        projected = ShotNoise.Projected(_SEGMENT_Λ; rank = size(windowed, 1))
        @test _shot(hann(), background, projected) ≈ windowed
        @test sum(shot_noise_components(hann(), background, _SEGMENT_Λ)) ≈ windowed
    end

    @testset "unsupported combinations" begin
        @test_throws "requires contiguous segments" _shot(
            hann(),
            background,
            ShotNoise.Segmented(),
        )
        segments = fill(NamedTuple[], 400)
        @test_throws "requires contiguous segments" project_background(
            Xoshiro(1),
            hann(),
            segments,
            TaylorF2(),
        )
    end
end

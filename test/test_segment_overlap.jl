using TestItems

@testitem "overlap harmonics" begin
    using AbstractWaveforms: HannWindow, PlanckWindow, SineWindow, TophatWindow
    using GWBackground: _overlap_weight
    using Statistics: mean
    import AbstractWaveforms
    struct ZeroWindow <: AbstractWaveforms.AbstractWindow end
    AbstractWaveforms.window_weight(::ZeroWindow, x) = zero(x)
    @testset "window normalization" begin
        @test_throws ArgumentError _overlap_weight(ZeroWindow(), 0.5)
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
            @test isnothing(_overlap_weight(window, stride))
        end
        @test _overlap_weight(HannWindow(), 0.5).harmonics ≈ [1 / 18]
    end

    @testset "match the average over time" begin
        for (window, stride) in (
                (HannWindow(), 0.5),
                (HannWindow(), 0.4),
                (SineWindow(), 0.6),
                (PlanckWindow(0.2, 0.3), 0.6),
                (TophatWindow(), 0.8),
            )
            t = stride .* ((1:6000) .- 0.5) ./ 6000
            G = time_weight.(Ref(window), stride, t)
            weight = _overlap_weight(window, stride)
            @test weight.noise_factor ≈ mean(G.^2) / mean(G)^2 rtol = 1.0e-6
            for x in (0.0, 0.13, 1.7)
                shifted = time_weight.(Ref(window), stride, t .+ x)
                @test weight(x, 0.0, 0.0) ≈ mean(G .* shifted) / mean(G)^2 rtol = 1.0e-5
            end
            # Crossing times spread over the two bins.
            a, b = 0.91, 0.08
            nodes = ((1:160) .- 80.5) ./ 80
            spread = mean(weight(0.3 + a * s + b * r, 0.0, 0.0) for s in nodes, r in nodes)
            @test weight(0.3, a, b) ≈ spread rtol = 1.0e-4
        end
    end
end

@testitem "windowed estimator" setup = [SegmentedSetup] begin
    using AbstractWaveforms: HannWindow, SineWindow, TophatWindow
    using GWBackground: pair_correlation_uncertainty, spectrum_uncertainty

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
    using GWBackground:
        FixedShotNoise,
        ProjectedShotNoise,
        project_background,
        shot_noise_components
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
    full = _shot(build(; num_segments = 200), background, FullShotNoise())

    @testset "even weighting leaves `Full` unchanged" begin
        sine = build(; window = SineWindow(), overlap = 0.5)
        @test _shot(sine, background, FullShotNoise()) ≈ full
    end

    @testset "uneven weighting" begin
        windowed = _shot(hann(), background, FullShotNoise())
        ratio = diag(windowed) ./ diag(full)
        @test issymmetric(windowed)
        @test all(1 .<= ratio .<= 19 / 18 + 1.0e-9)
        # Low frequencies take many strides to cross a bin, high ones a fraction of one.
        @test ratio[1] < 1.005
        @test ratio[11] ≈ 19 / 18 rtol = 1.0e-3
        long = _shot(hann(; segment_duration = 1.0e7), background, FullShotNoise())
        reference = build(; num_segments = 200, segment_duration = 1.0e7)
        @test long ≈ 19 / 18 .* _shot(reference, background, FullShotNoise()) rtol = 1.0e-6
    end

    @testset "strategies agree" begin
        windowed = _shot(hann(), background, FullShotNoise())
        @test _shot(hann(), background, FixedShotNoise(_SEGMENT_Λ)) ≈ windowed
        projected = ProjectedShotNoise(_SEGMENT_Λ; rank = size(windowed, 1))
        @test _shot(hann(), background, projected) ≈ windowed
        @test sum(shot_noise_components(hann(), background, _SEGMENT_Λ)) ≈ windowed
    end

    @testset "off-diagonal crossing lag at 192 seconds" begin
        # Adjacent bins each span 48 s. Their centers are half a Hann stride apart.
        timing(f, m₁, m₂) = 12 * (50 - f)
        family = _family(
            hann(),
            background;
            shot_noise = FullShotNoise(),
            time_to_coalescence = timing,
        )
        observed = covariance_components(family, _SEGMENT_Λ).shot
        @test observed[4, 5] / full[4, 5] ≈ 1 - 4 / (18π^2)
        @test sum(shot_noise_components(
            hann(),
            background,
            _SEGMENT_Λ;
            time_to_coalescence = timing,
        )) ≈
            observed
        rectangular = build(; overlap = 0.25)
        reference = _shot(build(; num_segments = 300), background, FullShotNoise())
        instant = _family(
            rectangular,
            background;
            shot_noise = FullShotNoise(),
            time_to_coalescence = Returns(0.0),
        )
        @test covariance_components(instant, _SEGMENT_Λ).shot ≈ 1.125 .* reference
    end

    @testset "unsupported combinations" begin
        @test_throws "at least two segments" hann(; num_segments = 1)
        reweighted = _bns_background(; intrinsic = _gaussian_target(2.0))
        @test_throws "requires MonteCarlo" _family(
            build(; window = HannWindow()),
            reweighted;
            shot_noise = FullShotNoise(),
        )
        for estimator in (build(; window = HannWindow()), build(; overlap = 0.5))
            @test_throws "requires contiguous segments" _shot(
                estimator,
                background,
                SegmentedShotNoise(),
            )
            @test_throws "requires contiguous segments" project_background(
                Xoshiro(1),
                estimator,
                fill(NamedTuple[], 400),
                TaylorF2(),
            )
        end
        @test_throws "requires contiguous segments" _shot(
            hann(),
            background,
            SegmentedShotNoise(),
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

@testitem "windowed BBH through merger" setup = [SegmentedSetup, BackgroundModels] begin
    using AbstractWaveforms: HannWindow
    using PhenomWaveforms: IMRPhenomD, chirp_time
    using GWBackground: FixedShotNoise, ProjectedShotNoise, shot_noise_components
    @testset "IMRPhenomD beyond ISCO" begin
        catalog = ReferenceIntensityCatalog(
            15.0:1.0:600.0,
            IMRPhenomD(),
            (; mass_1 = [36.8], mass_2 = [29.7], spin_1z = [0.35], spin_2z = [-0.2]);
            proposal = _flat_proposal(:mass_1, :mass_2, :spin_1z, :spin_2z),
            reference_redshift = 0.05,
        )
        background = _catalog_background(
            catalog;
            num_redshift_nodes = 3,
            merger_rate = (z, Λ) -> Λ.R₀,
            minimum_redshift = 0.05,
            maximum_redshift = 0.1,
        )
        e = CrossCorrelationEstimator(
            Network([:H1, :L1]),
            20.0:1.0:300.0;
            num_segments = 100,
            segment_duration = 192.0,
            window = HannWindow(),
            overlap = 0.5,
        )
        full = _shot(e, background, FullShotNoise())
        @test full[178, 178] > 0
        # Independent checked evaluation with detector-frame masses at each node.
        function direct(f, mass_1, mass_2)
            params = (;
                mass_1,
                mass_2,
                chi_1 = 0.35,
                chi_2 = -0.2,
                luminosity_distance = 1.0,
                theta_jn = 0.0,
                phase = 0.0,
            )
            return chirp_time(f, params, IMRPhenomD(); reference = :peak)
        end
        checked = _family(
            e,
            background;
            shot_noise = FullShotNoise(),
            time_to_coalescence = direct,
        )
        @test full ≈ covariance_components(checked, _SEGMENT_Λ).shot rtol = 1.0e-12
        contiguous = CrossCorrelationEstimator(
            e.network,
            20.0:10.0:300.0;
            num_segments = 5,
            segment_duration = 1.0,
        )
        default = _shot(contiguous, background, SegmentedShotNoise(; lags = :zero))
        explicit = _shot(
            contiguous,
            background,
            SegmentedShotNoise(; lags = :zero);
            time_to_coalescence = direct,
        )
        @test default ≈ explicit rtol = 1.0e-11

        @test _shot(e, background, FixedShotNoise(_SEGMENT_Λ)) ≈ full
        @test all(isfinite, _shot(e, background, ProjectedShotNoise(_SEGMENT_Λ; rank = 3)))
        @test sum(shot_noise_components(e, background, _SEGMENT_Λ)) ≈ full
    end
end

@testitem "simulate rejects noncontiguous estimators" setup = [SimulationsSetup] begin
    using AbstractWaveforms: HannWindow, TophatWindow
    using Random: Xoshiro
    @testset "window and overlap independently" begin
        for (window, overlap) in ((HannWindow(), 0.0), (TophatWindow(), 0.5))
            e = CrossCorrelationEstimator(
                Network([:H1, :L1]),
                20.0:1.0:30.0;
                num_segments = 2,
                segment_duration = 192.0,
                window,
                overlap,
            )
            @test_throws "requires contiguous segments" simulate(
                Xoshiro(1),
                e,
                _cbc_population(),
                TaylorF2(),
            )
        end
    end
end

@testitem "custom window noise beyond the retained harmonics" begin
    import AbstractWaveforms
    using GWBackground: _overlap_weight
    struct Ripple <: AbstractWaveforms.AbstractWindow end
    AbstractWaveforms.window_weight(::Ripple, x) = sqrt(1 + 0.5cospi(1000x))
    @testset "folded power" begin
        @test _overlap_weight(Ripple(), 1.0).noise_factor ≈ 1.125
    end
end

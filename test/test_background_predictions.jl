using TestItems

@testsnippet PredictionsSetup begin
    using ForwardDiff
    using Hubble:
        AbstractCosmology,
        BackgroundSolver,
        Flat,
        FlatLCDM,
        Hubble,
        comoving_volume_element,
        luminosity_distance
    using PhenomWaveforms: TaylorF2
    using GWBackground:
        BackgroundMoments,
        BackgroundSpectrum,
        QuadrupolarInclination,
        ReferenceIntensityCatalog,
        intensity,
        with_luminosity_distance
    using GWDistributions:
        AbstractRateDensity,
        GWDistributions,
        JULIAN_YEAR_SEC,
        OrderedUniformSourceMassPair,
        Population,
        RedshiftDistribution,
        rate_density
    using StructArrays: StructArray
    using Distributions: Normal, Uniform

    const _PREDICTION_WINDOW = (;
        minimum_redshift = 0.1,
        maximum_redshift = 2.0,
        num_redshift_nodes = 8,
    )
    const _PREDICTION_Λ = (; H₀ = 67.66, Ωₘ = 0.3, R₀ = 100.0, μ = 1.7, σ = 0.4)
    const _PREDICTION_FREQS = [20.0, 40.0, 80.0]

    function _prediction_catalog(; proposal = _prediction_proposal())
        frequencies = [10.0, 20.0, 40.0, 80.0, 160.0]
        return ReferenceIntensityCatalog(;
            frequencies,
            intensity = 1.0e-46 .* frequencies.^(-7 / 3) .* [1.0 4.0 2.5],
            intrinsic = (mass_1 = [1.3, 2.5, 1.9], mass_2 = [1.1, 1.4, 1.2]),
            proposal,
            inclination = QuadrupolarInclination(),
            reference_redshift = 0.1,
            reference_distance = luminosity_distance(FlatLCDM(67.66, 0.3), 0.1),
        )
    end
    _prediction_proposal() = Population(;
        mass_1 = Uniform(1.0, 3.0),
        mass_2 = Uniform(1.0, 2.0),
    )
    _prediction_target(Λ) = Population(;
        mass_1 = Normal(Λ.μ, Λ.σ),
        mass_2 = Uniform(1.0, 2.0),
    )

    _prediction_background(; kwargs...) = _catalog_background(
        _prediction_catalog();
        merger_rate = (z, Λ) -> Λ.R₀ * (1 + z),
        _PREDICTION_WINDOW...,
        kwargs...,
    )

    # Central-difference check of a `ForwardDiff` gradient.
    function _check_gradient(f, x; step = 1.0e-5)
        gradient = ForwardDiff.gradient(f, x)
        for i in eachindex(x)
            h = step * x[i]
            up, down = copy(x), copy(x)
            up[i] += h
            down[i] -= h
            @test gradient[i] ≈ (f(up) - f(down)) / 2h rtol = 1.0e-5
        end
    end

    struct _MomentsToy end
    GWBackground.inclination(::_MomentsToy) = QuadrupolarInclination()
    GWBackground.BackgroundSpectrum(::_MomentsToy, frequencies) = BackgroundSpectrum(
        Λ -> fill(Λ.A, length(frequencies)),
    )
    GWBackground.BackgroundMoments(::_MomentsToy, frequencies) = BackgroundMoments(
        Λ -> (;
            strain_psd = fill(Λ.A, length(frequencies)),
            intensity_second_moment_rate = fill(
                Λ.A^2,
                length(frequencies),
                length(frequencies),
            ),
            observer_merger_rate = 1.0,
        ),
    )

    # Custom CBC algorithm that reads the rate and cosmology from the background.
    struct _AlgorithmToy <: GWBackground.AbstractCBCAlgorithm end
    GWBackground.BackgroundSpectrum(
        bg::CBCBackground{<:_AlgorithmToy},
        frequencies,
    ) = BackgroundSpectrum(
        function (Λ)
            c = bg.cosmology(Λ)
            return rate_density(bg.merger_rate(Λ, c), 0.0) ./ c.H₀ ./ frequencies
        end,
    )

    # Counts rate evaluations. A table over redshift would add more than one per node.
    struct _CountedRate{T <: Real} <: AbstractRateDensity
        calls::Base.RefValue{Int}
        R₀::T
    end
    function GWDistributions.rate_density(rate::_CountedRate, ::Real)
        rate.calls[] += 1
        return rate.R₀
    end

    # Counts distance solutions.
    struct _CountedCosmology{C <: AbstractCosmology} <: AbstractCosmology{Flat}
        cosmology::C
        solves::Base.RefValue{Int}
    end
    Hubble.H₀(c::_CountedCosmology) = Hubble.H₀(c.cosmology)
    Hubble.hubble_distance(c::_CountedCosmology) = Hubble.hubble_distance(c.cosmology)
    Hubble.E(c::_CountedCosmology, z::Real) = Hubble.E(c.cosmology, z)
    function Hubble.solve(c::_CountedCosmology, solver::BackgroundSolver; grid)
        c.solves[] += 1
        return Hubble.solve(c.cosmology, solver; grid)
    end
end

@testitem "backgrounds against references" setup = [
    BackgroundModels,
    PredictionsSetup,
] begin
    @testset "one-shot, repeated and concurrent evaluations agree" begin
        mc = _prediction_background()
        is = _prediction_background(; intrinsic = _prediction_target)
        insp = _inspiral_background(
            (z, Λ) -> Λ.R₀;
            minimum_redshift = 0,
            maximum_redshift = 2,
            minimum_component_mass = 1.0,
            maximum_component_mass = 3.0,
            num_redshift_nodes = 8,
        )
        proposals = [
            merge(_PREDICTION_Λ, (; H₀ = 60.0 + i, μ = 1.5 + i / 50))
            for i in 1:16
        ]
        for bg in (mc, is, insp)
            solver = _spectrum(bg, _PREDICTION_FREQS)
            other = _spectrum(bg, [15.0, 35.0, 70.0, 120.0])
            @test solver(_PREDICTION_Λ) == _strain_psd(bg, _PREDICTION_FREQS, _PREDICTION_Λ)
            other(_PREDICTION_Λ)
            serial = map(solver, proposals)
            tasks = [Threads.@spawn solver($Λ) for Λ in proposals]
            @test fetch.(tasks) == serial
        end
        for bg in (mc, is)
            solver = _background_moments(bg, _PREDICTION_FREQS)
            moments = solver(_PREDICTION_Λ)
            @test keys(moments) ==
                (:strain_psd, :intensity_second_moment_rate, :observer_merger_rate)
            @test moments.strain_psd == _strain_psd(bg, _PREDICTION_FREQS, _PREDICTION_Λ)
            @test moments.intensity_second_moment_rate ==
                _second_moment(bg, _PREDICTION_FREQS, _PREDICTION_Λ)
            @test moments.intensity_second_moment_rate ≈
                transpose(moments.intensity_second_moment_rate)
            serial = [solver(Λ).intensity_second_moment_rate for Λ in proposals]
            tasks = [
                Threads.@spawn solver($Λ).intensity_second_moment_rate
                for Λ in proposals
            ]
            @test fetch.(tasks) == serial
        end

        # The user's frequency vector is copied.
        frequencies = copy(_PREDICTION_FREQS)
        solver = _spectrum(insp, frequencies)
        before = solver(_PREDICTION_Λ)
        frequencies .= 1.0
        @test solver(_PREDICTION_Λ) == before
    end

    @testset "importance sampling against the proposal and analytic ratios" begin
        mc = _prediction_background()
        # Matching target, with entries in another order.
        matched = _prediction_background(;
            intrinsic = Λ -> Population(;
                mass_2 = Uniform(1.0, 2.0),
                mass_1 = Uniform(1.0, 3.0),
            ),
        )
        a = _moments(mc, _PREDICTION_FREQS, _PREDICTION_Λ)
        b = _moments(matched, _PREDICTION_FREQS, _PREDICTION_Λ)
        @test a.strain_psd ≈ b.strain_psd rtol = 1.0e-13
        @test a.intensity_second_moment_rate ≈ b.intensity_second_moment_rate rtol = 1.0e-12
        @test a.observer_merger_rate == b.observer_merger_rate

        # Nonuniform ratios: contract by hand a catalog whose draws are the weighted ones.
        is = _prediction_background(; intrinsic = _prediction_target)
        catalog = is.algorithm.catalog
        (; μ, σ) = _PREDICTION_Λ
        ratios = @. 2 * exp(-((catalog.intrinsic.mass_1 - μ) / σ)^2 / 2) / (sqrt(2π) * σ)
        mean_catalog(intensity) = _catalog_background(
            ReferenceIntensityCatalog(;
                catalog.frequencies,
                intensity,
                intrinsic = (; mass_1 = ones(size(intensity, 2))),
                proposal = _flat_proposal(:mass_1),
                inclination = QuadrupolarInclination(),
                catalog.reference_redshift,
                catalog.reference_distance,
            );
            merger_rate = (z, Λ) -> Λ.R₀ * (1 + z),
            _PREDICTION_WINDOW...,
        )
        weighted = _moments(is, _PREDICTION_FREQS, _PREDICTION_Λ)
        @test weighted.strain_psd ≈
            _strain_psd(
                mean_catalog(catalog.intensity .* ratios'),
                _PREDICTION_FREQS,
                _PREDICTION_Λ,
            ) rtol = 1.0e-12
        @test weighted.intensity_second_moment_rate ≈
            _second_moment(
                mean_catalog(catalog.intensity .* sqrt.(ratios')),
                _PREDICTION_FREQS,
                _PREDICTION_Λ,
            ) rtol = 1.0e-12
        ess = GWBackground._evaluate(
            _spectrum(is, _PREDICTION_FREQS),
            _PREDICTION_Λ,
        ).importance_relative_ess
        @test ess ≈ sum(ratios)^2 / (3 * sum(abs2, ratios))
        @test ess ≈ _expected_ess(is, _PREDICTION_Λ)
    end

    @testset "total rate over a subwindow matches the distribution's normalizer" begin
        Λ = (; H₀ = 67.66, Ωₘ = 0.3, R₀ = 20.0, γ = 2.7, κ = 3.0, zₚ = 2.0)
        window = (; minimum_redshift = 0.5, maximum_redshift = 1.5)
        algorithm = MonteCarlo(_prediction_catalog(); window..., num_redshift_nodes = 32)
        moments = BackgroundMoments(CBCBackground(_madau, algorithm), _PREDICTION_FREQS)(Λ)
        law = RedshiftDistribution(
            _madau(Λ),
            FlatLCDM(Λ.H₀, Λ.Ωₘ);
            window...,
            n_grid = 4000,
        )
        @test moments.observer_merger_rate ≈
            GWDistributions.observer_merger_rate(law) rtol = 1.0e-6
    end

    @testset "gradients match finite differences" begin
        params(x) = (; H₀ = x[1], Ωₘ = x[2], R₀ = x[3], μ = x[4], σ = x[5])
        solver = _background_moments(
            _prediction_background(; intrinsic = _prediction_target),
            _PREDICTION_FREQS,
        )
        x = [67.66, 0.3, 100.0, 1.7, 0.4]
        _check_gradient(v -> 1.0e50 * sum(solver(params(v)).strain_psd), x)
        _check_gradient(
            v -> 1.0e96 * sum(solver(params(v)).intensity_second_moment_rate),
            x,
        )
        _check_gradient(v -> solver(params(v)).observer_merger_rate, x)
    end
end

@testitem "distance ratio" setup = [BackgroundModels, PredictionsSetup] begin
    @testset "distance ratio in every algorithm" begin
        g = _modified_propagation
        Λ = merge(_PREDICTION_Λ, (; Ξ₀ = 1.4, n = 1.9))
        rate(z, Λ) = Λ.R₀ * (1 + z)
        dimmed(power) = (z, Λ) -> rate(z, Λ) / g(z, Λ)^power
        inspiral(; merger_rate = rate, kwargs...) = _inspiral_background(
            merger_rate;
            minimum_redshift = 0,
            maximum_redshift = 2,
            minimum_component_mass = 1.0,
            maximum_component_mass = 3.0,
            num_redshift_nodes = 8,
            kwargs...,
        )
        importance(; kwargs...) = _prediction_background(;
            intrinsic = _prediction_target,
            kwargs...,
        )
        # Intensities scale as g^-2, so the ratio acts on the spectrum as a rate divided by g^2
        # and on the second moment as a rate divided by g^4. It leaves the merger rate alone.
        for background in (_prediction_background, importance, inspiral)
            modified = background(; distance_ratio = g)
            spectrum = _strain_psd(modified, _PREDICTION_FREQS, Λ)
            @test spectrum ≈
                _strain_psd(
                    background(; merger_rate = dimmed(2)),
                    _PREDICTION_FREQS,
                    Λ,
                ) rtol = 1.0e-12
            @test !isapprox(
                spectrum,
                _strain_psd(background(), _PREDICTION_FREQS, Λ);
                rtol = 1.0e-2,
            )
            solver = _spectrum(modified, _PREDICTION_FREQS)
            @test @inferred(solver(Λ)) == spectrum
            _check_gradient(
                x -> 1.0e50 * sum(solver(merge(Λ, (; Ξ₀ = x[1], n = x[2])))),
                [1.4, 1.9],
            )
        end
        for background in (_prediction_background, importance)
            moments = _moments(background(; distance_ratio = g), _PREDICTION_FREQS, Λ)
            @test moments.intensity_second_moment_rate ≈
                _second_moment(
                    background(; merger_rate = dimmed(4)),
                    _PREDICTION_FREQS,
                    Λ,
                ) rtol = 1.0e-12
            @test moments.observer_merger_rate ==
                _moments(background(), _PREDICTION_FREQS, Λ).observer_merger_rate
        end
    end

    @testset "predictions and simulated distances share the distance ratio" begin
        Λ = (;
            H₀ = 67.66,
            Ωₘ = 0.3,
            R₀ = 20.0,
            γ = 2.7,
            κ = 3.0,
            zₚ = 2.0,
            Ξ₀ = 1.4,
            n = 1.9,
        )
        frequencies = 20.0:20.0:80.0
        c = FlatLCDM(Λ.H₀, Λ.Ωₘ)
        window = (; minimum_redshift = 0.1, maximum_redshift = 2.0)
        masses = (; source_frame_mass_1 = [30.0], source_frame_mass_2 = [20.0])
        catalog = ReferenceIntensityCatalog(
            5.0:0.25:250.0,
            TaylorF2(),
            masses;
            proposal = _flat_proposal(keys(masses)...),
            reference_redshift = 0.1,
            cosmology = c,
        )
        bg = CBCBackground(
            _madau,
            MonteCarlo(catalog; window..., num_redshift_nodes = 8);
            distance_ratio = _modified_propagation,
        )
        spectrum = BackgroundSpectrum(bg, frequencies)
        # Sum the waveforms of face-on sources placed at the quadrature nodes, at the distances
        # that a simulation gives them.
        (; redshift, redshift_weights) = spectrum.solver.prepared
        events = with_luminosity_distance(
            StructArray((; redshift)),
            RedshiftDistribution(_madau(Λ), c; window...);
            distance_ratio = z -> _modified_propagation(z, Λ),
        )
        sources = [
            (;
                mass_1 = 30.0 * (1 + event.redshift),
                mass_2 = 20.0 * (1 + event.redshift),
                event.luminosity_distance,
                theta_jn = 0.0,
            )
            for event in events
        ]
        rate = rate_density.(_madau(Λ), redshift)
        volume = 4π .* comoving_volume_element.(Ref(c), redshift)
        weights = @. redshift_weights *
            1.0e-9 *
            rate *
            volume /
            ((1 + redshift) * JULIAN_YEAR_SEC)
        expected = (2 / 5) .* (intensity(frequencies, sources, TaylorF2()) * weights)
        @test spectrum(Λ) ≈ expected rtol = 1.0e-4
    end
end

@testitem "inferred mass bounds of the inspiral" setup = [
    BackgroundModels,
    PredictionsSetup,
] begin
    @testset "inferred mass bounds of the inspiral" begin
        law(Λ) = Population(OrderedUniformSourceMassPair(; Λ.low, Λ.high);
            spin_1z = Uniform(-Λ.high, Λ.high), # must not matter
        )
        algorithm = InspiralApproximation(;
            minimum_redshift = 0,
            maximum_redshift = 2,
            num_redshift_nodes = 8,
        )
        rate = _rate_map((z, Λ) -> Λ.R₀)
        # The lowest cutoff masses fall inside the mass range at 1500 Hz and above.
        frequencies = [40.0, 800.0, 1500.0]
        spectrum = BackgroundSpectrum(
            CBCBackground(rate, algorithm; intrinsic = law),
            frequencies,
        )
        for (low, high) in ((1.0, 2.5), (1.2, 2.0))
            fixed = _inspiral_background(
                (z, Λ) -> Λ.R₀;
                minimum_redshift = 0,
                maximum_redshift = 2,
                minimum_component_mass = low,
                maximum_component_mass = high,
                num_redshift_nodes = 8,
            )
            @test spectrum(merge(_PREDICTION_Λ, (; low, high))) ==
                _strain_psd(fixed, frequencies, _PREDICTION_Λ)
        end
        at(x) = 1.0e50 * sum(spectrum(merge(_PREDICTION_Λ, (; low = x[1], high = x[2]))))
        gradient = ForwardDiff.gradient(at, [1.1, 2.3])
        h = 1.0e-5
        @test gradient[1] ≈ (at([1.1 + h, 2.3]) - at([1.1 - h, 2.3])) / 2h rtol = 1.0e-5
        @test gradient[2] ≈ (at([1.1, 2.3 + h]) - at([1.1, 2.3 - h])) / 2h rtol = 1.0e-5
    end
end

@testitem "custom backgrounds and evaluation counts" setup = [
    BackgroundModels,
    PredictionsSetup,
] begin
    @testset "custom backgrounds add a constructor method" begin
        f = [20.0, 40.0, 80.0]
        Λ = (; A = 1.0e-45, α = -2.3)
        solver = _spectrum(_POWER_LAW, f)
        @test solver(Λ) == Λ.A .* (f ./ 30.0).^Λ.α
        @test _strain_psd(_POWER_LAW, f, Λ) == solver(Λ)
        @test_throws ArgumentError _background_moments(_POWER_LAW, f)
        # Any function of `Λ` can be wrapped, and moments keep only their three fields.
        moments = BackgroundMoments(
            Λ -> (;
                observer_merger_rate = 2.0,
                strain_psd = solver(Λ),
                intensity_second_moment_rate = ones(3, 3),
                extra = nothing,
            ),
        )
        @test moments(Λ) ==
            (;
                strain_psd = solver(Λ),
                intensity_second_moment_rate = ones(3, 3),
                observer_merger_rate = 2.0,
            )
    end

    @testset "custom algorithms predict a CBC background" begin
        bg = CBCBackground(_rate_map((z, Λ) -> Λ.R₀), _AlgorithmToy())
        (; R₀, H₀) = _PREDICTION_Λ
        @test BackgroundSpectrum(bg, _PREDICTION_FREQS)(_PREDICTION_Λ) ≈
            R₀ ./ H₀ ./ _PREDICTION_FREQS
        @test_throws "_AlgorithmToy predicts only" BackgroundMoments(bg, _PREDICTION_FREQS)
    end

    @testset "custom backgrounds with moments support shot noise" begin
        toy = _MomentsToy()
        Λ = (; A = 1.0e-46)
        @test _background_moments(toy, _PREDICTION_FREQS)(Λ).observer_merger_rate == 1.0
        estimator = CrossCorrelationEstimator(
            Network([:H1, :L1, :V1]),
            [20.0, 40.0, 60.0];
            num_segments = 1,
            segment_duration = JULIAN_YEAR_SEC,
        )
        full = _family(estimator, toy; shot_noise = ShotNoise.Full())
        fixed = _family(estimator, toy; shot_noise = ShotNoise.Fixed(Λ))
        shot = covariance_components(full, Λ).shot
        @test !iszero(shot)
        @test covariance_components(fixed, Λ).shot ≈ shot
        @test sum(Matrix, values(_shot_noise_components(estimator, toy, Λ))) ≈ shot
    end

    @testset "each expensive step runs once" begin
        rates, solves, factories, proposals, targets = ntuple(_ -> Ref(0), 5)
        counted_law(counter, value) = _LogDensity(m -> (counter[] += 1; value))
        catalog = _prediction_catalog(; proposal = Population(;
            mass_1 = counted_law(proposals, 0.0),
            mass_2 = _FLAT,
        ))
        function target(Λ)
            factories[] += 1
            return Population(; mass_1 = counted_law(targets, 0.1), mass_2 = _FLAT)
        end
        counted_cosmology(Λ) = _CountedCosmology(FlatLCDM(Λ.H₀, Λ.Ωₘ), solves)
        counted_rate(Λ, _) = _CountedRate(rates, Λ.R₀)
        counters = (; rates, solves, factories, proposals, targets)
        function counted(f)
            foreach(c -> c[] = 0, counters)
            result = f()
            return result, map(getindex, counters)
        end
        ndraws = 3
        cases = ((MonteCarlo, nothing, 0), (ImportanceSampling, target, 1))
        for (Algorithm, intrinsic, reweights) in cases
            algorithm = Algorithm(catalog; _PREDICTION_WINDOW...)
            for (Background, distances) in ((BackgroundSpectrum, 0), (BackgroundMoments, 1))
                bg = CBCBackground(
                    counted_rate,
                    algorithm;
                    intrinsic,
                    cosmology = counted_cosmology,
                )
                solver, prepared = counted(() -> Background(bg, _PREDICTION_FREQS))
                @test prepared ==
                    (;
                        rates = 0,
                        solves = 0,
                        factories = 0,
                        proposals = reweights * ndraws,
                        targets = 0,
                    )
                evaluated = (;
                    rates = _PREDICTION_WINDOW.num_redshift_nodes,
                    solves = distances,
                    factories = reweights,
                    proposals = 0,
                    targets = reweights * ndraws,
                )
                @test last(counted(() -> solver(_PREDICTION_Λ))) == evaluated
                @test last(counted(() -> solver(_PREDICTION_Λ))) == evaluated
                # Likelihood evaluations also need the total rate, so always one solution.
                @test last(counted(() -> GWBackground._evaluate(solver, _PREDICTION_Λ))) ==
                    merge(evaluated, (; solves = 1))
            end
        end

        # MonteCarlo contracts its Gram matrix once, and only for moments.
        mc = _prediction_background()
        moments = _background_moments(mc, _PREDICTION_FREQS)
        @test GWBackground._gram(moments.solver, nothing) === moments.solver.gram
        @test !hasproperty(_spectrum(mc, _PREDICTION_FREQS).solver, :gram)
    end
end

@testitem "invalid predictions" setup = [BackgroundModels, PredictionsSetup] begin
    @testset "invalid algorithms, arguments and populations are rejected" begin
        catalog = _prediction_catalog()
        window(; kwargs...) = merge(_PREDICTION_WINDOW, NamedTuple(kwargs))
        for Algorithm in (MonteCarlo, ImportanceSampling)
            # Integer bounds convert.
            @test Algorithm(catalog; window(; maximum_redshift = 2)...).maximum_redshift ===
                2.0
            for bad in (
                    window(; num_redshift_nodes = 0),
                    window(; minimum_redshift = 2.0),
                    window(; maximum_redshift = Inf),
                    window(; maximum_redshift = NaN),
                    window(;
                        minimum_redshift = 0.05,
                    ), # below the catalog reference redshift
                )
                @test_throws ArgumentError Algorithm(catalog; bad...)
            end
        end
        inspiral_window = (; minimum_redshift = 0.0, maximum_redshift = 2.0)
        inspiral = InspiralApproximation(; inspiral_window...)
        @test_throws ArgumentError InspiralApproximation(; inspiral_window..., alpha = 0.0)
        @test_throws ArgumentError InspiralApproximation(;
            inspiral_window...,
            num_redshift_nodes = 0,
        )
        @test_throws ArgumentError InspiralApproximation(;
            minimum_redshift = -0.1,
            maximum_redshift = 1.0,
        )

        mc = MonteCarlo(catalog; _PREDICTION_WINDOW...)
        is = ImportanceSampling(catalog; _PREDICTION_WINDOW...)
        rate = _rate_map((z, Λ) -> Λ.R₀)
        spectrum(algorithm; kwargs...) = BackgroundSpectrum(
            CBCBackground(rate, algorithm; kwargs...),
            _PREDICTION_FREQS,
        )
        @test_throws ArgumentError CBCBackground(rate, mc; intrinsic = _prediction_target)
        @test_throws ArgumentError CBCBackground(rate, is)
        @test_throws ArgumentError CBCBackground(rate, inspiral)
        @test_throws ArgumentError BackgroundMoments(
            CBCBackground(rate, inspiral; intrinsic = _prediction_target),
            _PREDICTION_FREQS,
        )
        # The rate is a function of `Λ` and the cosmology, so a wrong one is rejected on evaluation:
        # a function that does not return a rate, and a rate that is not wrapped in a function.
        evaluate(merger_rate) = _strain_psd(
            CBCBackground(merger_rate, mc),
            _PREDICTION_FREQS,
            _PREDICTION_Λ,
        )
        @test_throws TypeError evaluate((Λ, _) -> Λ.R₀)
        @test_throws MethodError evaluate(rate(_PREDICTION_Λ, nothing))
        @test_throws MethodError CBCBackground(rate, "MonteCarlo")
        # Errors name what is wrong: the algorithm, or the frequencies.
        no_moments = CBCBackground(rate, inspiral; intrinsic = _prediction_target)
        @test_throws "InspiralApproximation predicts only" BackgroundMoments(
            no_moments,
            _PREDICTION_FREQS,
        )
        @test_throws "frequencies must be a vector" BackgroundMoments(
            CBCBackground(rate, mc),
            20.0,
        )
        estimator = CrossCorrelationEstimator(
            Network([:H1, :L1]),
            [20.0, 40.0];
            num_segments = 1,
            segment_duration = JULIAN_YEAR_SEC,
        )
        @test_throws "got ImportanceSampling" _family(
            estimator,
            CBCBackground(rate, is; intrinsic = _prediction_target);
            shot_noise = ShotNoise.Projected(_PREDICTION_Λ; rank = 1),
        )

        # Populations returned at Λ.
        masses = OrderedUniformSourceMassPair(; low = 1.0, high = 2.0)
        bad_targets = (
            Λ -> Uniform(1.0, 3.0),
            Λ -> Population(; mass_1 = Uniform(1.0, 3.0)),
            Λ -> merge(_prediction_target(Λ), Population(; spin = Uniform())),
            Λ -> merge(_prediction_target(Λ), Population(; redshift = Uniform())),
            Λ -> Population(masses; mass_2 = Uniform(1.0, 2.0), redshift = Uniform()),
        )
        for intrinsic in bad_targets
            @test_throws ArgumentError spectrum(is; intrinsic)(_PREDICTION_Λ)
            @test_throws ArgumentError spectrum(inspiral; intrinsic)(_PREDICTION_Λ)
        end
        # A mass law other than the ordered uniform pair.
        not_a_pair = Λ -> Population(; source_frame_mass_1 = Uniform(1.0, 2.0))
        @test_throws ArgumentError spectrum(inspiral; intrinsic = not_a_pair)(_PREDICTION_Λ)
        # Errors of the user's function propagate.
        failing = spectrum(is; intrinsic = Λ -> throw(KeyError(:x)))
        @test_throws KeyError failing(_PREDICTION_Λ)

        # A draw outside the proposal's support cannot be reweighted, but can be averaged.
        outside = _prediction_catalog(; proposal = Population(;
            mass_1 = Uniform(1.0, 2.0),
            mass_2 = Uniform(1.0, 2.0),
        ))
        @test_throws ArgumentError spectrum(
            ImportanceSampling(outside; _PREDICTION_WINDOW...);
            intrinsic = _prediction_target,
        )
        @test spectrum(MonteCarlo(outside; _PREDICTION_WINDOW...))(_PREDICTION_Λ) ==
            spectrum(mc)(_PREDICTION_Λ)

        # A target with no support on the catalog gives zero moments and the physical rate.
        empty = _moments(
            _prediction_background(;
                intrinsic = Λ -> Population(;
                    mass_1 = Uniform(5.0, 6.0),
                    mass_2 = Uniform(1.0, 2.0),
                ),
            ),
            _PREDICTION_FREQS,
            _PREDICTION_Λ,
        )
        @test iszero(empty.strain_psd) && iszero(empty.intensity_second_moment_rate)
        @test empty.observer_merger_rate ==
            _total_rate(_prediction_background(), _PREDICTION_Λ)
    end
end

@testitem "background type inference" setup = [BackgroundModels, PredictionsSetup] begin
    @testset "background evaluations are inferred" begin
        mc = _prediction_background()
        spectrum = _spectrum(mc, _PREDICTION_FREQS)
        moments = _background_moments(mc, _PREDICTION_FREQS)
        @test (@inferred spectrum(_PREDICTION_Λ)) isa Vector{Float64}
        @test (@inferred moments(_PREDICTION_Λ)) isa NamedTuple
        @test (@inferred GWBackground._evaluate(spectrum, _PREDICTION_Λ)) isa NamedTuple
        is = _prediction_background(; intrinsic = _prediction_target)
        for s in (
                _spectrum(is, _PREDICTION_FREQS),
                _background_moments(is, _PREDICTION_FREQS),
            )
            @inferred s(_PREDICTION_Λ)
            @inferred GWBackground._evaluate(s, _PREDICTION_Λ)
        end
    end
end

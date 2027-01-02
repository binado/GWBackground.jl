# Repository Guidelines

Julia package for astrophysical stochastic gravitational-wave background (SGWB) modeling and inference. Prototyping phase: breaking changes are fine, backwards compatibility is not a concern.

## Layout

- `src/`: cosmology-agnostic physics and array kernels, detectors, catalogs, and Gaussian likelihoods. Entry point: `src/GWBackground.jl`.
- `ext/`: optional package extensions (`GWBackgroundDynamicPPLExt`, `GWBackgroundForwardDiffExt`, `GWBackgroundTimeseriesToolsExt`).
- `test/`: test suite (`test/Project.toml` is a workspace member).
- `scripts/`: developer utilities (ORF fixture generation and package microbenchmarks).

## Architecture

- `CBCBackground(rate, algorithm; intrinsic, cosmology, distance_ratio)` holds the grid-independent model. `BackgroundSpectrum(background, f)` and `BackgroundMoments(...)` (`src/background.jl`) do the `Λ`-independent work and return a callable of `Λ`: the spectrum, or the named tuple `(; strain_psd, intensity_second_moment_rate, observer_merger_rate)`. `rate(Λ, cosmology)` returns a `GWDistributions.AbstractRateDensity` and `intrinsic` maps `Λ` to the target `Population`. Modified propagation enters only through `distance_ratio(z, Λ)`, the GW-to-EM luminosity-distance ratio (`distance_ratio(z)` in the population overload of `simulate`); its parametrization and parameter names belong to the caller.
- `MonteCarlo` and `ImportanceSampling` (`src/catalog/`) average a face-on `ReferenceIntensityCatalog`, which stores its original draws, their `proposal` and the `inclination` model (`src/inclination.jl`) that supplies every orientation average. The generator selects the model through `inclination(generator)`. Production uses `MonteCarlo`.
- A new way to predict the spectrum is a background type with a `BackgroundSpectrum(::MyBackground, f)` method that wraps a function of `Λ`, and optionally `BackgroundMoments(::MyBackground, f)` and `inclination(::MyBackground)` for shot noise. The wrapped solvers cache only what does not depend on `Λ` and are never mutated, so chains share them. To predict a `CBCBackground` another way, subtype `AbstractCBCAlgorithm` and dispatch those methods on `CBCBackground{<:MyAlgorithm}`.
- Build the rate once per proposal from the resolved cosmology, evaluate it once per redshift node, and take distances and `observer_merger_rate` from one `CosmologySolution`.
- `CrossCorrelationEstimator` (`src/estimator.jl`) holds the `Network`, frequency grid and segmentation (`num_segments`, `segment_duration` in seconds, GPS `start_time`, `window` and `overlap`, whose time weighting is in `src/segment_overlap.jl`); its derived `observation_time` is in seconds. Simulation and inference share it.
- CBC simulation (`src/simulation.jl`) owns counts, segmentation and projection: `draw_num_events_per_segment` (Poisson counts over the whole exposure), `split_events_into_segments` (views of a vector of events, no copies) and threaded `project_background(rng, estimator, segments, generator; ...)`, each returning plain data with an explicit RNG. `simulate(rng, estimator, pop, generator; ...)` chains them for a `GWDistributions.Population` and adds the luminosity distances. Results may differ across thread counts only by summation roundoff; never key state by thread ID. Projection reuses per-chunk accumulators so memory stays bounded by the thread count rather than the number of segments.
- Events are projected with `GWDetectors.project!` at the sidereal time of their arrival, and segment noise is a `GWNoise.GaussianNoise`.
- Predictions and the likelihoods work on plain arrays.
- `ext/GWBackgroundTimeseriesToolsExt.jl` adds `TimeseriesTools.Spectrum` methods for the package's types. There are no plot functions.
- `distribution(estimator, background; mask, shot_noise)` prepares a callable Gaussian family (`src/cross_correlation.jl`, `src/shot_noise/`); `shot_noise` is an `AbstractShotNoise` subtype (`NoShotNoise`, `FullShotNoise`, `FixedShotNoise`, `ProjectedShotNoise`, `SegmentedShotNoise`), prepared into a `_PreparedShotNoise` subtype. `family(Λ)` is the Gaussian law of the counted pair-major vector. `likelihood(family, measurement)` or `likelihood(family, X)` binds data (see `src/likelihood.jl` and `src/compressed_likelihood.jl`).
- `ForwardDiff` is a `[weakdeps]` package extension (`ext/GWBackgroundForwardDiffExt.jl`) providing the `ForwardDiff.Dual` BLAS-packed `_matvec` overload.
- Measurements are plain structs: store them with `JLD2.save_object(path, measurement)` and read them with `JLD2.load_object(path)` (JLD2 is a user-side dependency, not a package dependency). Regenerate files after a change to `CrossCorrelationMeasurement`'s fields.
- Detector code: `src/detector/`. Geometry is `GWDetectors.Detector` and noise curves are `GWNoise.InterpolatedPSD` (GravitationalWaves.jl); a `Network` pairs them under unique names. Use their APIs; do not copy detector tables or noise curves into this repo.
- Cosmology comes from Hubble.jl and distributions from GWDistributions (GravitationalWaves.jl); both are declared in `Project.toml`. Use their APIs; do not copy them into this repo. On a redshift grid, tabulate luminosity distances with `solve(c; grid)` and `luminosity_distance(sol)`. `E`, `hubble_distance`, and a single `luminosity_distance(c, z)` stay on the cosmology.
- Waveforms for new catalogs come from `PhenomWaveforms` in GravitationalWaves.jl, not a local generator.
- Network-accepting functions take `(network, frequencies)` in that order. Observation times and segment durations are in seconds.
- Units (`src/units.jl`): public entry points accept plain numbers or DynamicQuantities quantities and convert with `_to_unit` on entry. Kernels see plain numbers. Unit factors are `const`s built from `u"..."`; `uconvert` allocates, so keep it out of anything evaluated per `Λ`.

## Commands

- `just fmt` / `just fmt-check` / `just lint`: format, check, or lint Julia sources with Fatou (`fatou.toml`); `prek install` runs the same checks on staged files.
- `just test`: run the package test suite through `Pkg.test()`.
- One CI group: `julia --project=. -e 'using Pkg; Pkg.test(; test_args = ["core"])'` (or `"turing"`). To run single test items, use JuliaMCP or an editor.

## Conventions

- Julia 1.13. Run `just fmt` before committing.
- Keep Unicode scientific identifiers (`Ωₘ`, `γ`, `Λ`, `R₀`, ...).
- Tests are test items (`@testitem`) in `test/test_<area>.jl`; they are discovered, not listed. Tag those that need Turing `:turing`. Shared imports and helpers are a `@testsnippet` in the same file, and the fixtures shared by several files are the `@testmodule`s `BackgroundModels` and `StokesReference`. Put assertions in a `@testset`, whose local scope keeps variables from clashing with imported names. Test-only dependencies go in `test/Project.toml`, a workspace member.
- Build small catalog fixtures in memory inside the tests.
- Prefer focused numerical tests with explicit tolerances (cosmology, redshift integrals, likelihoods, interpolation).
- Keep type-stable code in likelihood, redshift and spectral-density paths.
- Run `just test` before opening a pull request.
- Commits and PR titles use Conventional Commits (`feat:`, `fix:`, `refactor!:` for breaking changes), imperative and scoped to one logical change.
- PRs: short summary, testing performed, links to issues; note behavior changes, fixture updates and performance-sensitive changes.

## Invariants

Enforce invariants in the code (types, constructors, dispatch), not in prose. Do not document an invariant in this file or in comments as a substitute for enforcing it; if a rule can only be stated as "callers must...", fix the type design instead, and report the offender.

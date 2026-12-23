# GWBackground

Kernels, Gaussian likelihoods, and Turing extension: cosmology-agnostic physics, detectors, catalogs. Entry point: `src/GWBackground.jl`.

- Production spectrum: `CompactBinaryBackground` over a face-on `ReferenceIntensityCatalog` (`src/catalog/reference.jl`). Its `weighting` is `UniformWeights()` or `Reweighting(log_prob)`.
- Spectral models subtype `AbstractBackground` and implement `spectral_density(model, frequencies, Λ)`. `merger_rate(z, Λ)` returns a scalar. `background_moments(model, frequencies, Λ)` evaluates a model once into `BackgroundMoments`.
- `CrossCorrelationEstimator` (`src/estimator.jl`) holds the `Network`, frequency grid and segmentation (`num_segments`, `segment_duration` in seconds); its derived `observation_time` is in seconds. Simulation and inference share it.
- CBC simulation (`src/simulation.jl`) owns counts, segmentation and projection: `draw_num_events_per_segment` (Poisson counts over the whole exposure), `split_events_into_segments` (views of a vector of events, no copies) and threaded `project_background(rng, estimator, segments, generator; ...)`, each returning plain data with an explicit RNG. `simulate_cbc_background_data(rng, estimator, pop, generator; ...)` chains them for a `GWDistributions.Population` and adds the luminosity distances. Results may differ across thread counts only by summation roundoff; never key state by thread ID. Projection reuses per-chunk accumulators so memory stays bounded by the thread count rather than the number of segments.
- `simulation(estimator, FixedSpectrumInjection(spectrum); detector_noise)` is the retained fixed-spectrum path; `rand(rng, experiment)` draws a full `CrossCorrelationMeasurement`.
- `distribution(estimator, background; mask, shot_noise)` prepares a callable Gaussian family (`src/cross_correlation.jl`, `src/shot_noise.jl`); `family(Λ)` is the Gaussian law of the counted pair-major vector. `likelihood(family, measurement)` or `likelihood(family, X)` binds data (see `src/likelihood.jl` and `src/compressed_likelihood.jl`).
- `ForwardDiff` is a `[weakdeps]` package extension (`ext/GWBackgroundForwardDiffExt.jl`) providing the `ForwardDiff.Dual` BLAS-packed `_contract_intensity` overload.
- Measurements are plain structs: store them with `JLD2.save_object(path, measurement)` and read them with `JLD2.load_object(path)` (JLD2 is a user-side dependency, not a package dependency). Regenerate files after a change to `CrossCorrelationMeasurement`'s fields.
- Detector code: `src/detector/`. Geometry is `GWDetectors.Detector` and noise curves are `GWNoise.TabulatedPSD` (GravitationalWaves.jl); a `Network` pairs them under unique names. Use their APIs; do not copy detector tables or noise curves into this repo.
- Cosmology comes from Hubble.jl and distributions from GWDistributions (GravitationalWaves.jl); both are declared in `Project.toml`. Use their APIs; do not copy them into this repo. On a redshift grid, tabulate luminosity distance and all-sky volume with `solve(c; grid)` and `luminosity_distance(sol)` and `4π .* comoving_volume_element(sol)` from that `CosmologySolution`. `E`, `hubble_distance`, and a single `luminosity_distance(c, z)` stay on the cosmology.
- Waveforms for new catalogs come from `FrequencyDomainWaveforms` in GravitationalWaves.jl, not a local generator.
- Network-accepting functions take `(network, frequencies)` in that order. Observation times and segment durations are in seconds.
- Units (`src/units.jl`): public entry points accept plain numbers or DynamicQuantities quantities and convert with `_to_unit` on entry. Kernels see plain numbers. Unit factors are `const`s built from `u"..."`; `uconvert` allocates, so keep it out of anything evaluated per `Λ`.

## Testing

- Build small catalog fixtures in memory inside the tests.
- Prefer focused numerical tests with explicit tolerances (cosmology, redshift integrals, likelihoods, interpolation).
- Keep type-stable code in likelihood, redshift and spectral-density paths.

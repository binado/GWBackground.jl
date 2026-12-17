# GWBackground

Kernels, Gaussian likelihoods, and Turing extension: cosmology-agnostic physics, detectors, catalogs. Entry point: `src/GWBackground.jl`.

- Production spectrum: `CompactBinaryBackground` over a face-on `ReferenceIntensityCatalog` (`src/catalog/reference.jl`). Its `weighting` is `UniformWeights()` or `Reweighting(log_prob)`.
- Spectral models subtype `AbstractBackground` and implement `spectral_density(model, frequencies, Λ)`. `merger_rate(z, Λ)` returns a scalar. `background_moments(model, frequencies, Λ)` evaluates a model once into `BackgroundMoments`.
- `CrossCorrelationEstimator` (`src/estimator.jl`) holds the `Network`, frequency grid and segmentation (`num_segments`, `segment_duration` in seconds); its derived `observation_time` is in Julian years. Simulation and inference share it.
- `simulation(estimator, injection; detector_noise)` binds a `CBCBackgroundInjection` or `FixedSpectrumInjection` (`src/simulation.jl`); `rand(rng, experiment)` draws a full `CrossCorrelationMeasurement`.
- `distribution(estimator, background; mask, shot_noise, sky)` prepares a callable Gaussian family (`src/cross_correlation.jl`, `src/shot_noise.jl`); `family(Λ)` is the Gaussian law of the counted pair-major vector. `likelihood(family, measurement)` or `likelihood(family, X)` binds data (see `src/likelihood.jl` and `src/compressed_likelihood.jl`).
- `ForwardDiff` is a `[weakdeps]` package extension (`ext/GWBackgroundForwardDiffExt.jl`) providing the `ForwardDiff.Dual` BLAS-packed `_contract_intensity` overload.
- Measurements are plain structs: store them with `JLD2.save_object(path, measurement)` and read them with `JLD2.load_object(path)` (JLD2 is a user-side dependency, not a package dependency). Regenerate files after a change to `CrossCorrelationMeasurement`'s fields.
- Detector code: `src/detector/`. Geometry is `GWDetectors.Detector` and noise curves are `GWNoise.TabulatedPSD` (GravitationalWaves.jl); a `Network` pairs them under unique names. Use their APIs; do not copy detector tables or noise curves into this repo.
- Cosmology comes from BackgroundCosmology.jl and distributions from GWDistributions (GravitationalWaves.jl); both are declared in `Project.toml`. Use their APIs; do not copy them into this repo. On a redshift grid, tabulate luminosity distance and all-sky volume with `solve(c; grid)` and `distance_and_volume_grid` of that `CosmologySolution`. `E`, `hubble_distance`, and a single `luminosity_distance(c, z)` stay on the cosmology.
- Waveforms for new catalogs come from `FrequencyDomainWaveforms` in GravitationalWaves.jl, not a local generator.
- Network-accepting functions take `(network, frequencies)` in that order. Observation time is `observation_time` in Julian years; segment durations are in seconds.

## Testing

- Build small catalog fixtures in memory inside the tests.
- Prefer focused numerical tests with explicit tolerances (cosmology, redshift integrals, likelihoods, interpolation).
- Keep type-stable code in likelihood, redshift and spectral-density paths.

# GWBackground

Kernels, Gaussian likelihoods, and Turing extension: cosmology-agnostic physics, detectors, catalogs. Entry point: `src/GWBackground.jl`.

- Production spectrum: `CatalogModel` over a face-on `ReferenceCatalog` (`src/catalog/reference.jl`). Its `weighting` is `UniformWeights()` or `Reweighting(log_prob)`.
- Spectral models subtype `AbstractBackgroundModel` and implement `spectral_density(model, Λ)`; `merger_rate(z, Λ)` returns a scalar. `background_moments(model, Λ)` evaluates a model once into `BackgroundMoments` (used by likelihoods in `src/likelihood.jl`).
- `ForwardDiff` is a `[weakdeps]` package extension (`ext/GWBackgroundForwardDiffExt.jl`) providing the `ForwardDiff.Dual` BLAS-packed `_contract_intensity` overload.
- Background HDF5 I/O (`write(path, measurement::CrossCorrelationMeasurement)`, `read(path, CrossCorrelationMeasurement)`) is declared in `src/io.jl` and implemented by the `HDF5` package extension (`ext/GWBackgroundHDF5Ext.jl`).
- Detector code: `src/detector/`. Geometry is `GWDetectors.Detector` and noise curves are `GWNoise.TabulatedPSD` (GravitationalWaves.jl); a `Network` pairs them under unique names. Use their APIs; do not copy detector tables or noise curves into this repo.
- Cosmology comes from BackgroundCosmology.jl and distributions from GWDistributions (GravitationalWaves.jl); both are declared in `Project.toml`. Use their APIs; do not copy them into this repo.
- Waveforms for new catalogs come from `FrequencyDomainWaveforms` in GravitationalWaves.jl, not a local generator.
- Network-accepting functions take `(network, frequencies)` in that order. Observation time is `observation_time` in Julian years.

## Testing

- Build small catalog fixtures in memory inside the tests.
- Prefer focused numerical tests with explicit tolerances (cosmology, redshift integrals, likelihoods, interpolation).
- Keep type-stable code in likelihood, redshift and spectral-density paths.

# Gaussian likelihoods and inference

```@meta
CurrentModule = GWBackground
```

## Physical units and normalization

- **Observed frequencies**: `frequencies` are in **Hz**.
- **Observation time**: `observation_time` is in **Julian years** (converted internally to seconds via `year_to_second`).
- **Total merger rate**: `total_merger_rate(bg, Λ)` returns the observer-frame merger rate in **Hz** ($\mathrm{s}^{-1}$).
- **Cross-correlation normalization**: for detector pair $(a, b)$ at frequency $f$, the expected cross-correlation matrix entry is

```math
X_{ab}(f) = \Gamma_{ab}(f)\,\bar{C}^{\mathrm{draft}}_{ab}(f)
= \Gamma_{ab}(f)\,S_h(f \mid \Lambda),
```

where $\Gamma_{ab}(f)$ is the normalized overlap reduction function (`NORMALIZED_ORF_SCALE` = $5/(8\pi)$) and $S_h(f \mid \Lambda)$ is the one-sided strain spectral density returned by [`spectral_density`](@ref).

## Frequency-grid-independent backgrounds and callables

Background models such as [`CompactBinaryBackground`](@ref) and [`InspiralBackground`](@ref) are constructed without an observed frequency grid. You can evaluate them on any frequency grid `frequencies` (in Hz), or bind the grid once to obtain a reusable callable `Λ -> ...`:

```julia
S_h = spectral_density(bg, frequencies, Λ)   # direct evaluation
f_S = spectral_density(bg, frequencies)       # reusable callable: f_S(Λ)
```

The same factory/callable pattern applies to [`CrossCorrelationModel`](@ref) methods:

- `expected_cross_correlation(correlation)` returns `Λ -> expected_cross_correlation(correlation, Λ)` (a `P × F` matrix).
- `covariance(correlation)` returns `Λ -> covariance(correlation, Λ)` (an `N × N` symmetric matrix in pair-major counted order).

## Pair-major counted mask ordering

[`CrossCorrelationModel`](@ref) binds a background, [`Network`](@ref), `frequencies`, `observation_time`, optional `mask`, `shot_noise` strategy, and optional `sky::SkySample`:

- `mask` may be `nothing`, a `Bool` vector of length `F`, or a `Bool` matrix of size `(P, F)` in [`detector_pairs`](@ref) order.
- Counted entries are those kept by `mask` that also have finite, positive detector noise.
- [`analysis_mask`](@ref)`(correlation)` returns the resulting `(P, F)` `BitMatrix`.
- [`cross_correlation_vector`](@ref)`(correlation, X)` flattens a `(P, F)` matrix `X` into a length-`N` vector in **pair-major order** (pair outermost, frequency innermost) over the counted entries.

## Shot-noise variants and likelihoods

For detector noise alone, use `ShotNoise.None()`. For catalog shot noise (requiring a `SkySample` and a [`CompactBinaryBackground`](@ref)), select `ShotNoise.Full()`, `ShotNoise.Fixed(Λ₀)`, or `ShotNoise.Projected(Λ₀; rank = 40)`.

Bind a `(P, F)` cross-correlation matrix `X` to `correlation` with [`likelihood`](@ref)`(correlation, X)`, and score proposals with `loglikelihood(ℒ, Λ)`. See [Noise models and shot-noise variants](noise-models.md) for the mathematical details and automatic QR compression.

For predictive workflows or diagnostics, sample directly from `distribution(correlation, Λ)` (length-`N` counted vector) or simulate full `(P, F)` segmented data with [`simulate_cross_correlation`](@ref).

## Turing inference and site behavior

[`gwbackground_turing_model`](@ref)`(ℒ, prior_model)` constructs a Turing `@model` from a bound likelihood `ℒ` and a `prior_model` returning a hyperparameter `NamedTuple` `Λ`:

- The normalized log likelihood is accumulated directly via `Turing.@addlogprob!`; there is **no** explicit `data ~ ...` observed site. Use `distribution(correlation, Λ)` or [`simulate_cross_correlation`](@ref) for posterior predictive draws.
- For [`CompactBinaryBackground`](@ref), evaluations record the derived sites `total_merger_rate` (observer-frame Hz) and `importance_relative_ess`.
- Pin nuisance parameters with standard Turing conditioning (`tm | (; R₀ = 30.0)`).

## End-to-end workflow

The example below reads a format-version-2 HDF5 measurement, binds its frequency grid to two backgrounds, scores a masked `P × F` matrix, and builds a conditioned Turing model:

```julia
using BackgroundCosmology: FlatLCDM
using Distributions: Uniform
using GWBackground
using HDF5
using Turing

# 1. Read a format-version-2 HDF5 cross-correlation measurement (uniformly spaced in Hz).
measurement = read("measurement.h5", CrossCorrelationMeasurement)
frequencies = measurement.frequencies
X = measurement.cross_correlation_estimator   # (P, F) matrix

# 2. Construct frequency-grid-independent backgrounds.
inspiral = InspiralBackground(
    (z, Λ) -> Λ.R₀;
    minimum_redshift = 0.05,
    maximum_redshift = 1.0,
    minimum_component_mass = 1.0,
    maximum_component_mass = 2.5,
    redshift_quadrature_order = 8,
)
# Compare spectra on the measurement's frequency grid:
S_inspiral = spectral_density(inspiral, frequencies, (; H0 = 67.66, Ωm = 0.3096, R₀ = 30.0))

# 3. Bind network, frequency grid, and mask into a CrossCorrelationModel.
network = Network([:H1, :L1, :V1])
mask = [true true false true true;
        true true true  true true;
        true false true true true]
correlation = CrossCorrelationModel(
    inspiral, network, frequencies;
    observation_time = 1.0,
    mask,
    shot_noise = ShotNoise.None(),
)

# 4. Score the masked (P, F) matrix and construct a conditioned Turing model.
ℒ = likelihood(correlation, X)
logL = loglikelihood(ℒ, (; H0 = 67.66, Ωm = 0.3096, R₀ = 30.0))

@model function prior()
    H0 ~ Uniform(40.0, 100.0)
    Ωm ~ Uniform(0.1, 0.5)
    R₀ ~ Uniform(10.0, 80.0)
    return (; H0, Ωm, R₀)
end

tm = gwbackground_turing_model(ℒ, prior()) | (; Ωm = 0.3096, R₀ = 30.0)
```

## API migration table

The table below maps removed transitional APIs to the current API. External callers (including downstream scripts or notebooks) should update to the new names and signatures:

| Removed API | Current API | Notes |
|:--|:--|:--|
| `ReferenceCatalog` | [`ReferenceIntensityCatalog`](@ref) | Stores face-on intensities on a reference frequency grid. |
| `CatalogModel(ref; frequencies, ...)` | [`CompactBinaryBackground`](@ref)`(ref; ...)` | Frequency-grid independent; `UniformWeights()` no longer takes `cache_second_moment`. |
| `spectral_density(bg, Λ)` | [`spectral_density`](@ref)`(bg, frequencies, Λ)` | One-arg/two-arg `spectral_density(bg, frequencies)` returns a callable `Λ -> ...`. |
| `background_moments(bg, Λ)` | [`background_moments`](@ref)`(bg, frequencies, Λ)` | Two-arg `background_moments(bg, frequencies)` returns a callable `Λ -> ...`. |
| `DetectorNoise(net, freqs; ...)` | [`CrossCorrelationModel`](@ref)`(bg, net, freqs; shot_noise = ShotNoise.None(), ...)` | Binds background, network, frequencies, mask, and shot-noise strategy. |
| `DetectorAndShotNoise(net, freqs, sky; ...)` | [`CrossCorrelationModel`](@ref)`(bg, net, freqs; sky, shot_noise = ShotNoise.Full(), ...)` | Pass `ShotNoise.Fixed(Λ₀)` or `ShotNoise.Projected(Λ₀; rank)` directly. |
| `ShotNoise.Fixed(model, Λ₀)` | `ShotNoise.Fixed(Λ₀)` | Model is already bound by `CrossCorrelationModel`. |
| `ShotNoise.Projected(model, Λ₀; rank)` | `ShotNoise.Projected(Λ₀; rank)` | Model is already bound by `CrossCorrelationModel`. |
| `fix_shot_noise(obs, bg, Λ₀)` | `ShotNoise.Fixed(Λ₀)` in `CrossCorrelationModel` | Precompute fixed shot covariance at construction time. |
| `observation_vector(obs, X)` | [`cross_correlation_vector`](@ref)`(correlation, X)` | Extracts counted `(P, F)` entries in pair-major order. |
| `mean_cross_power(obs, m)` | [`expected_cross_correlation`](@ref)`(correlation, Λ)` | Returns the `(P, F)` matrix; `cross_correlation_vector` extracts counted entries. |
| `covariance(obs, m)` / `distribution(obs, m)` | [`covariance`](@ref)`(correlation, Λ)` / [`distribution`](@ref)`(correlation, Λ)` | Parameterized directly by `Λ` rather than `BackgroundMoments`. |
| `gwbackground_turing_model(bg, obs, data, prior)` | `ℒ = likelihood(correlation, X); gwbackground_turing_model(ℒ, prior)` | `likelihood` binds the `(P, F)` matrix `X` once; no explicit `data` site in Turing. |

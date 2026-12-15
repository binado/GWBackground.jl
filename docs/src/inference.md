# Gaussian likelihoods and inference

```@meta
CurrentModule = GWBackground
```

## Physical units and normalization

- `frequencies` are in Hz. The Gaussian likelihood uses uniformly spaced bins.
- `observation_time` is in Julian years and is converted internally to seconds.
- `total_merger_rate(bg, Λ)` returns the observer-frame merger rate in Hz ($\mathrm{s}^{-1}$).

A [`CrossCorrelationMeasurement`](@ref) stores the segment-averaged pair statistic $X_{ab}(f)$ in Hz$^{-1}$. Where the overlap reduction function is nonzero, it relates to the draft's overlap-normalized estimator by

```math
X_{ab}(f) = \Gamma_{ab}(f)\,\bar{C}^{\mathrm{draft}}_{ab}(f),\qquad \Gamma_{ab}(f)\ne 0.
```

At fixed hyperparameters $\Lambda$, the mean across realizations is

```math
\mathbb{E}[X_{ab}(f)\mid\Lambda] = \Gamma_{ab}(f)\,S_h(f \mid \Lambda),
```

where $S_h(f \mid \Lambda)$ is the one-sided strain spectral density returned by [`spectral_density`](@ref). The normalized sky measure $d\Omega/(4\pi)$ gives `NORMALIZED_ORF_SCALE` = $5/2$, equivalent to a prefactor of $5/(8\pi)$ with $d\Omega$.

At an overlap zero, $X_{ab}(f)$ is still defined and can fluctuate around its zero mean. Dividing by $\Gamma_{ab}(f)$ would be undefined there. The likelihood works directly with $X$ and its covariance, so these bins remain eligible for analysis.

## Frequency-grid-independent backgrounds and callables

Background models such as [`CompactBinaryBackground`](@ref) and [`InspiralBackground`](@ref) are constructed without an observed frequency grid. Evaluate them on a supported frequency grid (in Hz), or bind the grid once to obtain a reusable callable `Λ -> ...`:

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
- Counted entries are those kept by `mask` that also have finite detector noise. The noise in each counted bin must be positive.
- [`analysis_mask`](@ref)`(correlation)` returns the resulting `(P, F)` `BitMatrix`.
- [`cross_correlation_vector`](@ref)`(correlation, X)` flattens a `(P, F)` matrix `X` into a length-`N` vector in **pair-major order** (pair outermost, frequency innermost) over the counted entries.

## Shot-noise variants and likelihoods

The default `ShotNoise.None()` uses detector noise alone. `ShotNoise.Full()` is the reference for proposal-dependent shot covariance. `ShotNoise.Fixed(Λ₀)` and `ShotNoise.Projected(Λ₀; rank = 40)` approximate it. All three require a `SkySample` and a [`CompactBinaryBackground`](@ref). The projected variant also requires `UniformWeights()`.

Bind a `(P, F)` cross-correlation matrix `X` to `correlation` with [`likelihood`](@ref)`(correlation, X)`, and score proposals with `loglikelihood(ℒ, Λ)`. See [Noise models and shot-noise variants](noise-models.md) for the mathematical details and automatic QR compression.

For predictive workflows or diagnostics, sample directly from `distribution(correlation, Λ)` (length-`N` counted vector) or simulate full `(P, F)` segmented data with [`simulate_cross_correlation`](@ref).

## Turing inference and site behavior

[`gwbackground_turing_model`](@ref)`(ℒ, prior_model)` constructs a Turing `@model` from a bound likelihood `ℒ` and a `prior_model` returning a hyperparameter `NamedTuple` `Λ`:

- The normalized log likelihood is accumulated directly via `Turing.@addlogprob!`; there is **no** explicit `data ~ ...` observed site. Use `distribution(correlation, Λ)` or [`simulate_cross_correlation`](@ref) for posterior predictive draws.
- For [`CompactBinaryBackground`](@ref), evaluations record the derived sites `total_merger_rate` (observer-frame Hz) and `importance_relative_ess`.
- Pin nuisance parameters with standard Turing conditioning (`tm | (; R₀ = 30.0)`).

## End-to-end workflow

This example compares spectra and likelihood scores for a small waveform catalog and an analytic inspiral background at fixed hyperparameters. Run it with `julia --project=GWBackground/test` from the instantiated workspace. It writes and reads a mock format-version-2 HDF5 file on a uniform grid. For an existing measurement, read it with `read(path, CrossCorrelationMeasurement)` and supply the detector network and observation time used to obtain it. Its rows follow [`detector_pairs`](@ref) order.

```julia
using BackgroundCosmology: FlatLCDM
using Distributions: Uniform
using FrequencyDomainWaveforms: IMRPhenomXAS
using GWBackground
using HDF5
using Random: Xoshiro
using Turing

Λ₀ = (; H0 = 67.66, Ωm = 0.3096, R₀ = 30.0)
merger_rate(z, Λ) = Λ.R₀  # Gpc⁻³ yr⁻¹
redshifts = (; minimum_redshift = 0.05, maximum_redshift = 1.0)

# Build the face-on catalog on its own reference frequency grid.
catalog = ReferenceIntensityCatalog(
    5.0:1.0:200.0,
    IMRPhenomXAS(; minimum_frequency = 5.0, reference_frequency = 50.0),
    (; source_frame_mass_1 = [1.8, 2.3], source_frame_mass_2 = [1.2, 1.8]);
    proposal_log_prob = zeros(2),
    reference_redshift = redshifts.minimum_redshift,
    cosmology = FlatLCDM(Λ₀.H0, Λ₀.Ωm),
)
cbc = CompactBinaryBackground(catalog; merger_rate, redshifts..., num_redshift_nodes = 8)

inspiral = InspiralBackground(
    merger_rate;
    redshifts...,
    minimum_component_mass = 1.0,
    maximum_component_mass = 2.5,
    redshift_quadrature_order = 8,
)

# Simulate one detector-noise realization and round-trip it through HDF5.
network = Network([:H1, :L1, :V1])
observation_time = 1.0
grid = frequency_grid(20, 100, 5)
mock = simulate_cross_correlation(
    Xoshiro(42), spectral_density(cbc, grid, Λ₀), network, grid;
    observation_time,
    simulate_detector_noise = true,
)
measurement = mktempdir() do directory
    path = joinpath(directory, "measurement.h5")
    write(path, mock)
    read(path, CrossCorrelationMeasurement)
end

frequencies = measurement.frequencies
X = measurement.cross_correlation_estimator
backgrounds = (; cbc, inspiral)
spectra = map(bg -> spectral_density(bg, frequencies, Λ₀), backgrounds)

# Exclude bins below 40 Hz for the H1–L1 pair only.
mask = [pair != (:H1, :L1) || f >= 40.0 for pair in detector_pairs(network), f in frequencies]
likelihoods = map(backgrounds) do background
    correlation = CrossCorrelationModel(background, network, frequencies; observation_time, mask)
    likelihood(correlation, X)
end
logL = map(ℒ -> loglikelihood(ℒ, Λ₀), likelihoods)

# Condition the CBC model on Ωm and R₀ and evaluate it at one H0 value.
@model function prior()
    H0 ~ Uniform(40.0, 100.0)
    Ωm ~ Uniform(0.1, 0.5)
    R₀ ~ Uniform(10.0, 80.0)
    return (; H0, Ωm, R₀)
end

tm = gwbackground_turing_model(likelihoods.cbc, prior()) | (; Λ₀.Ωm, Λ₀.R₀)
log_joint = Turing.logjoint(tm, (; Λ₀.H0))
```

## API migration table

The table below maps removed transitional APIs to the current API. External callers (including downstream scripts or notebooks) should update to the new names and signatures:

| Removed API | Current API | Notes |
|:--|:--|:--|
| `ReferenceCatalog` | [`ReferenceIntensityCatalog`](@ref) | Stores face-on intensities on a reference frequency grid. |
| `AbstractBackgroundModel` | [`AbstractBackground`](@ref) | Implement `spectral_density(bg, frequencies, Λ)` for a custom background. |
| `CatalogModel(ref; frequencies, ...)` | [`CompactBinaryBackground`](@ref)`(ref; ...)` | Supply the observed grid when evaluating or binding the background. Replace `UniformWeights(; cache_second_moment = ...)` with `UniformWeights()`. |
| `spectral_density(bg, Λ)` | [`spectral_density`](@ref)`(bg, frequencies, Λ)` | Two-arg `spectral_density(bg, frequencies)` returns a callable `Λ -> ...`. |
| `background_moments(bg, Λ)` | [`background_moments`](@ref)`(bg, frequencies, Λ)` | Two-arg `background_moments(bg, frequencies)` returns a callable `Λ -> ...`. |
| `BackgroundDraw` | [`CrossCorrelationMeasurement`](@ref) | The Julia `cross_correlation_estimator` field corresponds to the HDF5 v2 dataset `pair_spectral_density`. |
| `simulate_background(...)` | [`simulate_cross_correlation`](@ref)`(...)` | Returns a full-grid measurement. |
| `cross_correlation_estimator(X, net, freqs)` | [`network_spectral_density_estimator`](@ref)`(X, net, freqs)` | Combines detector pairs into a single spectrum. |
| `pair_cross_power_std(net, freqs; ...)` | [`cross_correlation_standard_deviation`](@ref)`(net, freqs; ...)` | Returns detector-only standard deviations in `(P, F)` order. |
| `DetectorNoise(net, freqs; ...)` | [`CrossCorrelationModel`](@ref)`(bg, net, freqs; shot_noise = ShotNoise.None(), ...)` | Binds background, network, frequencies, mask, and shot-noise strategy. |
| `DetectorAndShotNoise(net, freqs, sky; ...)` | [`CrossCorrelationModel`](@ref)`(bg, net, freqs; sky, shot_noise = ShotNoise.Full(), ...)` | Pass `ShotNoise.Fixed(Λ₀)` or `ShotNoise.Projected(Λ₀; rank)` directly. |
| `ShotNoise.Fixed(model, Λ₀)` | `ShotNoise.Fixed(Λ₀)` | Model is already bound by `CrossCorrelationModel`. |
| `ShotNoise.Projected(model, Λ₀; rank)` | `ShotNoise.Projected(Λ₀; rank)` | Model is already bound by `CrossCorrelationModel`. |
| `fix_shot_noise(obs, bg, Λ₀)` | `ShotNoise.Fixed(Λ₀)` in `CrossCorrelationModel` | Precompute fixed shot covariance at construction time. |
| `observation_vector(obs, X)` | [`cross_correlation_vector`](@ref)`(correlation, X)` | Extracts counted `(P, F)` entries in pair-major order. |
| `mean_cross_power(obs, m)` | [`expected_cross_correlation`](@ref)`(correlation, Λ)` | Returns the `(P, F)` matrix; `cross_correlation_vector` extracts counted entries. |
| `covariance(obs, m)` / `distribution(obs, m)` | [`covariance`](@ref)`(correlation, Λ)` / [`distribution`](@ref)`(correlation, Λ)` | Parameterized directly by `Λ` rather than `BackgroundMoments`. |
| `gwbackground_turing_model(bg, obs, data, prior)` | `ℒ = likelihood(correlation, X); gwbackground_turing_model(ℒ, prior)` | `likelihood` binds the `(P, F)` matrix `X` once; no explicit `data` site in Turing. |

# Gaussian likelihoods and inference

```@meta
CurrentModule = GWBackground
```

## Physical units and normalization

- `frequencies` are in Hz. Each frequency band is uniformly spaced; [`frequencies`](@ref)`(x)` returns the flat `Vector{Float64}` of bin centers in band order for an estimator or a measurement.
- A [`CrossCorrelationEstimator`](@ref) fixes the [`Network`](@ref), one or more uniform frequency bands (stored in `bands`) and the segmentation: `num_segments` segments of `segment_duration` seconds. Its derived field `observation_time` is the long-run exposure `num_segments * segment_duration * (1 - overlap)` in seconds; there is no independent time override.
- Observation times, segment durations and Hubble constants may be plain numbers in seconds and km/s/Mpc, or [DynamicQuantities](https://github.com/JuliaPhysics/DynamicQuantities.jl) quantities such as `1u"yr"`. Quantities are converted where they enter and wrong dimensions throw a `DimensionError`; results are always plain numbers. For quantities in `Λ`, only `H₀` is converted.
- `observer_merger_rate` from [`BackgroundMoments`](@ref) is the observer-frame merger rate in Hz ($\mathrm{s}^{-1}$), integrated over the redshift window of the algorithm.

A [`CrossCorrelationMeasurement`](@ref) stores the segment-averaged pair statistic $X_{ab}(f)$ in Hz$^{-1}$. Where the overlap reduction function is nonzero, it relates to the draft's overlap-normalized estimator by

```math
X_{ab}(f) = \Gamma_{ab}(f)\,\bar{C}^{\mathrm{draft}}_{ab}(f),\qquad \Gamma_{ab}(f)\ne 0.
```

At fixed hyperparameters $\Lambda$, the mean across realizations is

```math
\mathbb{E}[X_{ab}(f)\mid\Lambda] = \Gamma_{ab}(f)\,S_h(f \mid \Lambda),
```

where $S_h(f \mid \Lambda)$ is the one-sided strain spectral density that [`BackgroundSpectrum`](@ref) predicts. The normalized sky measure $d\Omega/(4\pi)$ gives `NORMALIZED_ORF_SCALE` = $5/2$, equivalent to a prefactor of $5/(8\pi)$ with $d\Omega$.

At an overlap zero, $X_{ab}(f)$ is still defined and can fluctuate around its zero mean. Dividing by $\Gamma_{ab}(f)$ would be undefined there. The likelihood works directly with $X$ and its covariance, so these bins remain eligible for analysis.

## One background and estimator for simulation and inference

The same [`CrossCorrelationEstimator`](@ref) drives the simulation ([`simulate`](@ref)) and binds a predicted background with [`distribution`](@ref), so simulated data and the fitted model share one observing configuration:

```julia
estimator = CrossCorrelationEstimator(
    Network([:L1, :H1]), 20.0:1.0:512.0;
    num_segments = 100, segment_duration = 4.0,
)

background = CBCBackground(merger_rate, algorithm; cosmology, distance_ratio)
measurement = simulate(rng, estimator, background, generator, Λ; detector_noise = true)
family = distribution(estimator, background; shot_noise = ShotNoise.Full())
ℒ = likelihood(family, measurement)
loglikelihood(ℒ, Λ)
```

For a `MonteCarlo` algorithm, simulation draws fresh sources from the catalog proposal.
For `ImportanceSampling` and `InspiralApproximation`, also pass `intrinsic` to
`CBCBackground` to draw from `intrinsic(Λ)`. The algorithm supplies the redshift bounds.
A custom cosmology such as `Λ -> FlatLCDM(100 * Λ.h, Λ.Ωₘ)` applies to event counts,
redshifts and luminosity distances. The rate function receives the original `Λ` and the
resolved cosmology, so delayed rates use it too. The distance ratio receives the original `Λ`.

Use the same waveform generator that built the catalog. Only the inclination model can
be checked. For bias studies, pass different backgrounds to `simulate` and `distribution`,
or supply a custom population with `simulate(rng, estimator, pop, generator; distance_ratio)`.
There, `distance_ratio(z)` takes only the redshift.

A draw from a simulation and a draw from a family are different objects:

- [`simulate`](@ref) returns a full [`CrossCorrelationMeasurement`](@ref): its own bands and pair labels, the `(P, F)` estimator matrix over every pair and frequency, and one Poisson count per estimator segment. Every call with a fresh RNG state is a new independent realization.
- `family(Λ)` is the multivariate Gaussian law of the length-`N` **counted vector** (pair-major counted entries, see below) at hyperparameters `Λ`, so `rand(rng, family(Λ))` returns a vector, not a measurement. The family always includes detector variance, even when it fits a noise-free injection.

[`likelihood`](@ref)`(family, measurement)` checks that the measurement carries exactly the estimator's pair labels and bands and binds its matrix; `likelihood(family, X)` binds a `(P, F)` matrix directly. Segment counts are metadata and do not enter the likelihood. The matrix form cannot check detector identities or bands, so external matrices must already follow the estimator's [`detector_pairs`](@ref) order and band layout; prefer a labeled measurement.

For analyses specified by a total observing time only, use one effective segment, for example `num_segments = 1, segment_duration = 1u"yr"` (`u"..."` from DynamicQuantities) for one Julian year.

## Single and multiband analyses

A single uniform grid, given as a range or a uniform vector, is one band, and everything above works unchanged. To analyze several bands, build one estimator per band and compose them:

```julia
low  = CrossCorrelationEstimator(network, 5.0:1.0:200.0; num_segments, segment_duration)
high = CrossCorrelationEstimator(network, 203.0:5.0:1023.0; num_segments, segment_duration)
e = vcat(low, high)
m = simulate(rng, e, background, generator, Λ; detector_noise = true)
family = distribution(e, background; shot_noise = ShotNoise.Full())
ℒ = likelihood(family, m)
```

- Composition requires matching ordered detector names, geometry, noise curves and segmentation. Bands keep argument order, may leave gaps, and must not overlap (an upper edge at or below the next lower edge, up to roundoff). Only estimators compose; measurements do not.
- One CBC realization draws counts, event rows and arrival times once and evaluates every band for each event, so the bands share sources and detector noise. Every band needs a whole number of segment Fourier modes per bin and uses its own mode count and noise scale.
- The family is one joint Gaussian over all bands, with pair-major order over the flat centers. Detector variance uses each band's own bin width, and the cross-band blocks of the shot covariance use the same connected Stokes kernel as the within-band blocks. Observation bands do not shrink the reference-frame coverage or the Gram matrix cost of the catalog.
- Bands do not carry their own likelihood: there is no independent-band likelihood. Fit the joint family.

## Measurements keep pair labels and bands

A [`CrossCorrelationMeasurement`](@ref) stores `bands` (a tuple of ranges), `pairs` (the `(Symbol, Symbol)` labels of its rows), the `(P, F)` matrix `X` and `segment_counts`. `CrossCorrelationMeasurement(estimator, X, counts)` copies the estimator's bands and canonical pair labels and checks the matrix size. [`detector_pairs`](@ref)`(measurement)` returns the labels.

[`select_network`](@ref)`(measurement, network)` returns an independent copy restricted to the pairs of `network`, in the order of `detector_pairs(network)`; it throws `ArgumentError` for a missing pair. A combined-network simulation therefore serves every subnetwork with the same realization, and common detectors share their noise:

```julia
network = Network([:E1, :E2, :E3, :C1, :C2])
e = CrossCorrelationEstimator(network, grid; num_segments, segment_duration)
m = simulate(rng, e, background, generator, Λ; detector_noise = true)
et = network[[:E1, :E2, :E3]]
et_data = select_network(m, et)        # the ET rows of the same draw
```

[`likelihood`](@ref)`(family, measurement)` binds a measurement only when its pair labels and bands match the family and throws `ArgumentError` otherwise. `likelihood(family, X)` still binds an unlabeled matrix without checks.

With a Makie backend loaded, [`measurementplot`](@ref)`(measurement, estimator)` plots every pair with its detector-noise error bars, in units of that standard deviation with `standardized = true`.

## Simulating CBC observations

[`simulate`](@ref)`(rng, estimator, pop, generator; distance_ratio, detector_noise, outside)` is the population overload. It takes a `GWDistributions.Population` with a `redshift` law, sky angles and the waveform parameters and adds the gravitational-wave luminosity distance of each drawn redshift. Its `intrinsic` part is a `Population(; ...)` of the source laws the waveform needs. Its staged form passes only plain data between stages, so each stage can be cached:

```julia
using Distributions: Uniform
using GWDistributions: Population, UniformCosine, extrinsic, observer_merger_rate

orientations = Population(; inclination = UniformCosine())
pop = merge(merge(intrinsic, orientations), extrinsic(redshifts))

T = 2048.0                                     # seconds
estimator = CrossCorrelationEstimator(network, 2.0:1.0:200.0;
    num_segments = 15_409, segment_duration = T)
estimator.observation_time == 15_409 * 2048  # seconds, about one year

rate = observer_merger_rate(pop[:redshift])       # observer-frame Hz
counts = draw_num_events_per_segment(rng, estimator.observation_time, rate, T)
timed = :arrival_time in keys(pop) ? pop :
    merge(pop, Population(; arrival_time = Uniform(-T / 2, T / 2)))
events = with_luminosity_distance(rand(rng, timed, sum(counts)), pop[:redshift]; distance_ratio)
segments = split_events_into_segments(events, counts)
measurement = project_background(rng, estimator, segments, generator;
    detector_noise = true, outside = :zero)
```

- The 2–200 Hz grid extends below the noise tables for C1 and C2. With `outside = :zero`, those detectors contribute signal but no noise in uncovered bins. A bin counts as covered only if the table reaches both of its edges. The default `outside = :error` rejects uncovered bins.
- The observation time must be a whole number of segments: one Julian year (`1u"yr"`) is not a multiple of 2048 s, so use `15_409 * 2048` or set `num_segments` directly.
- Segments are contiguous from the estimator's `start_time`, a GPS time that defaults to zero. It sets the detector orientation at each arrival. With uniformly distributed right ascensions the choice does not change the statistics, but it matters for sources at fixed sky positions. The rotation of the Earth during one signal is neglected.
- Counts are drawn once over the whole exposure and exactly `sum(counts)` events are sampled, so no pool size is guessed. A population with its own `arrival_time` law (seconds from the segment center) is used unchanged; otherwise the direct call adds the uniform law above.
- Cache `counts`, the flat `events` and `T` together (for example with JLD2). `split_events_into_segments(events, counts)` rebuilds the per-segment views without copying, and [`project_background`](@ref) derives the counts from their lengths.
- Projection replays exactly from the same RNG state at its entry: keep a copy (`copy(rng)`) or a seed to redraw the same detector noise with other settings. Quiet projection draws no random numbers. Results do not depend on the thread count beyond summation roundoff, and peak projection memory is bounded by the thread count rather than the number of segments.
- Events are shared across bands of a composed estimator. Projecting the same `segments` onto separate networks shares events but not detector noise; to obtain identical noisy pairs, project once onto the union network and take subnetworks with [`select_network`](@ref).
- For a fixed number of events (for example in importance-sampling studies) call `rand(rng, pop, n)` directly; its events carry no distance, so pass them through [`with_luminosity_distance`](@ref)`(events, pop[:redshift])` before projecting. `QuasiMonteCarlo.sample(n, pop, alg)` remains available for importance sampling with its sample-count restrictions (`SobolSample` needs a power of two), but does not simulate physical observations, whose totals are Poisson.
- The sampling sequence changed with this API: regenerate any cached event draws or measurements produced with the removed event pools.

## Shot-noise budget and amplitude weights

[`shot_noise_components`](@ref)`(estimator, background, Λ; mask = nothing)` returns `(; count, intensity, linear, circular)`, the physical split of the `ShotNoise.Full()` shot covariance on the same counted entries. It is computed on demand and adds nothing to regular families. [`amplitude_weights`](@ref)`(family, Λ)` (or `amplitude_weights(μ, Σ)` for a mean and covariance already in hand) returns the minimum-variance weights for an overall amplitude for every shot-noise strategy, which `dot(w, x)` applies to a counted data vector.

## Migration from the single-grid layout

- `estimator.frequencies` and `measurement.frequencies` are gone. Use [`frequencies`](@ref)`(x)`; the stored fields are `bands` (and `pairs` for measurements). `CrossCorrelationMeasurement(frequencies, X, counts)` is replaced by `CrossCorrelationMeasurement(estimator, X, counts)`.
- A measurement no longer binds to a family on the same grid by frequency equality alone. Pair labels and bands must match, and a mismatch is an `ArgumentError` rather than a `DimensionMismatch`.
- Measurement files are plain JLD2 objects: `JLD2.save_object(path, measurement)` and `JLD2.load_object(path)`. The HDF5 reader and writer (and `BACKGROUND_FORMAT_VERSION`) are gone, so Python `astrogwb` files are no longer read. JLD2 stores the struct as is, so regenerate observations from their source configuration after a field change, and invalidate any cache keyed on old files or on the old measurement fields.

## Backgrounds and predictions

A [`CBCBackground`](@ref) pairs a merger rate with a prediction algorithm and the population and propagation assumptions. Reuse it across frequency grids and estimators. [`BackgroundSpectrum`](@ref) prepares the calculation for one grid and returns a function of `Λ`.

```julia
using GWDistributions: MadauDickinson, OrderedUniformSourceMassPair, Population

merger_rate(Λ, cosmology) = MadauDickinson(; Λ.R₀, Λ.γ, Λ.κ, Λ.zₚ)
algorithm = MonteCarlo(catalog;
    minimum_redshift = 0.1, maximum_redshift = 2.0, num_redshift_nodes = 16)

background = CBCBackground(merger_rate, algorithm)
S_h = BackgroundSpectrum(background, frequencies)   # prepare once
S_h(Λ)                                                          # evaluate for many Λ
```

[`BackgroundMoments`](@ref) takes the same arguments. Its evaluations return `(; strain_psd, intensity_second_moment_rate, observer_merger_rate)`, adding the intensity second moment and the total merger rate. Both are read-only, so threads and chains can share one.

| Algorithm | Intrinsic population at `Λ` | Spectrum | Moments |
|:--|:--|:--|:--|
| [`MonteCarlo`](@ref) | The catalog proposal. `intrinsic` must be omitted. | Yes | Yes |
| [`ImportanceSampling`](@ref) | `intrinsic(Λ)`, with the same columns as the proposal. | Yes | Yes |
| [`InspiralApproximation`](@ref) | `intrinsic(Λ)`, with an `OrderedUniformSourceMassPair` for the masses. | Yes | No |

To infer intrinsic parameters, pass a function from `Λ` to the target population. The catalog scores its original draws under both laws:

```julia
target(Λ) = Population(OrderedUniformSourceMassPair(; low = Λ.low, high = Λ.high))
background = CBCBackground(merger_rate, ImportanceSampling(catalog; window...); intrinsic = target)
moments = BackgroundMoments(background, frequencies)
moments(Λ).strain_psd
```

The target must stay inside the support of the proposal: draws outside the target get zero weight, but regions the proposal never drew cannot be recovered. The likelihood diagnostic `importance_relative_ess` measures how well the catalog covers the target.

The merger rate is a function of `Λ` and the background's cosmology at `Λ` that returns a `GWDistributions.AbstractRateDensity`. Most rates ignore the cosmology. A delayed rate needs it for its lookback times:

```julia
delay = PowerLawDelay(-1, 0.02, 13)  # Gyr
delayed_rate(Λ, cosmology) = DelayConvolvedRate(merger_rate(Λ, cosmology), delay, cosmology)
```

A custom rate holds its parameters and returns a plain number in Gpc⁻³ yr⁻¹:

```julia
struct ConstantRate{T <: Real} <: GWDistributions.AbstractRateDensity
    R₀::T
end
GWDistributions.rate_density(rate::ConstantRate, z::Real) = rate.R₀

background = CBCBackground((Λ, _) -> ConstantRate(Λ.R₀), algorithm)
```

To compute a CBC background another way, subtype [`AbstractCBCAlgorithm`](@ref) and add a [`BackgroundSpectrum`](@ref) method for `CBCBackground{<:MyAlgorithm}`.

For a background without a merger rate, define a type and one [`BackgroundSpectrum`](@ref) method. The estimator supplies the frequency grid during inference.

```julia
struct PowerLawBackground
    pivot::Float64
end

function GWBackground.BackgroundSpectrum(bg::PowerLawBackground, frequencies)
    x = frequencies ./ bg.pivot
    return BackgroundSpectrum(Λ -> Λ.A .* x .^ Λ.α)
end

background = PowerLawBackground(25.0)
S_h = BackgroundSpectrum(background, frequencies)
family = distribution(estimator, background)
```

To support `ShotNoise.Full()` and `ShotNoise.Fixed`, also implement [`BackgroundMoments`](@ref)`(background, frequencies)` and [`inclination`](@ref)`(background)`.

For modified gravitational-wave propagation, pass `distance_ratio`, a function of redshift and `Λ` that returns the ratio of the gravitational-wave to the electromagnetic luminosity distance. [`CBCBackground`](@ref) takes it:

```julia
modified_propagation(z, Λ) = Λ.Ξ₀ + (1 - Λ.Ξ₀) / (1 + z)^Λ.n
background = CBCBackground(rate, algorithm; distance_ratio = modified_propagation)
S_h = BackgroundSpectrum(background, frequencies)
```

The default is one, as in general relativity, whatever parameters `Λ` holds. The population overload of [`simulate`](@ref) and [`with_luminosity_distance`](@ref) have no `Λ` and take a function of redshift only, such as `z -> modified_propagation(z, Λ)`.

A family from [`distribution`](@ref) is also a function of `Λ`. `family(Λ)` is a multivariate normal, so `mean`, `cov`, `var`, `logpdf` and `rand` from Distributions.jl apply to it, in pair-major counted order. [`expected_cross_correlation`](@ref)`(family, Λ)` gives the mean as a `P × F` matrix instead, including the entries that are not counted. The matrix type of `cov` depends on the shot-noise strategy; use `Matrix(cov(family(Λ)))` for a plain one.

## Windows and overlapping segments

Segments are rectangular and contiguous by default. Pass an `AbstractWaveforms` window and the fraction of a segment shared with the next one to change that:

```julia
using AbstractWaveforms: HannWindow

e = CrossCorrelationEstimator(network, 5.0:1.0:200.0;
    num_segments = 328_725, segment_duration = 192.0, window = HannWindow(), overlap = 0.5)
```

Positive overlap requires at least two segments. The long-run exposure is `num_segments * segment_duration * (1 - overlap)`. The elapsed span is longer by `overlap * segment_duration`. The model neglects the ends of the run, so use many segments when they overlap. The detector-noise variance and the shot covariance account for the window and overlap; see [Windowed segments](noise-models.md#Windowed-segments). [`simulate`](@ref) and [`project_background`](@ref) place whole signals in independent segments, so they accept only the default.

## Detector noise in a bin

The data in a bin are the average over its Fourier modes, with weights ``w = (f/f_c)^{-\alpha}``. The keyword `spectral_index` of the estimator sets ``\alpha``. The default 0 is a plain average; with ``\alpha = -7/3`` the average of an inspiral spectrum is its value at the bin center ``f_c``, where the model is evaluated. The detector-noise variance is an average too:

```math
\sigma_{ab}^2 = \left(\frac{5}{2}\right)^2 \frac{\langle w^2 S_a S_b \rangle_{\mathrm{bin}}}{2 T \Delta f}.
```

[`pair_correlation_uncertainty`](@ref), [`spectrum_uncertainty`](@ref)`(estimator)`, [`snr`](@ref), [`distribution`](@ref) and the simulator all use this average, integrated between the points of the noise curves. A line much narrower than the bin therefore raises the uncertainty of its bin by the power it holds, wherever in the bin it lies, and needs no mask. A bin that a noise curve does not fully cover has infinite uncertainty and is not counted. [`effective_psd`](@ref)`(network, f)` is still the noise at the frequencies `f` themselves.

## Pair-major counted mask ordering

[`distribution`](@ref)`(estimator, background; mask = nothing, shot_noise = ShotNoise.None())` prepares the family once from the estimator's network, grid and exposure, an optional `mask` and a `shot_noise` strategy:

- `mask` may be `nothing`, a `Bool` vector of length `F`, or a `Bool` matrix of size `(P, F)` in [`detector_pairs`](@ref) order.
- Counted entries are those kept by `mask` that also have finite detector noise. The noise in each counted bin must be positive.
- [`analysis_mask`](@ref)`(family)` returns the resulting `(P, F)` `BitMatrix`.
- [`cross_correlation_vector`](@ref)`(family, X)` flattens a `(P, F)` matrix `X` into a length-`N` vector in **pair-major order** (pair outermost, frequency innermost) over the counted entries.

## Shot-noise variants and likelihoods

The default `ShotNoise.None()` uses detector noise alone. `ShotNoise.Full()` is the reference for proposal-dependent shot covariance. `ShotNoise.Fixed(Λ₀)` and `ShotNoise.Projected(Λ₀; rank = 40)` approximate it. `ShotNoise.Segmented()` accounts for finite observation edges, while `ShotNoise.Segmented(lags = :zero)` keeps only same-segment crossings. All four require a background with [`BackgroundMoments`](@ref) and [`inclination`](@ref). The projected and segmented variants require [`MonteCarlo`](@ref). Uneven time weighting also requires `MonteCarlo` for `Full` and `Fixed`, even for a Hann taper with zero overlap. `Segmented` accepts only contiguous rectangular segments.

Bind a measurement or a `(P, F)` cross-correlation matrix `X` to `family` with [`likelihood`](@ref)`(family, measurement)` or `likelihood(family, X)`, and score proposals with `loglikelihood(ℒ, Λ)`. See [Noise models and shot-noise variants](noise-models.md) for the mathematical details and automatic QR compression.

For predictive workflows or diagnostics, sample a length-`N` counted vector from `family(Λ)`, or draw a full measurement with [`simulate`](@ref) on the same estimator.

## Turing inference and site behavior

[`gwbackground_turing_model`](@ref)`(ℒ, prior_model)` constructs a Turing `@model` from a bound likelihood `ℒ` and a `prior_model` returning a hyperparameter `NamedTuple` `Λ`. It needs `Turing`, or only `DynamicPPL` to build and evaluate models without sampling:

- The normalized log likelihood is accumulated directly via `DynamicPPL.@addlogprob!`; there is **no** explicit `data ~ ...` observed site. Use `family(Λ)` for counted-vector draws or [`simulate`](@ref) for full measurements in posterior predictive workflows.
- With [`MonteCarlo`](@ref) and [`ImportanceSampling`](@ref), evaluations record the derived sites `observer_merger_rate` (observer-frame Hz) and `importance_relative_ess`.
- Pin nuisance parameters with standard Turing conditioning (`tm | (; R₀ = 30.0)`).

## End-to-end workflow

This example compares likelihood scores for a small waveform catalog and an analytic inspiral background at fixed hyperparameters. It is executed during the documentation build, and saves and reloads a mock measurement on a uniform grid with JLD2. For an existing measurement, load it with `JLD2.load_object(path)` and build a [`CrossCorrelationEstimator`](@ref) with the detector network and segmentation used to obtain it; the measurement records its pair labels and bands but not the full network or segment duration. Check labels with [`detector_pairs`](@ref)`(measurement)`.

```@example workflow
using Hubble: FlatLCDM
using Distributions: Uniform
using PhenomWaveforms: IMRPhenomXAS
using GWBackground
using GWDistributions:
    AbstractRateDensity,
    GWDistributions,
    OrderedUniformSourceMassPair,
    Population,
    JULIAN_YEAR_SEC
using JLD2
using Random: Xoshiro
using Turing

Λ₀ = (; H₀ = 67.66, Ωₘ = 0.3096, R₀ = 30.0)
struct ConstantRate{T <: Real} <: AbstractRateDensity
    R₀::T  # Gpc⁻³ yr⁻¹
end
GWDistributions.rate_density(rate::ConstantRate, z::Real) = rate.R₀
merger_rate(Λ, cosmology) = ConstantRate(Λ.R₀)
masses = Population(OrderedUniformSourceMassPair(; low = 1.0, high = 2.5))
redshifts = (; minimum_redshift = 0.05, maximum_redshift = 1.0)

# Build the face-on catalog on its own reference frequency grid.
catalog = ReferenceIntensityCatalog(
    5.0:1.0:200.0,
    IMRPhenomXAS(; fmin = 5.0, fref = 50.0),
    (; source_frame_mass_1 = [1.8, 2.3], source_frame_mass_2 = [1.2, 1.8]);
    proposal = masses,
    reference_redshift = redshifts.minimum_redshift,
    cosmology = FlatLCDM(Λ₀.H₀, Λ₀.Ωₘ),
)

models = (;
    cbc = CBCBackground(merger_rate, MonteCarlo(catalog; redshifts..., num_redshift_nodes = 8)),
    inspiral = CBCBackground(
        merger_rate, InspiralApproximation(; redshifts..., num_redshift_nodes = 8);
        intrinsic = Λ -> masses,
    ),
)

# One year of observation analysed as one effective segment.
network = Network([:H1, :L1, :V1])
grid = range(20, 100; length = 5)
estimator = CrossCorrelationEstimator(
    network, grid; num_segments = 1, segment_duration = JULIAN_YEAR_SEC
)

# Simulate one detector-noise realization and round-trip it through JLD2.
family₀ = distribution(estimator, models.cbc)
μ = expected_cross_correlation(family₀, Λ₀)
X = μ .+ pair_correlation_uncertainty(estimator) .* randn(Xoshiro(42), size(μ))
# No events are drawn, so every segment count is zero.
mock = CrossCorrelationMeasurement(estimator, X, zeros(Int, estimator.num_segments))
measurement = mktempdir() do directory
    path = joinpath(directory, "measurement.jld2")
    JLD2.save_object(path, mock)
    JLD2.load_object(path)
end

# Exclude bins below 40 Hz for the H1–L1 pair only.
mask = [pair != (:H1, :L1) || f >= 40.0 for pair in detector_pairs(network), f in grid]
likelihoods = map(models) do background
    family = distribution(estimator, background; mask)
    likelihood(family, measurement)
end
logL = map(ℒ -> loglikelihood(ℒ, Λ₀), likelihoods)

# Condition the CBC model on Ωₘ and R₀ and evaluate it at one H₀ value.
@model function prior()
    H₀ ~ Uniform(40.0, 100.0)
    Ωₘ ~ Uniform(0.1, 0.5)
    R₀ ~ Uniform(10.0, 80.0)
    return (; H₀, Ωₘ, R₀)
end

tm = gwbackground_turing_model(likelihoods.cbc, prior()) | (; Λ₀.Ωₘ, Λ₀.R₀)
log_joint = Turing.logjoint(tm, (; Λ₀.H₀))
(; logL, log_joint)
```

## API migration table

The table below maps removed transitional APIs to the current API. External callers (including downstream scripts or notebooks) should update to the new names and signatures:

| Removed API | Current API | Notes |
|:--|:--|:--|
| `ReferenceCatalog` | [`ReferenceIntensityCatalog`](@ref) | Stores face-on intensities on a reference frequency grid. |
| `AbstractBackgroundModel`, `AbstractBackground` | A background type with a [`BackgroundSpectrum`](@ref)`(bg::MyBackground, frequencies)` method | The method returns `BackgroundSpectrum(Λ -> spectrum)`. |
| `init(CBCBackgroundSpectrumProblem(rate, frequencies; ...), algorithm)`, `init(CBCBackgroundMomentsProblem(...), algorithm)` | [`BackgroundSpectrum`](@ref)`(CBCBackground(rate, algorithm; ...), frequencies)`, [`BackgroundMoments`](@ref)`(...)` | `solve(problem, algorithm; Λ)` is the same followed by `(Λ)`. Moments evaluate to a named tuple with the same fields. `solve` for cosmologies comes from Hubble.jl. |
| `CatalogModel(ref; ...)`, `CompactBinaryBackground(ref; merger_rate, cosmology, weighting = UniformWeights(), window...)` | [`MonteCarlo`](@ref)`(ref; window...)` | The rate law and cosmology go in [`CBCBackground`](@ref). |
| `CompactBinaryBackground(ref; weighting = Reweighting(log_prob), ...)` | [`ImportanceSampling`](@ref)`(ref; window...)` with `intrinsic = Λ -> Population(; ...)` | The densities come from the target population and `ref.proposal`. |
| `InspiralBackground(rate; minimum_component_mass, maximum_component_mass, redshift_quadrature_order, ...)` | [`InspiralApproximation`](@ref)`(; ..., num_redshift_nodes)` with `intrinsic = Λ -> Population(OrderedUniformSourceMassPair(; low, high))` | The mass bounds may depend on `Λ`. |
| `ReferenceIntensityCatalog(...; proposal_log_prob)` | [`ReferenceIntensityCatalog`](@ref)`(...; proposal)` | Pass the `Population` the draws came from. Regenerate stored catalogs from their draws. |
| `merger_rate(z, Λ)` functions, or an `AbstractRateDensity` in `CBCBackground` | `(Λ, cosmology) -> rate`, where `rate` is a `GWDistributions.AbstractRateDensity` | Rates hold their parameters: `MadauDickinson(; Λ.R₀, Λ.γ, Λ.κ, Λ.zₚ)`. |
| `distance_ratio(z, Λ)` in the population overload of `simulate` and in `with_luminosity_distance` | `distance_ratio(z)` | [`CBCBackground`](@ref) still takes `distance_ratio(z, Λ)`. |
| `spectral_density(bg, frequencies, Λ)` | [`BackgroundSpectrum`](@ref)`(bg, frequencies)(Λ)` | Without `(Λ)`, it replaces the two-argument form. |
| `background_moments(bg, frequencies, Λ)`, `intensity_second_moment(bg, frequencies, Λ)`, `total_merger_rate(bg, Λ)` | [`BackgroundMoments`](@ref)`(bg, frequencies)(Λ)` | Fields `strain_psd`, `intensity_second_moment_rate` and `observer_merger_rate`. `observer_merger_rate` of a distribution comes from GWDistributions. |
| `importance_relative_ess(bg, Λ)` | The Turing site `importance_relative_ess`, or [`relative_ess`](@ref)`(log_weights)` | |
| `BackgroundDraw` | [`CrossCorrelationMeasurement`](@ref) | Store it with `JLD2.save_object`; the Julia `X` field replaces `pair_spectral_density`. |
| `simulate_background(...)` | [`simulate`](@ref)`(rng, estimator, pop, generator; detector_noise)` | Each call is a full-grid measurement. |
| `isotropic_overlap_reduction_function`, `overlap_reduction_function`, `pairwise_overlap_reduction_function`, `stokes_overlap_reduction_functions(net, freqs)` | [`orf`](@ref)`(det1, det2, freqs)`, `orf(detectors, freqs)`, `orf(`[`Stokes`](@ref)`(), net, freqs)` | One function, selected by its arguments. |
| `gaussian_bin_scale(; effective_psd, frequencies, observation_time)`, `network_cross_power_std`, `cross_correlation_standard_deviation` | [`spectrum_uncertainty`](@ref)`(Sₑ, freqs; observation_time)`, `pair_correlation_uncertainty(S₁, S₂, freqs; observation_time)`, `pair_correlation_uncertainty(net, freqs; observation_time)`, `pair_correlation_uncertainty(estimator)` | Observation times are in seconds, not Julian years. |
| `spectral_snr`, `spectral_snr_squared`, `per_bin_snr_squared` | [`snr`](@ref)`(Sₕ, estimator)` or `snr(Sₕ, σ)` | See the next row. |
| `snr(Sₕ, Sₑ, T, Δf)`, `snr²`, `inner_product`, `snr²_per_bin` | [`snr`](@ref)`(Sₕ, estimator)`, its square, `dot(a ./ σ, b ./ σ)`, `abs2.(Sₕ ./ σ)` | `σ` is [`spectrum_uncertainty`](@ref)`(estimator)`, or `spectrum_uncertainty(Sₑ, f; observation_time)`. |
| `frequency_grid(low, high, n)`, `LinearSpacing`, `bin_widths` | `range(low, high; length = n)` | [`frequency_bin_width`](@ref) gives the spacing. |
| `amplitude_estimate(w, x)`, `amplitude_variance(w, Σ)` | `dot(w, x)`, `dot(w, Σ, w)` | From LinearAlgebra. |
| `covariance(family, Λ)`, `covariance(family)`, `expected_cross_correlation(family)` | `cov(family(Λ))`, `Λ -> cov(family(Λ))`, `Λ -> expected_cross_correlation(family, Λ)` | `cov` comes from Distributions. |
| `select_network(network, names)` | `network[names]` | `names` is a vector of `Symbol`s. [`select_network`](@ref)`(measurement, network)` is unchanged. |
| `DEFAULT_Z_GRID` | None | It was unused. |
| Exported constants, `phinney_kernel`, `uniform_cumulative_mass_moment`, `uniform_prior_mass_moments` | The same names, qualified, such as `GWBackground.SPEED_OF_LIGHT` | Public but not exported. |
| `simulate_cbc_background_data(...)` | [`simulate`](@ref)`(...)` | Same arguments. |
| `measurement.cross_correlation_estimator` | `measurement.X` | Regenerate saved measurements. |
| `supports_tidal_parameters(generator)` | `AbstractWaveforms.supports_tides(generator)` | |
| `cross_correlation_estimator(X, net, freqs)` | [`network_spectral_density_estimator`](@ref)`(X, net, freqs)` | Combines detector pairs into a single spectrum. |
| `pair_cross_power_std(net, freqs; ...)` | [`pair_correlation_uncertainty`](@ref)`(net, freqs; ...)` | Returns detector-only standard deviations in `(P, F)` order. |
| `DetectorNoise(net, freqs; ...)` | [`distribution`](@ref)`(estimator, background; shot_noise = ShotNoise.None(), ...)` | `estimator = CrossCorrelationEstimator(net, freqs; num_segments, segment_duration)` supplies network, grid and exposure; the family binds prediction, mask, and shot-noise strategy. |
| `DetectorAndShotNoise(net, freqs, sky; ...)` | [`distribution`](@ref)`(estimator, background; shot_noise = ShotNoise.Full(), ...)` | Pass `ShotNoise.Fixed(Λ₀)` or `ShotNoise.Projected(Λ₀; rank)` directly. |
| `ShotNoise.Fixed(model, Λ₀)` | `ShotNoise.Fixed(Λ₀)` | The prediction is already bound by `distribution`. |
| `ShotNoise.Projected(model, Λ₀; rank)` | `ShotNoise.Projected(Λ₀; rank)` | The prediction is already bound by `distribution`. |
| `fix_shot_noise(obs, bg, Λ₀)` | `ShotNoise.Fixed(Λ₀)` in `distribution` | Precompute fixed shot covariance when preparing the family. |
| `observation_vector(obs, X)` | [`cross_correlation_vector`](@ref)`(family, X)` | Extracts counted `(P, F)` entries in pair-major order. |
| `mean_cross_power(obs, m)` | [`expected_cross_correlation`](@ref)`(family, Λ)` | Returns the `(P, F)` matrix; `cross_correlation_vector` extracts counted entries. |
| `covariance(obs, m)` / `distribution(obs, m)` | `cov(family(Λ))` / `family(Λ)` | Parameterized directly by `Λ` rather than `BackgroundMoments`; `family(Λ)` is the Gaussian law of the counted vector. |
| `CrossCorrelationModel(bg, net, freqs; observation_time, ...)` | [`distribution`](@ref)`(`[`CrossCorrelationEstimator`](@ref)`(net, freqs; num_segments, segment_duration), background; ...)` | Exposure comes from the estimator's segmentation. For a total-time-only analysis use one effective segment of that duration. |
| `distribution(correlation, Λ)` | `family(Λ)` | Call the family returned by `distribution(estimator, background; ...)`. |
| `simulate_cross_correlation(rng, ...; simulate_detector_noise)` | [`simulate`](@ref)`(rng, estimator, pop, generator; detector_noise)` | Draw events from the population. |
| `draw_event_pool(sampler, intrinsic, redshifts, n)` | `rand(rng, pop, n)` or `QuasiMonteCarlo.sample(n, pop, alg)`, with `pop = merge(intrinsic, extrinsic(redshifts))`, then [`with_luminosity_distance`](@ref)`(events, redshifts)` | The draws themselves carry no `luminosity_distance`. Observer rate: `observer_merger_rate(pop[:redshift])`. Simulations no longer take a pool; regenerate cached pools and draws. |
| `rand(rng, simulation(estimator, CBCBackgroundInjection(sources, generator; observer_rate_hz)))` | [`simulate`](@ref), or [`draw_num_events_per_segment`](@ref), [`split_events_into_segments`](@ref) and [`project_background`](@ref) | See [Simulating CBC observations](@ref). |
| `project_background(sources, generator, network, frequencies; observation_time)` (incoherent) | [`project_background`](@ref)`(rng, estimator, segments, generator; ...)` | Segment the events first; returns a measurement with both incoherent and coherent power. |
| `gwbackground_turing_model(bg, obs, data, prior)` | `ℒ = likelihood(family, measurement); gwbackground_turing_model(ℒ, prior)` | `likelihood` binds a measurement or `(P, F)` matrix `X` once; no explicit `data` site in Turing. |
| `GWPopulations.Population`, `colnames`, `extrinsic`, `unit_transform` | The same names in `GWDistributions` | `rand(rng, pop, n)` and `QuasiMonteCarlo.sample` return a `StructVector` of events, not a `NamedTuple` of columns. Use `length(events)` for the count and `StructArrays.components(events)` for the columns. |
| `coba(mass)` | `Population(; ...)` | Name the source laws directly, such as `UniformAlignedSpin`, `UniformTidal` and `UniformCosine`. |
| `with_luminosity_distance(events, pop)` | [`with_luminosity_distance`](@ref)`(events, pop[:redshift])` | [`simulate`](@ref) adds distances itself; see [Simulating CBC observations](@ref) for the staged form. |
| `split_events_into_segments(columns, counts)` | [`split_events_into_segments`](@ref)`(events, counts)` | Takes a vector of events and returns views of it. |
| `propagation_distance_ratio(redshift, Λ)`, and `Ξ₀` and `Ξₙ` in `Λ` or `ReferenceIntensityCatalog(...)` | `distance_ratio = (z, Λ) -> ...` in [`CBCBackground`](@ref), or `z -> ...` in the population overload of [`simulate`](@ref) | Without it, predictions and simulations use general relativity even if `Λ` holds propagation parameters. The catalog's reference distance is the electromagnetic one. |
| `IsotropicDeclination()` | The `declination` entry of `extrinsic` | |
| `read_population_file` | None | Read catalog files with HDF5 or CSV directly. |
| `σ(Sₑ, freqs; observation_time)` | [`spectrum_uncertainty`](@ref)`(Sₑ, freqs; observation_time)` | |
| `σ(S₁, S₂, freqs; ...)`, `σ(net, freqs; ...)`, `σ(estimator)` | [`pair_correlation_uncertainty`](@ref) with the same arguments | |
| `simulation(estimator, FixedSpectrumInjection(Sₕ))` | None | [`simulate`](@ref) draws events from a population. |
| `INCLINATION_MEAN`, `INCLINATION_RAW_SECOND_MOMENT` | `mean` and `mean_square` of `GWBackground.inclination_moments(`[`QuadrupolarInclination`](@ref)`())` | Also replaces `MEAN_QUADRUPOLE_INTENSITY` and `MEAN_SQUARED_QUADRUPOLE_INTENSITY`. |
| `ReferenceIntensityCatalog(; ...)` without an inclination model | Add `inclination = GWBackground.inclination(generator)`, or `inclination = catalog.inclination` when subsetting | Regenerate stored catalogs, whose fields changed. |
| `BackgroundMoments` fields `spectral_density`, `intensity_second_moment`, `total_merger_rate` | `strain_psd`, `intensity_second_moment_rate`, `observer_merger_rate` | The DynamicPPL derived site is `observer_merger_rate` too. |
| `GWDistributions.AbstractSourceFrameDensity`, `source_frame_density` | `AbstractRateDensity`, `rate_density` | |
| `ReferenceIntensityCatalog(freqs, generator, samples)` with any frequency-domain generator | The same call with a generator that has an [`inclination`](@ref) method, such as any `AlignedSpinQuadrupolarWaveformGenerator` | The analytic inclination moments need it. |

# GWBackground.jl

[![code style: fatou](https://img.shields.io/badge/code_style-fatou-black)](https://github.com/jolars/fatou)

Julia workspace for modeling and inferring the **astrophysical stochastic gravitational-wave background** (GWBackground): detector networks and responses, spectral density calculation, and MCMC with Turing / AdvancedHMC.

## Workspace layout

The root repository is organized as a monorepo comprised of different small packages:

| Path | Role |
|------|------|
| [`GWBackground/`](GWBackground/) | Core library: redshift and spectral-density evaluation, detector PSDs/ORFs, `ReferenceIntensityCatalog`, spectra and moments as CommonSolve problems (`CBCBackgroundSpectrumProblem`, `CBCBackgroundMomentsProblem`) solved with `MonteCarlo`, `ImportanceSampling` or `InspiralApproximation`, a shared observing setup (`CrossCorrelationEstimator`) for background simulation (`simulate` or its stages `draw_num_events_per_segment`, `split_events_into_segments`, `project_background`; `simulation` with `FixedSpectrumInjection`) and Gaussian pair likelihoods (`distribution`, `ShotNoise`, `likelihood`), a `ForwardDiff` AD hook via package extension, and Turing model construction |
| [GWDistributions](https://github.com/binado/GravitationalWaves.jl/tree/main/packages/GWDistributions) | Population distributions from `packages/GWDistributions` in GravitationalWaves.jl, pinned together with the waveform and source-parameter packages at [GravitationalWaves.jl#272](https://github.com/binado/GravitationalWaves.jl/pull/272). Not a workspace member. |
| [Hubble.jl](https://github.com/binado/Hubble.jl) | FLRW cosmology (`FlatLCDM`, `FlatWCDM`, `FlatW0WaCDM`, `solve`). Not a workspace member; declared as a git source at v0.7. |
| [`notebooks/`](notebooks/) | **Canonical MCMC workflows** (Pluto / Jupytext): model configuration, NUTS sampling, diagnostics. |
| [`scripts/`](scripts/) | Developer utilities (chain tools, fixture generation, detector noise-curve sync). |


## Installation

Clone the repository and instantiate the workspace from the repo root:

```bash
cd GWBackground.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

That resolves all workspace members and their
shared manifest.

Run tests:

```bash
just test
# or, per package
julia --project=GWBackground -e 'using Pkg; Pkg.test()'
```

Population distributions come from `packages/GWDistributions` in
[GravitationalWaves.jl](https://github.com/binado/GravitationalWaves.jl). Cosmology is the separate
[Hubble.jl](https://github.com/binado/Hubble.jl) package (`FlatLCDM`,
`E(c, z)`, `luminosity_distance(c, z)`, and `solve(c; grid)` for a `CosmologySolution`).
`GWBackground` does not re-export either package;
import cosmology and distribution names from them directly.
Use the GWDistributions keys `xi_0` and `xi_n` together for modified GW propagation;
omit both for GR. Catalog waveform parameters are prepared by the upstream generator.

## Documentation

From the repository root, build the documentation with Julia 1.13:

```bash
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
```

The build checks the examples and writes the local site to
`docs/build/1/index.html`. To view it with a local HTTP server, serve
`docs/build/1` as the document root.

The Documentation workflow builds the site on pull requests. Pushes to `main`
and `v*` version tags trigger publishing. You can also run the workflow manually
from `main`. DocumenterVitepress uses the built-in `GITHUB_TOKEN` to update the
versioned `gh-pages` branch, and the same workflow publishes the complete tree
to GitHub Pages.

Set **Settings → Pages → Build and deployment → Source** to **GitHub Actions**.
If the `github-pages` environment restricts deployments, allow the `main`
branch and the `v*` tag pattern. The site serves `/dev/` and adds `/stable/`
and version aliases when releases are published.

## MCMC inference

### Data and model assembly

1. Build a [`ReferenceIntensityCatalog`](GWBackground/src/catalog/reference.jl) of face-on intensities on a linear frequency grid, with the `Population` its draws came from as `proposal`.
2. Choose a `GWDistributions` rate law such as `MadauDickinson()` and an algorithm, `algorithm = MonteCarlo(catalog; minimum_redshift, maximum_redshift, num_redshift_nodes)`. To infer intrinsic population parameters use `ImportanceSampling` and pass `intrinsic = Λ -> Population(; ...)` below. `H₀` scales the spectrum as `φ⁻¹` and `R₀` as `φ`, with the catalog reference distance held fixed.
3. Describe the observing setup once with `estimator = CrossCorrelationEstimator(network, frequencies; num_segments, segment_duration)` (`segment_duration` and the derived `estimator.observation_time` are in seconds; quantities such as `2048u"s"` or `1u"yr"` are converted). Several uniform bands compose with `vcat(low, high)` into one joint estimator. For a total-time-only analysis use one effective segment.
4. Prepare the Gaussian family with `family = distribution(estimator, merger_rate, algorithm; mask = nothing, shot_noise = ShotNoise.None())`. Set `shot_noise` to `ShotNoise.None()`, `ShotNoise.Full()`, `ShotNoise.Fixed(Λ₀)` for a fiducial covariance, or `ShotNoise.Projected(Λ₀; rank = 40)` for a varying covariance in a fixed subspace, which needs `MonteCarlo`. Spectrum-only algorithms such as `InspiralApproximation` support `ShotNoise.None()`.
5. Bind a full `CrossCorrelationMeasurement` or a `(P, F)` cross-correlation matrix `X` with `ℒ = likelihood(family, measurement)` or `likelihood(family, X)` (supporting `loglikelihood(ℒ, Λ)`).
6. The prior `@model` declares every hyperparameter and returns them as a `NamedTuple`. Fixing one is conditioning, `model | (; R₀ = fiducials.R₀)`.
7. Build `gwbackground_turing_model(ℒ, prior)` with the bound likelihood `ℒ`. Each catalog evaluation records `total_merger_rate` (observer-frame Hz) and `importance_relative_ess`. There is no explicit `data` site: for predictive workflows draw a counted pair-major vector from `family(Λ)`, or a full measurement with `simulate` (see below).
8. Sample with Turing NUTS and save chains to netCDF via `InferenceObjects.convert_to_inference_data(chain)` + `InferenceObjects.to_netcdf`.

### Simulated BNS observations

A `GWDistributions.Population` merges intrinsic and extrinsic laws, `pop = merge(intrinsic,
extrinsic(redshifts))`.
`simulate(rng, estimator, pop, generator; detector_noise)`
draws one Poisson count per segment from `total_merger_rate(pop[:redshift])`,
samples exactly that many events, and projects them onto the estimator's network
and bands. It returns a full `CrossCorrelationMeasurement`: the `(P, F)` matrix
over every pair and frequency plus one count per segment. A draw from `family(Λ)`
is instead the counted pair-major vector the Gaussian likelihood models. The same
call written as cacheable stages, with plain data between them:

```julia
using GWDistributions: Population, total_merger_rate
using Distributions: Uniform

T = estimator.segment_duration                     # seconds
counts = draw_num_events_per_segment(rng, estimator.observation_time,
    total_merger_rate(pop[:redshift]), T)
timed = :arrival_time in keys(pop) ? pop :
    merge(pop, Population(; arrival_time = Uniform(-T / 2, T / 2)))
events = with_luminosity_distance(rand(rng, timed, sum(counts)), pop[:redshift])
# Cache `counts`, the flat `events` and `T`; rebuild views later.
segments = split_events_into_segments(events, counts)
measurement = project_background(rng, estimator, segments, generator;
    detector_noise = true)
```

From equal RNG states the stages and the direct call give the same draw. See the
[inference guide](docs/src/inference.md#simulating-cbc-observations) for event
reuse across bands, networks and noise settings.

[`notebooks/madau_dickinson.jl`](notebooks/madau_dickinson.jl) fits a seeded
segmented mock observation using one estimator and the same COBA population and
`IMRPhenomXAS_NRTidalv3` waveform for simulation and prediction. Its
configuration cell controls the observing band, segmentation, and likelihood.

### Launch Pluto MCMC

From the repository root:

```bash
just pluto
# or
julia --project=notebooks -e 'using Pkg; Pkg.instantiate(); using Pluto; Pluto.run(notebook="notebooks/mcmc.jl")'
```

Edit fiducials, hyperprior bounds, detectors, and sampler settings in the notebook's configuration cell. It builds a 700k-source `COBA` catalog (uniform BNS masses) with `IMRPhenomXAS` waveforms on a 5–200 Hz grid and a constant merger rate `R₀`; swap in a redshift-dependent rate for physical conclusions.

## Notebooks

Notebooks live under [`notebooks/`](notebooks/) as Pluto (`.jl` with Pluto cell markers) or **Jupytext** “percent” Julia scripts. They activate the `notebooks/` project (`Pkg.activate(@__DIR__)`) and pull in `GWBackground` via a path dependency.

| Notebook | Purpose |
|----------|---------|
| [`notebooks/mcmc.jl`](notebooks/mcmc.jl) | **Canonical** end-to-end `MonteCarlo` prediction (COBA + IMRPhenomXAS catalog), Ω_GW plot, Turing NUTS, netCDF chain save. |
| [`notebooks/madau_dickinson.jl`](notebooks/madau_dickinson.jl) | Segmented tidal BNS mock, Madau–Dickinson rate inference, and netCDF chain output. |

### Setup

```bash
julia --project=notebooks -e 'using Pkg; Pkg.instantiate()'
```

For Jupyter, register a kernel (once) from the `notebooks/` directory:

```bash
cd notebooks
julia --project=. -e 'using IJulia; IJulia.installkernel("GWBackground notebooks"; "--project=$(abspath("."))")'
```

Then open the `.jl` files in Jupyter Lab, VS Code, or Cursor with the Julia/IJulia extension (Jupytext notebooks).

To sync paired `.ipynb` files if you use them:

```bash
just sync-notebook
# jupytext 'notebooks/*.ipynb' --to jl:percent
```

Notebook outputs and shared plotting helpers use [`notebooks/src/NotebookSupport.jl`](notebooks/src/NotebookSupport.jl); figures default under `output-test-figures/` unless `GWBackground_FIGURES_DIR` is set.

## Further reading

- [`AGENTS.md`](AGENTS.md) — contributor conventions, testing, and architecture notes.

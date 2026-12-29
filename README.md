# GWBackground.jl

Julia package for modeling, simulating, and inferring the astrophysical stochastic gravitational-wave background.

## Installation

Requires Julia 1.13. `GWBackground.jl` is not yet registered in General; its unregistered dependencies are declared in `[sources]` in `Project.toml`. Clone the repository and instantiate the environment:

```bash
git clone https://github.com/binado/GWBackground.jl
cd GWBackground.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Run the test suite with:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
# or
just test
```

## API changes

- Use `pair_correlation_uncertainty(estimator)` for the detector-pair uncertainties and `spectrum_uncertainty(Sₑ, f; observation_time)` for the combined spectrum.
- Draw fixed spectra with `rand(rng, FixedSpectrumSimulation(estimator, injection))`.
- `BackgroundMoments` exposes `strain_psd`, `intensity_second_moment_rate` and `observer_merger_rate`. The second field is the rate-weighted raw moment before detector projection. The DynamicPPL derived rate site is now `observer_merger_rate`.
- Analytic face-on catalogs require an aligned-spin quadrupolar frequency-domain generator. The `intensity` and `project_background` functions still accept general frequency-domain waveforms.

## Usage

```julia
using GWBackground
using GWDistributions:
    AbstractRateDensity,
    GWDistributions,
    OrderedUniformSourceMassPair,
    Population

struct ConstantRate <: AbstractRateDensity end
GWDistributions.rate_density(::ConstantRate, z::Real, Λ) = Λ.R₀

frequencies = frequency_grid(20, 100, 5)
masses = Population(OrderedUniformSourceMassPair(; low = 1.0, high = 2.5))
problem = CBCBackgroundSpectrumProblem(ConstantRate(), frequencies; intrinsic = _ -> masses)
algorithm = InspiralApproximation(; minimum_redshift = 0.05, maximum_redshift = 1.0, num_redshift_nodes = 8)

S_h = solve(problem, algorithm; Λ = (; H₀ = 67.66, Ωₘ = 0.3096, R₀ = 30.0))
```

See the [documentation](https://binado.github.io/GWBackground.jl/dev/) for catalog-based spectra, compact-binary simulation, shot-noise models, and Turing MCMC inference.

## Features

- Background spectrum and moment prediction (`CBCBackgroundSpectrumProblem`, `CBCBackgroundMomentsProblem`) with `MonteCarlo`, `ImportanceSampling`, or `InspiralApproximation`
- Detector networks, overlap reduction functions (including Stokes overlaps), and effective network PSDs
- Segmented compact-binary (`simulate` and cacheable stages) and fixed-spectrum (`FixedSpectrumSimulation`) cross-correlation measurements
- Gaussian cross-correlation likelihoods with configurable shot-noise models (`ShotNoise.None`, `Fixed`, `Projected`, `Full`) and QR compression
- Optional `ForwardDiff` and `DynamicPPL` package extensions for gradient-based MCMC inference with Turing

## License

MIT License. See [LICENSE](LICENSE).

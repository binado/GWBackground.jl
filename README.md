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

## Usage

```julia
using GWBackground
using GWDistributions:
    AbstractRateDensity,
    GWDistributions,
    OrderedUniformSourceMassPair,
    Population
using Hubble: FlatLCDM
using PhenomWaveforms: IMRPhenomXAS

struct ConstantRate{T <: Real} <: AbstractRateDensity
    R₀::T
end
GWDistributions.rate_density(rate::ConstantRate, z::Real) = rate.R₀
merger_rate(Λ, cosmology) = ConstantRate(Λ.R₀)

frequencies = range(20, 100; length = 5)
masses = Population(OrderedUniformSourceMassPair(; low = 1.0, high = 2.5))
# A two-source catalog, for illustration only.
catalog = ReferenceIntensityCatalog(
    5.0:1.0:200.0,
    IMRPhenomXAS(; fmin = 5.0, fref = 50.0),
    (; source_frame_mass_1 = [1.8, 2.3], source_frame_mass_2 = [1.2, 1.8]);
    proposal = masses,
    reference_redshift = 0.05,
    cosmology = FlatLCDM(67.66, 0.3096),
)
algorithm = MonteCarlo(catalog; minimum_redshift = 0.05, maximum_redshift = 1.0, num_redshift_nodes = 8)

background = CBCBackground(merger_rate, algorithm)
S_h = BackgroundSpectrum(background, frequencies)
S_h((; H₀ = 67.66, Ωₘ = 0.3096, R₀ = 30.0))
```

See the [documentation](https://binado.github.io/GWBackground.jl/dev/) for catalog-based spectra, compact-binary simulation, shot-noise models, and Turing MCMC inference.

## Features

- Compact-binary backgrounds (`CBCBackground`) and their predictions (`BackgroundSpectrum`, `BackgroundMoments`) with `MonteCarlo` or `ImportanceSampling`
- Detector networks, overlap reduction functions (including Stokes overlaps), and effective network PSDs
- Segmented compact-binary (`simulate` and cacheable stages) cross-correlation measurements
- Gaussian cross-correlation likelihoods with configurable shot-noise models (`NoShotNoise`, `FixedShotNoise`, `ProjectedShotNoise`, `FullShotNoise`, `SegmentedShotNoise`) and QR compression
- Labelled frequency series through `TimeseriesTools.Spectrum`
- Optional `ForwardDiff` and `DynamicPPL` package extensions for gradient-based MCMC inference with Turing

## License

MIT License. See [LICENSE](LICENSE).

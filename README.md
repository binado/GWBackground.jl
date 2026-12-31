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

struct ConstantRate{T <: Real} <: AbstractRateDensity
    R₀::T
end
GWDistributions.rate_density(rate::ConstantRate, z::Real) = rate.R₀
merger_rate(Λ, cosmology) = ConstantRate(Λ.R₀)

frequencies = range(20, 100; length = 5)
masses = Population(OrderedUniformSourceMassPair(; low = 1.0, high = 2.5))
algorithm = InspiralApproximation(; minimum_redshift = 0.05, maximum_redshift = 1.0, num_redshift_nodes = 8)

background = CBCBackground(merger_rate, algorithm; intrinsic = _ -> masses)
S_h = BackgroundSpectrum(background, frequencies)
S_h((; H₀ = 67.66, Ωₘ = 0.3096, R₀ = 30.0))
```

See the [documentation](https://binado.github.io/GWBackground.jl/dev/) for catalog-based spectra, compact-binary simulation, shot-noise models, and Turing MCMC inference.

## Features

- Compact-binary backgrounds (`CBCBackground`) and their predictions (`BackgroundSpectrum`, `BackgroundMoments`) with `MonteCarlo`, `ImportanceSampling`, or `InspiralApproximation`
- Detector networks, overlap reduction functions (including Stokes overlaps), and effective network PSDs
- Segmented compact-binary (`simulate` and cacheable stages) cross-correlation measurements
- Gaussian cross-correlation likelihoods with configurable shot-noise models (`ShotNoise.None`, `Fixed`, `Projected`, `Full`, `Segmented`) and QR compression
- Optional `ForwardDiff` and `DynamicPPL` package extensions for gradient-based MCMC inference with Turing

## License

MIT License. See [LICENSE](LICENSE).

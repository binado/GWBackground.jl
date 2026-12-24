# Background spectrum and $\Omega_{\mathrm{GW}}$

```@meta
CurrentModule = GWBackground
```

This example computes the one-sided strain spectral density $S_h(f)$ and dimensionless energy density $\Omega_{\mathrm{GW}}(f)$ of a binary neutron star stochastic background with a `MadauDickinson` merger-rate history. The spectrum is a [`MonteCarlo`](@ref) average over a catalog of `IMRPhenomXAS` waveforms.

## Setup and evaluation

```@example spectrum
using CairoMakie
using FrequencyDomainWaveforms: IMRPhenomXAS
using GWBackground
using GWDistributions:
    MadauDickinson,
    OrderedUniformSourceMassPair,
    Population,
    UniformAlignedSpin,
    JULIAN_YEAR_SEC
using Hubble: FlatLCDM
using QuasiMonteCarlo
using Random: MersenneTwister

CairoMakie.activate!(type = "png") # hide

fiducials = (; H₀ = 67.66, Ωₘ = 0.3096, R₀ = 240.0, z_peak = 2.14, γ = 2.35, κ = 4.4)
merger_rate = MadauDickinson()
freqs = 6.0:2.0:1000.0
window = (; minimum_redshift = 0.35, maximum_redshift = 10.0, num_redshift_nodes = 16)

spin = UniformAlignedSpin(; a_max = 0.05)
population = Population(
    OrderedUniformSourceMassPair(; low = 1.0, high = 2.5);
    spin_1z = spin,
    spin_2z = spin,
)

sampler = QuasiMonteCarlo.SobolSample(;
    R = QuasiMonteCarlo.OwenScramble(; base = 2, rng = MersenneTwister(42)),
)
draws = QuasiMonteCarlo.sample(512, population, sampler)
generator = IMRPhenomXAS(; fmin = 5.0, fref = 20.0)
catalog = ReferenceIntensityCatalog(
    5.0:2.0:3000.0,
    generator,
    draws;
    proposal = population,
    reference_redshift = 1.0e-4,
    cosmology = FlatLCDM(fiducials.H₀, fiducials.Ωₘ),
)

S_h = solve(
    CBCBackgroundSpectrumProblem(merger_rate, freqs),
    MonteCarlo(catalog; window...);
    Λ = fiducials,
)

network = Network([:S1, :R1, :C1])
ρ = snr(S_h, effective_psd(network, freqs), JULIAN_YEAR_SEC, frequency_bin_width(freqs))
(; network = network.names, one_year_snr = round(ρ; digits = 1))
```

## Plotting $S_h(f)$ and $\Omega_{\mathrm{GW}}(f)$

At low frequencies the spectrum follows the $f^{-7/3}$ inspiral power law. It deviates from it at high frequencies, where the merger and ringdown contribute. [`spectrumplot`](@ref) shows $S_h$, or $\Omega_{\mathrm{GW}}$ when it is given `H₀`, and leaves bins without power empty.

```@example spectrum
fig = Figure(size = (900, 380))
ax, _ = spectrumplot(
    fig[1, 1],
    freqs,
    S_h;
    label = "IMRPhenomXAS",
    axis = (; title = "Strain spectral density"),
)
axislegend(ax)
spectrumplot(
    fig[1, 2],
    freqs,
    S_h;
    H₀ = fiducials.H₀,
    axis = (; title = "Energy density"),
)
fig
```

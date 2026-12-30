# Background spectrum and $\Omega_{\mathrm{GW}}$

```@meta
CurrentModule = GWBackground
```

This example computes the one-sided strain spectral density $S_h(f)$ and dimensionless energy density $\Omega_{\mathrm{GW}}(f)$ of a binary neutron star stochastic background with a `MadauDickinson` merger-rate history. The spectrum is a [`MonteCarlo`](@ref) average over a catalog of `IMRPhenomXAS_NRTidalv3` waveforms, with tidal deformabilities uniform in $[0, 2000]$.

## Setup and evaluation

```@example spectrum
using CairoMakie
using PhenomWaveforms: IMRPhenomXAS_NRTidalv3
using GWBackground
using GWDistributions:
    MadauDickinson,
    OrderedUniformSourceMassPair,
    Population,
    UniformAlignedSpin,
    UniformTidal,
    JULIAN_YEAR_SEC
using Hubble: FlatLCDM
using QuasiMonteCarlo
using Random: MersenneTwister

CairoMakie.activate!(type = "png") # hide

fiducials = (; H₀ = 67.66, Ωₘ = 0.3096, R₀ = 240.0, zₚ = 2.14, γ = 2.35, κ = 4.4)
merger_rate(Λ, cosmology) = MadauDickinson(; Λ.R₀, Λ.γ, Λ.κ, Λ.zₚ)
freqs = 6.0:2.0:1000.0
window = (; minimum_redshift = 0.35, maximum_redshift = 10.0, num_redshift_nodes = 16)

spin = UniformAlignedSpin(; a_max = 0.05)
tide = UniformTidal(; Λ_max = 2000.0)
population = Population(
    OrderedUniformSourceMassPair(; low = 1.0, high = 2.5);
    spin_1z = spin,
    spin_2z = spin,
    lambda_1 = tide,
    lambda_2 = tide,
)

sampler = QuasiMonteCarlo.SobolSample(;
    R = QuasiMonteCarlo.OwenScramble(; base = 2, rng = MersenneTwister(42)),
)
draws = QuasiMonteCarlo.sample(512, population, sampler)
generator = IMRPhenomXAS_NRTidalv3(; fmin = 5.0, fref = 20.0)
catalog = ReferenceIntensityCatalog(
    5.0:2.0:3000.0,
    generator,
    draws;
    proposal = population,
    reference_redshift = 1.0e-4,
    cosmology = FlatLCDM(fiducials.H₀, fiducials.Ωₘ),
)

background = CBCBackground(merger_rate, MonteCarlo(catalog; window...))
spectrum = BackgroundSpectrum(background, freqs)
S_h = spectrum(fiducials)

network = Network([:S1, :R1, :C1])
estimator = CrossCorrelationEstimator(
    network, freqs; num_segments = 1, segment_duration = JULIAN_YEAR_SEC
)
ρ = snr(S_h, estimator)
(; network = network.names, one_year_snr = round(ρ; digits = 1))
```

## Plotting $S_h(f)$ and $\Omega_{\mathrm{GW}}(f)$

At low frequencies the spectrum follows the $f^{-7/3}$ inspiral power law. At high frequencies it falls below it, because the waveform ends just above the merger frequency, which decreases with the redshifted total mass and with the tidal deformability. $\Omega_{\mathrm{GW}}$ therefore peaks near 200 Hz.

A redshift node at $z$ reads the catalog at $f (1 + z) / (1 + z_{\mathrm{ref}})$, and the catalog counts as zero above its last frequency. It must therefore extend past the merger of its sources: 3 kHz is enough here, but not for binary black hole waveforms at these masses.

[`spectrumplot`](@ref) shows $S_h$, or $\Omega_{\mathrm{GW}}$ when it is given `H₀`, and leaves bins without power empty.

```@example spectrum
fig = Figure(size = (900, 380))
ax, _ = spectrumplot(
    fig[1, 1],
    freqs,
    S_h;
    label = "IMRPhenomXAS_NRTidalv3",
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

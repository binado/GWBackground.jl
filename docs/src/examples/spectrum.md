# Background spectrum and $\Omega_{\mathrm{GW}}$

```@meta
CurrentModule = GWBackground
```

This example computes the one-sided strain spectral density $S_h(f)$ and dimensionless energy density $\Omega_{\mathrm{GW}}(f)$ of a binary neutron star stochastic background with a `MadauDickinson` merger-rate history. It compares a waveform catalog evaluated with [`MonteCarlo`](@ref) against the closed-form [`InspiralApproximation`](@ref).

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
    year_to_second
using Hubble: FlatLCDM
using LaTeXStrings
using QuasiMonteCarlo
using Random: MersenneTwister

CairoMakie.activate!(type = "png") # hide

fiducials = (; H₀ = 67.66, Ωₘ = 0.3096, R₀ = 240.0, z_peak = 2.14, γ = 2.35, κ = 4.4)
merger_rate = MadauDickinson()
freqs = 6.0:2.0:1000.0
window = (; minimum_redshift = 0.35, maximum_redshift = 10.0, num_redshift_nodes = 16)

masses = Population(OrderedUniformSourceMassPair(; low = 1.0, high = 2.5))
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
generator = IMRPhenomXAS(; minimum_frequency = 5.0, reference_frequency = 20.0)
catalog = ReferenceIntensityCatalog(
    5.0:2.0:3000.0,
    generator,
    draws;
    proposal = population,
    reference_redshift = 1.0e-4,
    cosmology = FlatLCDM(fiducials.H₀, fiducials.Ωₘ),
)

S_h_mc = solve(
    CBCBackgroundSpectrumProblem(merger_rate, freqs),
    MonteCarlo(catalog; window...);
    Λ = fiducials,
)
S_h_insp = solve(
    CBCBackgroundSpectrumProblem(merger_rate, freqs; intrinsic = _ -> masses),
    InspiralApproximation(; window...);
    Λ = fiducials,
)

Ω_mc = Ωgw(S_h_mc, freqs, fiducials.H₀)
Ω_insp = Ωgw(S_h_insp, freqs, fiducials.H₀)

network = Network([:S1, :R1, :C1])
ρ = snr(S_h_mc, effective_psd(network, freqs), year_to_second(1.0), frequency_bin_width(freqs))
(; network = network.names, one_year_snr = round(ρ; digits = 1))
```

## Plotting $S_h(f)$ and $\Omega_{\mathrm{GW}}(f)$

The merger and ringdown deviate from the $f^{-7/3}$ inspiral power law at high frequencies, where the catalog model captures the cutoff while the Newtonian approximation continues smoothly.

```@example spectrum
mask_mc = S_h_mc .> 0
mask_insp = S_h_insp .> 0

fig = Figure(size = (900, 380))

ax1 = Axis(
    fig[1, 1];
    xlabel = L"f\;\mathrm{(Hz)}",
    ylabel = L"S_h(f)\;\mathrm{(Hz^{-1})}",
    xscale = log10,
    yscale = log10,
    title = "Strain spectral density",
)
lines!(ax1, freqs[mask_mc], S_h_mc[mask_mc]; label = "MonteCarlo (IMRPhenomXAS)")
lines!(
    ax1,
    freqs[mask_insp],
    S_h_insp[mask_insp];
    linestyle = :dash,
    label = "InspiralApproximation",
)

ax2 = Axis(
    fig[1, 2];
    xlabel = L"f\;\mathrm{(Hz)}",
    ylabel = L"\Omega_{\mathrm{GW}}(f)",
    xscale = log10,
    yscale = log10,
    title = "Energy density",
)
lines!(ax2, freqs[mask_mc], Ω_mc[mask_mc]; label = "MonteCarlo (IMRPhenomXAS)")
lines!(
    ax2,
    freqs[mask_insp],
    Ω_insp[mask_insp];
    linestyle = :dash,
    label = "InspiralApproximation",
)

Legend(fig[2, 1:2], ax1; orientation = :horizontal, framevisible = false)
fig
```

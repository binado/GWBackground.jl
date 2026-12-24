# Overlap reduction function

```@meta
CurrentModule = GWBackground
```

The normalized isotropic overlap reduction function $\gamma_{ab}(f)$ measures the sensitivity of a detector pair $(a, b)$ to an unpolarized, isotropic gravitational-wave background. [`orf`](@ref)`(det1, det2, frequencies)` computes the Allen–Romano closed form directly from the detector response tensors and baseline separation (so co-located, co-aligned L-shaped detectors satisfy $\gamma = 1$).

For Stokes-resolved overlaps used in shot-noise covariances, see [`orf`](@ref)`(Stokes(), network, frequencies)` and [Noise models and shot-noise variants](../noise-models.md).

## Plotting detector pairs

[`orfplot`](@ref) draws every pair of a network. It is available once a Makie backend is loaded.

Here we compare the second-generation LIGO–Virgo network (`H1`, `L1`, `V1`) against a third-generation network combining aligned Einstein Telescope L-shaped interferometers and Cosmic Explorer (`S1`, `R1`, `C1`).

```@example orf
using CairoMakie
using GWBackground

CairoMakie.activate!(type = "png") # hide

freqs = 1.0:1.0:2048.0
hlv = Network([:H1, :L1, :V1])
third_gen = Network([:S1, :R1, :C1])

fig = Figure(size = (900, 380))

orfplot(fig[1, 1], hlv, freqs; axis = (; title = "LIGO–Virgo (H1, L1, V1)"), legend = (; position = :rb))
orfplot(fig[1, 2], third_gen, freqs; axis = (; title = "ET-2L + CE (S1, R1, C1)"))

fig
```

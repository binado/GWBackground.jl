# Overlap reduction function

```@meta
CurrentModule = GWBackground
```

The normalized isotropic overlap reduction function $\gamma_{ab}(f)$ measures the sensitivity of a detector pair $(a, b)$ to an unpolarized, isotropic gravitational-wave background. [`orf`](@ref)`(det1, det2, frequencies)` computes the Allen–Romano closed form directly from the detector response tensors and baseline separation (so co-located, co-aligned L-shaped detectors satisfy $\gamma = 1$).

For Stokes-resolved overlaps used in shot-noise covariances, see [`orf`](@ref)`(Stokes(), network, frequencies)` and [Noise models and shot-noise variants](../noise-models.md).

## Plotting detector pairs

Here we compare the second-generation LIGO–Virgo network (`H1`, `L1`, `V1`) against a third-generation network combining aligned Einstein Telescope L-shaped interferometers and Cosmic Explorer (`S1`, `R1`, `C1`).

```@example orf
using CairoMakie
using GWBackground
using LaTeXStrings

CairoMakie.activate!(type = "png") # hide

freqs = 1.0:1.0:2048.0
hlv = Network([:H1, :L1, :V1])
third_gen = Network([:S1, :R1, :C1])

fig = Figure(size = (900, 380))

ax1 = Axis(
    fig[1, 1];
    xlabel = L"f\;\mathrm{(Hz)}",
    ylabel = L"\gamma_{ab}(f)",
    xscale = log10,
    title = "LIGO–Virgo (H1, L1, V1)",
)
hlines!(ax1, [0.0]; color = :gray, linestyle = :dash)
for (a, b) in detector_pairs(hlv)
    γ = orf(hlv[a].detector, hlv[b].detector, freqs)
    lines!(ax1, freqs, γ; label = "$(a)–$(b)")
end
axislegend(ax1; position = :rt)

ax2 = Axis(
    fig[1, 2];
    xlabel = L"f\;\mathrm{(Hz)}",
    xscale = log10,
    title = "ET-2L + CE (S1, R1, C1)",
)
hlines!(ax2, [0.0]; color = :gray, linestyle = :dash)
for (a, b) in detector_pairs(third_gen)
    γ = orf(third_gen[a].detector, third_gen[b].detector, freqs)
    lines!(ax2, freqs, γ; label = "$(a)–$(b)")
end
axislegend(ax2; position = :rt)

fig
```

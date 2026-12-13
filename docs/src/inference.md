# GWBackgroundInference

```@meta
CurrentModule = GWBackgroundInference
```

A noise model stores the detector response and noise independently of the source
model and measured data. For a catalog with isotropically oriented quadrupoles,

```julia
using GWBackgroundInference, Distributions

noise = DenseNoiseModel(network, frequencies, sky; observation_time = 1.0)
m = background_moments(model, Λ, noise)
Σ = covariance_components(noise, m)
d = distribution(noise, m)
data = rand(rng, d)
score = logpdf(d, data)
```

The vector contains all frequencies for the first detector pair, then all
frequencies for the next pair. Convert an existing `[pair, frequency]` matrix
with `vec(permutedims(Y))`.

`Σ.count + Σ.intensity` recovers the full Stokes-I covariance.
`Σ.linear + Σ.circular` isolates polarization. The distribution uses a precomputed
sum of overlaps so constructing it does not allocate the separate matrices.

For detector noise alone, use `DiagonalNoiseModel(network, frequencies; observation_time = 1.0)`.
Passing this noise model to `background_moments` skips the catalog second moment.
The two-argument call `background_moments(model, Λ)` returns all available moments.

Both noise models take `mask`, a `Bool` vector over frequencies or an `(npair, nfreq)` matrix, to
restrict each pair to its analysis band. Bins of infinite detector noise are dropped as well, as in
the Python stack, so the data vector holds the counted entries in pair-major order. Build it from a
`(npair, nfreq)` matrix with `observation_vector(obs, matrix)`. Noise levels use per-bin widths, so
geometric frequency grids are supported.

```@autodocs
Modules = [GWBackgroundInference]
```

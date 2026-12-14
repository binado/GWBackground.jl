# GWBackgroundInference

```@meta
CurrentModule = GWBackgroundInference
```

A noise model stores the detector response and noise independently of the source
model and measured data. For a catalog with isotropically oriented quadrupoles,

```julia
using GWBackgroundInference, Distributions

noise = DetectorAndShotNoise(network, frequencies, sky; observation_time = 1.0)
m = background_moments(model, Λ, noise)
Σ = covariance_components(noise, m)
d = distribution(noise, m)
data = rand(rng, d)
score = logpdf(d, data)
```

`Σ.count + Σ.intensity` recovers the full Stokes-I covariance.
`Σ.linear + Σ.circular` isolates polarization. The distribution uses a precomputed
sum of overlaps so constructing it does not allocate the separate matrices.

For detector noise alone, use `DetectorNoise(network, frequencies; observation_time = 1.0)`.
Passing this noise model to `background_moments` skips the catalog second moment.
The two-argument call `background_moments(model, Λ)` returns all available moments.

To retain the cross-frequency and cross-pair shot covariance at a reference
population `Λ₀`, freeze the detector-plus-shot covariance before constructing the
Turing model.

```julia
using Turing

frozen = fix_shot_noise(noise, model, Λ₀)
data = observation_vector(frozen, observed)
tm = gwbackground_turing_model(model, frozen, data, prior_model)
```

The fixed model reuses the covariance factorization and evaluates the mean,
total merger rate and importance ESS at each proposal. Its covariance has no
parameter dependence, so it drops the covariance contribution to Fisher
information. `covariance_components(frozen, m)` reports `detector` and the total
connected `shot` covariance at `Λ₀`.

Both noise models take `mask`, a `Bool` vector over frequencies or an `(npair, nfreq)` matrix, to
restrict each pair to its analysis band. Bins of infinite detector noise are dropped as well, as in
the Python stack, so the data vector holds the counted entries in pair-major order. Build it from a
`(npair, nfreq)` matrix with `observation_vector(obs, matrix)`.

```@autodocs
Modules = [GWBackgroundInference]
```

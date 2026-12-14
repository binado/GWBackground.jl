# GWBackgroundInference

Inference layer on top of `GWBackground`: Gaussian pair-spectrum likelihoods and Turing models.

- `DetectorNoise` and `DetectorAndShotNoise` (`AbstractNoiseModel`, `src/likelihood.jl`) model detector-pair data in pair-major order over the counted `(pair, frequency)` entries: finite detector noise and the optional `mask` (vector over frequencies or `(npair, nfreq)` matrix). `observation_vector(obs, matrix)` builds the data vector from a `(npair, nfreq)` matrix. Evaluate `m = background_moments(model, Λ, obs)` and score `logpdf(distribution(obs, m), data)`.
- Set `shot_noise` on `DetectorAndShotNoise` to `ShotNoise.Full()` (default), `ShotNoise.Fixed(model, Λ₀)`, or `ShotNoise.Projected(model, Λ₀; rank = 40)`. Fixed caches the fiducial Gaussian covariance factor. Projected uses a fixed detector-whitened basis and reduced redshift-node matrices for a uniform catalog. Both evaluate the mean and derived quantities at each proposal and expose detector and connected shot covariance components.
- `Turing` is a `[weakdeps]` package extension (`ext/GWBackgroundInferenceTuringExt.jl`). Loading it activates `gwbackground_turing_model(model, obs, data, prior_model)`. Score a point with `Turing.logjoint(model, θ)`.
- Hyperparameters `Λ` are a flat `NamedTuple`. Names are declared by a caller-owned prior `@model`, embedded with `to_submodel(prior_model, false)`. Fix a hyperparameter by conditioning at the call site (`model | (; R₀ = fiducials.R₀)`); there are no wrapper helpers.
- Derived quantities are `:=` sites named as in the Python `astrogwb` stack (`total_merger_rate`, `importance_relative_ess`), so netCDFs are diffable.
- Unicode names are kept in Julia and in written chains. FlexiChains/InferenceObjects stay out of the hard deps.
- Save chains directly with `InferenceObjects.convert_to_inference_data(chain)` + `InferenceObjects.to_netcdf`.

## Testing

- Identity tests (`test_catalog_turing.jl`): `Turing.logjoint` equals log prior plus the Gaussian log likelihood of the same forward pass, with no leftover constant. Scale the noise to the signal, otherwise the test measures floating-point noise.
- Scaling tests: spectrum linear in `R₀` (and `1/H0` for `CatalogModel`).

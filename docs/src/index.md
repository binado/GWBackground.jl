# GWBackground.jl

GWBackground.jl is a Julia workspace for modeling and inferring the astrophysical stochastic gravitational-wave background.

- **GWBackground** builds frequency-grid-independent background spectra ([`CompactBinaryBackground`](@ref), [`InspiralBackground`](@ref)), defines a shared observing setup ([`CrossCorrelationEstimator`](@ref)), simulates full measurements from injections ([`simulation`](@ref), [`CBCBackgroundInjection`](@ref), [`FixedSpectrumInjection`](@ref)), prepares Gaussian families of the counted cross-correlation vector ([`distribution`](@ref)), composes uniform frequency bands into one joint estimator (`vcat`), keeps pair labels and band boundaries in each measurement, which stores as a plain JLD2 object ([`CrossCorrelationMeasurement`](@ref), [`select_network`](@ref)), exposes the physical shot-noise budget ([`shot_noise_components`](@ref)) and optimal amplitude weights ([`amplitude_weights`](@ref)), evaluates Gaussian likelihoods ([`likelihood`](@ref), `loglikelihood`), and provides a Turing extension ([`gwbackground_turing_model`](@ref)).
- **GWPopulations** defines source populations and samples event pools for simulations and inference.

Start with the [installation and frequency-grid example](getting-started.md), or jump to [Gaussian likelihoods and inference](inference.md) for the end-to-end workflow and API migration guide.

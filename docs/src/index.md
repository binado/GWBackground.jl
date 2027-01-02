# GWBackground.jl

```@meta
CurrentModule = GWBackground
```

GWBackground.jl is a Julia package for modeling and inferring the astrophysical stochastic gravitational-wave background.

- **GWBackground** models compact binaries with [`CBCBackground`](@ref), predicts background spectra and intensity moments ([`BackgroundSpectrum`](@ref), [`BackgroundMoments`](@ref)) from a waveform catalog ([`MonteCarlo`](@ref), [`ImportanceSampling`](@ref)), defines a shared observing setup ([`CrossCorrelationEstimator`](@ref)), simulates full compact-binary measurements in one call or cacheable stages ([`simulate`](@ref), [`draw_num_events_per_segment`](@ref), [`split_events_into_segments`](@ref), [`project_background`](@ref)), prepares Gaussian families of the counted cross-correlation vector ([`distribution`](@ref)), composes uniform frequency bands into one joint estimator (`vcat`), keeps pair labels and band boundaries in each measurement, which stores as a plain JLD2 object ([`CrossCorrelationMeasurement`](@ref), [`select_network`](@ref)), exposes the physical shot-noise budget ([`shot_noise_components`](@ref)) and optimal amplitude weights ([`amplitude_weights`](@ref)), evaluates Gaussian likelihoods ([`likelihood`](@ref), `loglikelihood`), and provides a Turing extension ([`gwbackground_turing_model`](@ref)).

Start with the [installation and frequency-grid example](getting-started.md), explore the [background spectrum](examples/spectrum.md) and [overlap reduction function](examples/orf.md) examples, or jump to [Gaussian likelihoods and inference](inference.md) for the end-to-end workflow and API migration guide.

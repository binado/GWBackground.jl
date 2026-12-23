### A Pluto.jl notebook ###
# v1.0.1

using Markdown
using InteractiveUtils

# ╔═╡ 1a2b3c4d-0001-4a00-8000-000000000001
md"""
# Madau–Dickinson merger-rate inference with the astrophysical GWB

In this notebook, we infer the peak redshift and rise and decline slopes $(z_{\mathrm{peak}}, \gamma, \kappa)$ of the Madau–Dickinson merger-rate history from the astrophysical gravitational-wave background of binary neutron stars using Turing NUTS. Because many parameter combinations produce nearly the same background amplitude, the posterior follows a thin curved ridge through parameter space.

The mock observation and the face-on reference catalog share the same COBA
population and tidal waveform approximant. One `CrossCorrelationEstimator` fixes the
network, frequency grid, segmentation and exposure for both the simulated data and the
fit. Set `observation.simulate` in the configuration cell to switch between a segmented
mock and the fiducial mean.
"""

# ╔═╡ 1a2b3c4d-0002-4a00-8000-000000000002
begin
    import Pkg
    Pkg.activate(@__DIR__)
    Pkg.instantiate()

    using Dates: format, now
    using LinearAlgebra: BLAS
    using Logging
    using Printf
    using Random: MersenneTwister, seed!
    using Statistics: cor

    using ADTypes
    using AdvancedHMC
    using CairoMakie
    using DataFrames: DataFrame
    using Distributions: Normal, Uniform
    using Enzyme
    using FlexiChains
    using FlexiChains: Parameter, VNChain
    using InferenceObjects: InferenceObjects
    using LaTeXStrings
    # fatou-ignore unused-import: side-effect import that activates InferenceObjects' NCDatasets extension for `to_netcdf`
    using NCDatasets: NCDatasets
    using PairPlots
    import QuasiMonteCarlo
    using Turing
    using Turing: VarName

    using FrequencyDomainWaveforms: IMRPhenomXAS_NRTidalv3
    using GWBackground
    using Hubble: FlatLCDM
    using GWBackground:
        CompactBinaryBackground,
        CrossCorrelationEstimator,
        Network,
        ReferenceIntensityCatalog,
        ShotNoise,
        SkySample,
        UniformWeights,
        distribution,
        effective_psd,
        expected_cross_correlation,
        frequency_bin_width,
        gwbackground_turing_model,
        likelihood,
        simulate_cbc_background_data,
        spectral_density,
        spectral_snr,
        Ωgw
    using GWDistributions:
        MadauDickinson,
        OrderedUniformSourceMassPair,
        Population,
        RedshiftDistribution,
        UniformAlignedSpin,
        UniformCosine,
        UniformTidal,
        extrinsic,
        source_frame_density,
        year_to_second

    BLAS.set_num_threads(1)
end

# ╔═╡ 1a2b3c4d-0003-4a00-8000-000000000003
md"""
## Configuration

Every runtime setting lives in the cell below: detector network, likelihood variant, reference catalog size, observing band, fiducials, `hyperprior`, `sample_only`, sampler settings, and output paths.
"""

# ╔═╡ 1a2b3c4d-0004-4a00-8000-000000000004
begin
    DEBUG = false
    @info "configuration" debug = DEBUG

    seed = 42
    @info "seeding RNG" rng_seed = seed
    seed!(seed)

    network = Network([:S1, :R1, :C1]) # ET-2L-aligned + CE Hanford

    # :dense models the source shot noise present in the simulated mock. It factorizes a
    # (3 * length(frequencies))-square covariance at every leapfrog step, so the
    # `frequencies` step below sets the cost. :diagonal keeps detector noise only.
    likelihood_variant = :dense
    response_draws = 32_768
    response_seed = 0

    sample_only = (:z_peak, :γ, :κ)

    observation = (
        simulate = true,
        num_segments = 4,
        segment_duration = 2048.0, # seconds
        detector_noise = true,
    )
    source_mass_range = (low = 1.0, high = 2.5) # solar masses
    num_sources = 16_384
    catalog_sampler = QuasiMonteCarlo.SobolSample(; R = QuasiMonteCarlo.OwenScramble(;
        base = 2,
        rng = MersenneTwister(seed),
    ))
    catalog_frequencies = range(5.0, 4000.0; step = 1.0)
    reference_frequency = 20.0
    # Start strictly above C1's tabulated PSD lower bound (5.000000000000001 Hz).
    frequencies = range(6.0, 1024.0; step = 4.0)

    # One estimator defines the network, grid and exposure for both simulation and fit.
    # The fiducial-mean branch keeps a one-year exposure as one effective segment.
    estimator = if observation.simulate
        CrossCorrelationEstimator(
            network,
            frequencies;
            num_segments = observation.num_segments,
            segment_duration = observation.segment_duration,
        )
    else
        CrossCorrelationEstimator(
            network,
            frequencies;
            num_segments = 1,
            segment_duration = year_to_second(1.0),
        )
    end

    reference_redshift = 1.0e-4
    minimum_redshift = 0.35
    maximum_redshift = 20.0
    num_redshift_nodes = 32

    fiducials = (; H₀ = 67.66, Ωₘ = 0.3096, R₀ = 240.0, z_peak = 2.14, γ = 2.35, κ = 4.4)

    hyperprior = (
        H₀ = Uniform(20.0, 140.0),
        Ωₘ = Normal(0.3096, 0.006),
        R₀ = Normal(240.0, 2.4),
        z_peak = Uniform(0.0, 2.5),
        γ = Uniform(0.0, 10.0),
        κ = Uniform(0.0, 10.0),
    )

    sampler = (
        nsamples = 3000,
        nadapts = 3000,
        target_acceptance = 0.9,
        ad_backend = "ForwardDiff", # or "Enzyme"
        nchains = 0,
    )

    _repo_root = normpath(joinpath((@__DIR__), ".."))
    output_dir = joinpath(_repo_root, "chains")
    output_prefix = "madau-dickinson"
    write_outputs = true

    PARAM_LABELS = Dict(
        :H₀ => L"H_0",
        :Ωₘ => L"\Omega_m",
        :R₀ => L"R_0",
        :z_peak => L"z_{\mathrm{peak}}",
        :γ => L"\gamma",
        :κ => L"\kappa",
    )
end

# ╔═╡ 1a2b3c4d-0005-4a00-8000-000000000005
md"""
## Model definitions

The merger-rate history follows the Madau–Dickinson parameterization, normalized to the local merger rate at zero redshift. We also define the isotropic sky quadrature used for shot-noise covariance and the hyperparameter prior model.
"""

# ╔═╡ 1a2b3c4d-0006-4a00-8000-000000000006
begin
    # One law for both the fitted model and the simulated mock observation.
    rate_model = MadauDickinson()
    merger_rate(z, Λ) = source_frame_density(rate_model, z, Λ)
end

# ╔═╡ 1a2b3c4d-0007-4a00-8000-000000000007
function resolve_adtype(name::AbstractString)
    if name == "ForwardDiff"
        return ADTypes.AutoForwardDiff()
    elseif name == "Enzyme"
        return ADTypes.AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse))
    else
        throw(ArgumentError(
            "unsupported ad_backend $(repr(name)); supported: \"ForwardDiff\", \"Enzyme\"",
        ))
    end
end

# ╔═╡ 1a2b3c4d-0008-4a00-8000-000000000008
function isotropic_sky(n::Integer, sky_seed::Integer)
    rng = MersenneTwister(sky_seed)
    ra = 2π .* rand(rng, n)
    dec = asin.(2 .* rand(rng, n) .- 1)
    return SkySample(ra, dec, fill(1 / n, n))
end

# ╔═╡ 1a2b3c4d-0009-4a00-8000-000000000009
@model function md_prior(dists)
    H₀ ~ dists.H₀
    Ωₘ ~ dists.Ωₘ
    R₀ ~ dists.R₀
    z_peak ~ dists.z_peak
    γ ~ dists.γ
    κ ~ dists.κ
    return (; H₀, Ωₘ, R₀, z_peak, γ, κ)
end

# ╔═╡ 1a2b3c4d-0010-4a00-8000-000000000010
md"""
## Reference catalog and likelihood

The model rescales a face-on reference catalog across Gauss–Legendre redshift nodes. The mock observation draws its events from the same fiducial merger history and redshift window: `simulate_cbc_background_data` draws Poisson counts per segment from the redshift law's total merger rate, then samples exactly that many events from the merged intrinsic and extrinsic population.
"""

# ╔═╡ 1a2b3c4d-0011-4a00-8000-000000000011
begin
    @info "building reference catalog" detectors = join(network.names, ",") num_sources
    _fiducial_cosmology = FlatLCDM(fiducials.H₀, fiducials.Ωₘ)
    _spin = UniformAlignedSpin(; a_max = 0.05)
    _tide = UniformTidal(; Λ_max = 2000.0)
    _population = Population(;
        source_frame_mass = OrderedUniformSourceMassPair(; source_mass_range...),
        spin_1z = _spin,
        spin_2z = _spin,
        lambda_1 = _tide,
        lambda_2 = _tide,
        inclination = UniformCosine(),
    )
    _draws = QuasiMonteCarlo.sample(
        num_sources,
        _population[(:source_frame_mass, :spin_1z, :spin_2z, :lambda_1, :lambda_2)],
        catalog_sampler,
    )
    _generator = IMRPhenomXAS_NRTidalv3(;
        minimum_frequency = first(catalog_frequencies),
        reference_frequency,
    )
    reference = ReferenceIntensityCatalog(
        catalog_frequencies,
        _generator,
        _draws;
        proposal_log_prob = zeros(num_sources),
        reference_redshift = reference_redshift,
        cosmology = _fiducial_cosmology,
    )
end

# ╔═╡ 1a2b3c4d-0012-4a00-8000-000000000012
model = CompactBinaryBackground(
    reference;
    num_redshift_nodes = num_redshift_nodes,
    merger_rate = merger_rate,
    minimum_redshift = minimum_redshift,
    maximum_redshift = maximum_redshift,
    weighting = UniformWeights(),
)

# ╔═╡ 1a2b3c4d-0013-4a00-8000-000000000013
begin
    # `family(Λ)` is the Gaussian law of the counted pair-major vector; a simulation draw
    # is a full `CrossCorrelationMeasurement` on the estimator grid. `likelihood` binds
    # either the measurement or the fiducial `(P, F)` mean matrix.
    family = if likelihood_variant === :diagonal
        distribution(estimator, model; shot_noise = ShotNoise.None())
    elseif likelihood_variant === :dense
        distribution(
            estimator,
            model;
            shot_noise = ShotNoise.Full(),
            sky = isotropic_sky(response_draws, response_seed),
        )
    else
        throw(ArgumentError("unsupported likelihood_variant $(repr(likelihood_variant))"))
    end
    signal = if observation.simulate
        rng = MersenneTwister(seed)
        redshifts = RedshiftDistribution(
            rate_model;
            params = fiducials,
            minimum_redshift,
            maximum_redshift,
        )
        _event_population = merge(_population, extrinsic(redshifts))
        draw = simulate_cbc_background_data(
            rng,
            estimator,
            _event_population,
            _generator;
            detector_noise = observation.detector_noise,
        )
        @info "simulated mock observation" events = sum(draw.segment_counts)
        draw
    else
        expected_cross_correlation(family, fiducials)
    end
end

# ╔═╡ 1a2b3c4d-0014-4a00-8000-000000000014
eff_psd = effective_psd(network, frequencies)

# ╔═╡ 1a2b3c4d-0015-4a00-8000-000000000015
md"""
## Fiducial background spectrum

Inspect the dimensionless gravitational-wave energy density $\Omega_{\mathrm{GW}}(f)$ and matched-filter SNR across the observing band at the fiducial parameters.
"""

# ╔═╡ 1a2b3c4d-0016-4a00-8000-000000000016
function plot_fiducial_omega_gw(model, fiducials, frequencies, eff_psd, observation_time)
    Sh0 = spectral_density(model, frequencies, fiducials)
    f = frequencies
    df = frequency_bin_width(f)
    snr = spectral_snr(Sh0, eff_psd, observation_time, df)

    Ωgw_plot = Ωgw(Sh0, f, fiducials.H₀)
    mask = Ωgw_plot .> 0.0
    fm = f[mask]
    Ωgw_pos = Ωgw_plot[mask]
    fig = Figure(size = (900, 450))
    ax = Axis(
        fig[1, 1];
        xlabel = L"$f~\mathrm{(Hz)}$",
        ylabel = L"$\Omega_{\mathrm{GW}}(f)$",
        xscale = log10,
        yscale = log10,
        limits = (nothing, nothing, 1.0e-15, nothing),
    )
    if !isempty(Ωgw_pos)
        label = @sprintf "SNR = %.1f" snr
        lines!(ax, fm, Ωgw_pos; label = label)
        axislegend(ax; position = :rt)
    end
    return fig
end

# ╔═╡ 1a2b3c4d-0017-4a00-8000-000000000017
plot_fiducial_omega_gw(model, fiducials, frequencies, eff_psd, estimator.observation_time)

# ╔═╡ 1a2b3c4d-0018-4a00-8000-000000000018
md"""
## Running the MCMC

We condition the prior on all parameters outside `sample_only` and run multi-threaded NUTS with a dense mass matrix to adapt to the curved amplitude ridge in $(z_{\mathrm{peak}}, \gamma, \kappa)$.
"""

# ╔═╡ 1a2b3c4d-0019-4a00-8000-000000000019
begin
    _unknown = setdiff(sample_only, keys(hyperprior))
    isempty(_unknown) ||
        throw(ArgumentError("sample_only names unknown hyperparameters: $(_unknown)"))

    num_threads = Base.Threads.nthreads()
    nchains = sampler.nchains > 0 ? sampler.nchains : num_threads
    if nchains != num_threads
        @warn "nchains differs from Base.Threads.nthreads()" nchains num_threads
    end
    (; num_threads, nchains)
end

# ╔═╡ 1a2b3c4d-0020-4a00-8000-000000000020
begin
    _sampled_prior = NamedTuple{Tuple(sample_only)}(hyperprior)
    _fixed = Base.structdiff(fiducials, _sampled_prior)
    ℒ = likelihood(family, signal)
    turing_model = gwbackground_turing_model(ℒ, md_prior(hyperprior)) | _fixed
    _nuts = Turing.NUTS(
        sampler.nadapts,
        sampler.target_acceptance;
        metricT = AdvancedHMC.DenseEuclideanMetric,
        adtype = resolve_adtype(sampler.ad_backend),
    )
    chain = if DEBUG
        @info "MCMC skipped for debugging"
        nothing
    else
        @info "starting NUTS" nadapts = sampler.nadapts nsamples = sampler.nsamples target_acceptance = sampler.target_acceptance ad_backend = sampler.ad_backend sample_only nchains
        _sampled_chain = sample(
            MersenneTwister(seed),
            turing_model,
            _nuts,
            MCMCThreads(),
            sampler.nsamples,
            nchains;
            progress = true,
            save_state = false,
            chain_type = VNChain,
            initial_params = fill(InitFromPrior(), nchains),
        )
        @info "NUTS finished" chain_size = size(_sampled_chain)
        _sampled_chain
    end
    chain
end

# ╔═╡ 1a2b3c4d-0021-4a00-8000-000000000021
md"""
## Saving the chains

Chains are exported to netCDF via `InferenceObjects`.
"""

# ╔═╡ 1a2b3c4d-0022-4a00-8000-000000000022
begin
    if chain !== nothing && write_outputs
        mkpath(output_dir)
        _timestamp = format(now(), "yyyymmdd-HHMMSS")
        _det_suffix = join(network.names, ",")
        _params_suffix = join(sample_only, "-")
        _base = "$(output_prefix)-$(_params_suffix)-det=$(_det_suffix)-$(likelihood_variant)-seed$(seed)-$(_timestamp)"
        output_nc = joinpath(output_dir, "$(_base).nc")
        @info "writing chain to netCDF" path = output_nc
        _idata = InferenceObjects.convert_to_inference_data(chain)
        InferenceObjects.to_netcdf(_idata, output_nc)
        @info "done"
        output_nc
    else
        @info "skipping netCDF save" debug = DEBUG write_outputs
        nothing
    end
end

# ╔═╡ 1a2b3c4d-0023-4a00-8000-000000000023
md"""
## Diagnostics and posterior summary

Inspect convergence diagnostics, summary statistics (including derived quantities), pairwise parameter correlations along the ridge, and the joint posterior distribution against the fiducial truth.
"""

# ╔═╡ 1a2b3c4d-0024-4a00-8000-000000000024
sampled_chain = if chain === nothing
    nothing
else
    _keys = [Parameter(VarName{k}()) for k in sample_only]
    FlexiChains.map_parameters(Symbol, chain[_keys])
end

# ╔═╡ 1a2b3c4d-0025-4a00-8000-000000000025
chain === nothing ? md"No chain (DEBUG mode)." : summarystats(chain)

# ╔═╡ 1a2b3c4d-0026-4a00-8000-000000000026
if sampled_chain !== nothing && length(sample_only) >= 2
    _pairs = String[]
    _corrs = Float64[]
    _params = collect(sample_only)
    for i in eachindex(_params)
        xi = vec(Array(sampled_chain[Parameter(_params[i])]))
        for j in (i + 1):length(_params)
            xj = vec(Array(sampled_chain[Parameter(_params[j])]))
            push!(_pairs, "$(_params[i])-$(_params[j])")
            push!(_corrs, cor(xi, xj))
        end
    end
    DataFrame(; pair = _pairs, correlation = _corrs)
end

# ╔═╡ 1a2b3c4d-0027-4a00-8000-000000000027
sampled_chain === nothing ? nothing : FlexiChains.mtraceplot(sampled_chain)

# ╔═╡ 1a2b3c4d-0028-4a00-8000-000000000028
if sampled_chain !== nothing
    _n_draws = size(sampled_chain, 1)
    _autocor_maxlag = min(100, max(1, _n_draws - 1))
    FlexiChains.mautocorplot(sampled_chain; lags = 1:_autocor_maxlag)
end

# ╔═╡ 1a2b3c4d-0029-4a00-8000-000000000029
if sampled_chain !== nothing
    if length(sample_only) >= 2
        _truths = PairPlots.Truth(
            (; (k => fiducials[k] for k in sample_only)...);
            color = :black,
        )
        pairplot(PairPlots.Series(sampled_chain), _truths; labels = PARAM_LABELS)
    else
        Makie.density(sampled_chain)
    end
end

# ╔═╡ Cell order:
# ╟─1a2b3c4d-0001-4a00-8000-000000000001
# ╠═1a2b3c4d-0002-4a00-8000-000000000002
# ╟─1a2b3c4d-0003-4a00-8000-000000000003
# ╠═1a2b3c4d-0004-4a00-8000-000000000004
# ╟─1a2b3c4d-0005-4a00-8000-000000000005
# ╠═1a2b3c4d-0006-4a00-8000-000000000006
# ╠═1a2b3c4d-0007-4a00-8000-000000000007
# ╠═1a2b3c4d-0008-4a00-8000-000000000008
# ╠═1a2b3c4d-0009-4a00-8000-000000000009
# ╟─1a2b3c4d-0010-4a00-8000-000000000010
# ╠═1a2b3c4d-0011-4a00-8000-000000000011
# ╠═1a2b3c4d-0012-4a00-8000-000000000012
# ╠═1a2b3c4d-0013-4a00-8000-000000000013
# ╠═1a2b3c4d-0014-4a00-8000-000000000014
# ╟─1a2b3c4d-0015-4a00-8000-000000000015
# ╠═1a2b3c4d-0016-4a00-8000-000000000016
# ╠═1a2b3c4d-0017-4a00-8000-000000000017
# ╟─1a2b3c4d-0018-4a00-8000-000000000018
# ╠═1a2b3c4d-0019-4a00-8000-000000000019
# ╠═1a2b3c4d-0020-4a00-8000-000000000020
# ╟─1a2b3c4d-0021-4a00-8000-000000000021
# ╠═1a2b3c4d-0022-4a00-8000-000000000022
# ╟─1a2b3c4d-0023-4a00-8000-000000000023
# ╠═1a2b3c4d-0024-4a00-8000-000000000024
# ╠═1a2b3c4d-0025-4a00-8000-000000000025
# ╠═1a2b3c4d-0026-4a00-8000-000000000026
# ╠═1a2b3c4d-0027-4a00-8000-000000000027
# ╠═1a2b3c4d-0028-4a00-8000-000000000028
# ╠═1a2b3c4d-0029-4a00-8000-000000000029

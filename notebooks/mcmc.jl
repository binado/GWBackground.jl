### A Pluto.jl notebook ###
# v1.0.1

using Markdown
using InteractiveUtils

# ╔═╡ 8f3a2c1d-4e5b-4a6c-9d0e-1f2a3b4c5d6e
md"""
# Cosmological parameter inference with the astrophysical GWB

In this notebook, we perform Bayesian inference on the cosmological and astrophysical parameters that play into the gravitational-wave background of stellar-mass compact binary coalescences (CBCs) such as neutron stars or black holes.

This notebook is the only MCMC entry point and reads no configuration file: every setting lives in the configuration cell below.

!!! note "Catalog"
    The reference catalog is 2^19 (524,288) face-on BNS-like sources drawn from a COBA-like population via Owen-scrambled Sobol sampling with a uniform mass pair and waveforms from `IMRPhenomXAS` on a 5–200 Hz grid. Tidal deformabilities and inclination are omitted from the draw: the generator has no tides and the catalog is face-on. The merger rate is still a constant `R₀`; swap in a redshift-dependent law such as `MadauDickinson()` for a physical population.
"""

# ╔═╡ 9a4b3c2d-5f6e-4b7a-8c1d-2e3f4a5b6c7d
begin
    num_threads = Base.Threads.nthreads()
    print(num_threads)
end

# ╔═╡ a1b2c3d4-e5f6-4a7b-8c9d-0e1f2a3b4c5d
md"""
## Catalog model

The spectrum solves a `CBCBackgroundSpectrumProblem` with the `MonteCarlo` algorithm, which averages a face-on `ReferenceIntensityCatalog`. It is scored by
`gwbackground_turing_model` via a Gaussian family from `distribution(estimator, merger_rate, algorithm; shot_noise = ShotNoise.None())`. The `CrossCorrelationEstimator` holds the network, frequency grid and exposure. The catalog is face-on, so the prediction applies the `2/5` inclination average itself and there is no average mode to choose.

Hyperparameter *names* are declared by the prior `@model` in the sampling cell, whose `~` sites fix the variable creation order. Fixing a hyperparameter is Turing conditioning (`model | fixed`), so the chain carries exactly the sampled variables.
"""

# ╔═╡ 6e5d4c3b-2a1f-4e0d-9c8b-7a6f5e4d3c2b
begin
    # Source-frame merger rate that does not evolve with redshift, in Gpc⁻³ yr⁻¹.
    struct ConstantRate <: AbstractSourceFrameDensity end
    GWDistributions.source_frame_density(::ConstantRate, z::Real, Λ) = Λ.R₀
end

# ╔═╡ b2c3d4e5-f6a7-4b8c-9d0e-1f2a3b4c5d6e
md"""
## Configuration

Edit runtime settings here: detectors, observation time, fiducials, `hyperprior`, `sample_only`, sampler (`nsamples`, `nadapts`, `ad_backend`, `nchains`), output paths, and `DEBUG`.
"""

# ╔═╡ c3d4e5f6-a7b8-4c9d-0e1f-2a3b4c5d6e7f
begin
    DEBUG = false
    @info debug = DEBUG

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

    _repo_root = normpath(joinpath((@__DIR__), ".."))

    network = Network([:S1, :R1, :C1]) # default sensitivities; ET sites use ET_COBA_15km
    sample_only = (:H₀,)

    seed = 42
    @info "seeding RNG" rng_seed = seed
    Random.seed!(seed)

    local_merger_rate = 161.0 # Matches COBA simulations

    # Reference catalog: COBA source-frame population, IMRPhenomXAS waveforms.
    num_sources = 2^19 # power of two for Sobol
    catalog_sampler = QuasiMonteCarlo.SobolSample(; R = QuasiMonteCarlo.OwenScramble(;
        base = 2,
        rng = MersenneTwister(seed),
    ))
    catalog_frequencies = range(5.0, 200.0; step = 0.5)
    source_mass_range = (low = 1.0, high = 2.5) # uniform ordered pair, solar masses
    reference_redshift = 0.05
    maximum_redshift = 4.0
    observation_time = 1.0 # Julian years, analysed as one effective segment

    output_dir = joinpath(_repo_root, "chains")
    output_prefix = "chains"

    sampler = (
        nsamples = 3000,
        nadapts = 3000,
        target_acceptance = 0.9,
        ad_backend = "ForwardDiff", # or "Enzyme"
        nchains = 0,
    )

    # The local merger rate R₀ (Gpc^-3 yr^-1) is an ordinary hyperparameter read as
    # `Λ.R₀`. It is pinned at its fiducial by conditioning unless named in `sample_only`.
    fiducials = (; H₀ = 67.66, Ωₘ = 0.3096, R₀ = local_merger_rate)

    # The prior declares every hyperparameter the catalog model reads.
    hyperprior = (
        H₀ = Uniform(20.0, 140.0),
        Ωₘ = Uniform(0.05, 0.95),
        R₀ = Uniform(10.0, 1000.0),
    )
    unknown = setdiff(sample_only, keys(hyperprior))
    isempty(unknown) ||
        throw(ArgumentError("sample_only names unknown hyperparameters: $(unknown)"))

    nchains = sampler.nchains > 0 ? sampler.nchains : num_threads
end

# ╔═╡ 3d7e6f5a-8c9b-4e0d-1f4a-5b6c7d8e9f0a
begin
    if nchains != num_threads
        @warn "nchains differs from Base.Threads.nthreads()" nchains num_threads
    end

    @info "building reference catalog" detectors = join(network.names, ",")
    # Observed band. The catalog band must cover it redshifted over the window; the
    # tail beyond `catalog_frequencies` (high z) truncates to zero by design.
    frequencies = range(20.0; step = 4.0, length = 16)
    fiducial_cosmology = FlatLCDM(fiducials.H₀, fiducials.Ωₘ)
    spin = UniformAlignedSpin(; a_max = 0.05)
    population = Population(
        OrderedUniformSourceMassPair(; source_mass_range...);
        spin_1z = spin,
        spin_2z = spin,
    )
    draws = QuasiMonteCarlo.sample(num_sources, population, catalog_sampler)
    # COBA tides and inclination are omitted (no tides; face-on catalog).
    generator = IMRPhenomXAS(;
        minimum_frequency = first(catalog_frequencies),
        reference_frequency = 50.0,
    )
    reference = ReferenceIntensityCatalog(
        catalog_frequencies,
        generator,
        draws;
        proposal = population,
        reference_redshift,
        cosmology = fiducial_cosmology,
    )
    merger_rate = ConstantRate()
    algorithm = MonteCarlo(
        reference;
        num_redshift_nodes = 16,
        minimum_redshift = reference_redshift,
        maximum_redshift,
    )
    estimator = CrossCorrelationEstimator(
        network,
        frequencies;
        num_segments = 1,
        segment_duration = year_to_second(observation_time),
    )
    family = distribution(estimator, merger_rate, algorithm; shot_noise = ShotNoise.None())
    signal = expected_cross_correlation(family, fiducials)
    eff_psd = effective_psd(network, frequencies)
    @info "reference catalog built" n_frequency_bins = length(frequencies) n_sources = size(
        reference.intensity,
        2,
    )

    mkpath(output_dir)
    timestamp = format(now(), "yyyymmdd-HHMMSS")
    det_suffix = join(network.names, ",")
    params_suffix = join(sample_only, "-")
    base = "$(output_prefix)-$(params_suffix)-det=$(det_suffix)-seed$(seed)-$(timestamp)"
    output_nc = joinpath(output_dir, "$base.nc")

    nothing
end

# ╔═╡ c2627b5e-b9f4-4535-b0c3-69ce8b2a696c
md"""
## Visualizing ``\Omega_{\mathrm{GW}}``

In the cells below, we plot ``\Omega_{\mathrm{GW}}(f)`` as a function of the frequency ``f`` for the fiducial values of the parameters ``\Lambda``.
"""

# ╔═╡ d4e5f6a7-b8c9-4d0e-1f2a-3b4c5d6e7f8a
function plot_fiducial_omega_gw(
    merger_rate,
    algorithm,
    fiducials,
    frequencies,
    eff_psd,
    observation_time,
)
    Sh0 = solve(
        CBCBackgroundSpectrumProblem(merger_rate, frequencies),
        algorithm;
        Λ = fiducials,
    )
    f = frequencies
    df = frequency_bin_width(f)
    ρ = snr(Sh0, eff_psd, observation_time, df)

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
        label = @sprintf "SNR = %.1f" ρ
        lines!(ax, fm, Ωgw_pos; label = label)
        axislegend(ax; position = :rt)
    end
    return fig
end

# ╔═╡ 5f9a8b7c-0e1d-4a2f-3b6c-7d8e9f0a1b2c
plot_fiducial_omega_gw(
    merger_rate,
    algorithm,
    fiducials,
    frequencies,
    eff_psd,
    estimator.observation_time,
)

# ╔═╡ ccf43d43-7f31-41e9-85db-12842561973c
md"""
## Running the MCMC
"""

# ╔═╡ 7b1c0d9e-2f3a-4c4b-5d6e-7f8a9b0c1d2e
begin
    initial_params = fill(InitFromPrior(), nchains)
    adtype = resolve_adtype(sampler.ad_backend)

    @info "starting NUTS" nadapts = sampler.nadapts nsamples = sampler.nsamples target_acceptance = sampler.target_acceptance ad_backend = sampler.ad_backend sample_only
    # The prior model declares every hyperparameter name; fixing one is conditioning
    # (`model | fixed`), so the chain carries exactly the sampled variables by
    # construction. `R₀` is pinned at its fiducial unless named in `sample_only`.
    sampled_prior = NamedTuple{Tuple(sample_only)}(hyperprior)
    @model function catalog_prior(dists)
        H₀ ~ dists.H₀
        Ωₘ ~ dists.Ωₘ
        R₀ ~ dists.R₀
        return (; H₀, Ωₘ, R₀)
    end
    prior_model = catalog_prior(hyperprior)
    fixed = Base.structdiff(fiducials, sampled_prior)
    ℒ = likelihood(family, signal)
    turing_model = gwbackground_turing_model(ℒ, prior_model) | fixed
    nuts = Turing.NUTS(
        sampler.nadapts,
        sampler.target_acceptance;
        metricT = AdvancedHMC.DenseEuclideanMetric,
        adtype = adtype,
    )
    chain = if DEBUG
        @info "MCMC skipped for debugging"
        nothing
    else
        sampled_chain = sample(
            turing_model,
            nuts,
            MCMCThreads(),
            sampler.nsamples,
            nchains;
            progress = true,
            save_state = false,
            chain_type = VNChain,
            initial_params = initial_params,
        )
        @info "NUTS finished" chain_size = size(sampled_chain)
        sampled_chain
    end
    chain
end

# ╔═╡ 8c2d1e0f-3a4b-4c5d-6e7f-8a9b0c1d2e3f
md"""
## Saving the chains to an output file
"""

# ╔═╡ 9d3e2f1a-4b5c-4d6e-7f8a-9b0c1d2e3f4a
begin
    if chain !== nothing
        @info "writing chain to netCDF" path = output_nc
        idata = InferenceObjects.convert_to_inference_data(chain)
        InferenceObjects.to_netcdf(idata, output_nc)
        @info "done"
    else
        @info "skipping netCDF save (no chain; DEBUG mode)"
    end
end

# ╔═╡ 0e4f3a2b-5c6d-4e7f-8a9b-0c1d2e3f4a5b
md"""
## Diagnostic plots
"""

# ╔═╡ 1f5a4b3c-6d7e-4f8a-9b0c-1d2e3f4a5b6c
chain === nothing ? md"No chain (DEBUG mode)." : summarystats(chain)

# ╔═╡ 2a6b5c4d-7e8f-4a9b-0c1d-2e3f4a5b6c7d
chain === nothing ? nothing : FlexiChains.mtraceplot(chain)

# ╔═╡ 3b7c6d5e-8f9a-4b0c-1d2e-3f4a5b6c7d8e
if chain !== nothing
    n_draws = size(chain, 1)
    autocor_maxlag = min(100, max(1, n_draws - 1))
    FlexiChains.mautocorplot(chain; lags = 1:autocor_maxlag)
end

# ╔═╡ 4c8d7e6f-9a0b-4c1d-2e3f-4a5b6c7d8e9f
if chain !== nothing
    chain_params = FlexiChains.parameters(chain)
    fig = if length(chain_params) >= 2
        pairplot(chain)
    else
        Makie.density(chain)
    end
    fig
end

# ╔═╡ 2c6d5e4f-7b8a-4d9c-0e3f-4a5b6c7d8e9f
nothing

# ╔═╡ 1b5c4d3e-6a7f-4c8b-9d2e-3f4a5b6c7d8e
begin
    import Pkg
    Pkg.activate(@__DIR__)
    Pkg.instantiate()
    using GWBackground
    using FrequencyDomainWaveforms: IMRPhenomXAS
    using Hubble: FlatLCDM
    using GWBackground:
        CBCBackgroundSpectrumProblem,
        CrossCorrelationEstimator,
        MonteCarlo,
        Network,
        ReferenceIntensityCatalog,
        ShotNoise,
        distribution,
        effective_psd,
        expected_cross_correlation,
        gwbackground_turing_model,
        likelihood,
        solve,
        Ωgw
    using GWDistributions:
        AbstractSourceFrameDensity,
        GWDistributions,
        OrderedUniformSourceMassPair,
        Population,
        UniformAlignedSpin,
        year_to_second
    using Distributions: Uniform
    using InferenceObjects: InferenceObjects
    # `to_netcdf` lives in InferenceObjects' NCDatasets extension, which only
    # activates when NCDatasets is loaded.
    # fatou-ignore unused-import: side-effect import that activates the extension
    using NCDatasets: NCDatasets
    using Turing
    using AdvancedHMC
    using ADTypes
    using Enzyme
    import QuasiMonteCarlo
    using Random
    using Logging
    using FlexiChains
    using FlexiChains: VNChain
    using PairPlots
    using CairoMakie
    using LaTeXStrings
    using Dates: format, now
    using Printf
    using LinearAlgebra: BLAS
    BLAS.set_num_threads(1)
end

# ╔═╡ Cell order:
# ╠═8f3a2c1d-4e5b-4a6c-9d0e-1f2a3b4c5d6e
# ╠═9a4b3c2d-5f6e-4b7a-8c1d-2e3f4a5b6c7d
# ╠═1b5c4d3e-6a7f-4c8b-9d2e-3f4a5b6c7d8e
# ╠═a1b2c3d4-e5f6-4a7b-8c9d-0e1f2a3b4c5d
# ╠═2c6d5e4f-7b8a-4d9c-0e3f-4a5b6c7d8e9f
# ╠═6e5d4c3b-2a1f-4e0d-9c8b-7a6f5e4d3c2b
# ╟─b2c3d4e5-f6a7-4b8c-9d0e-1f2a3b4c5d6e
# ╠═c3d4e5f6-a7b8-4c9d-0e1f-2a3b4c5d6e7f
# ╠═3d7e6f5a-8c9b-4e0d-1f4a-5b6c7d8e9f0a
# ╠═c2627b5e-b9f4-4535-b0c3-69ce8b2a696c
# ╠═d4e5f6a7-b8c9-4d0e-1f2a-3b4c5d6e7f8a
# ╠═5f9a8b7c-0e1d-4a2f-3b6c-7d8e9f0a1b2c
# ╠═ccf43d43-7f31-41e9-85db-12842561973c
# ╠═7b1c0d9e-2f3a-4c4b-5d6e-7f8a9b0c1d2e
# ╠═8c2d1e0f-3a4b-4c5d-6e7f-8a9b0c1d2e3f
# ╠═9d3e2f1a-4b5c-4d6e-7f8a-9b0c1d2e3f4a
# ╟─0e4f3a2b-5c6d-4e7f-8a9b-0c1d2e3f4a5b
# ╠═1f5a4b3c-6d7e-4f8a-9b0c-1d2e3f4a5b6c
# ╠═2a6b5c4d-7e8f-4a9b-0c1d-2e3f4a5b6c7d
# ╠═3b7c6d5e-8f9a-4b0c-1d2e-3f4a5b6c7d8e
# ╠═4c8d7e6f-9a0b-4c1d-2e3f-4a5b6c7d8e9f

"""
    GWBackground

Astrophysical stochastic gravitational-wave background modeling: reference catalogs,
redshift grids, detector networks, spectral-density models, Gaussian likelihoods, and
optional Turing inference.

Production catalogs are [`ReferenceIntensityCatalog`](@ref)s built from `FrequencyDomainWaveforms`
and scored through [`CompactBinaryBackground`](@ref). A [`CrossCorrelationEstimator`](@ref)
defines the observing setup shared by [`project_background`](@ref) (segmented compact-binary
events), [`simulation`](@ref) (fixed spectra) and [`distribution`](@ref).
Inference state is a flat hyperparameter `NamedTuple`.
"""
module GWBackground

using SpheriCart: SphericalHarmonics
using StaticArrays: SVector
using Bessels: sphericalbesselj
using Distributions
using DynamicQuantities:
    @u_str,
    @us_str,
    AbstractQuantity,
    AbstractRealQuantity,
    Constants,
    uconvert,
    uexpand,
    ustrip
import Distributions: loglikelihood
using FastGaussQuadrature: gausslegendre
using LinearAlgebra
using PDMats: PDMat
using Random
using AbstractWaveforms: polarizations, polarizations!, supports_tides
import AbstractWaveforms: waveform_parameters
using FrequencyDomainWaveforms: AbstractWaveformGenerator, FrequencyDomain
using GWDetectors: Detector, antenna_pattern, detector_tensor, time_delay_from_geocenter
import GWDetectors
using GWNoise: TabulatedPSD, psd
using GWDistributions
using GWSourceParameters: source_parameters
using StructArrays: StructArray, StructArrays, StructVector
# `total_merger_rate` gains a `CompactBinaryBackground` method, so it is re-exported as model API.
import GWDistributions: total_merger_rate
using Hubble

include("redshift.jl")
include("units.jl")
include("constants.jl")
include("frequency.jl")
include("waveform.jl")
include("spectral_density.jl")
include("moments.jl")
include("catalog/reference.jl")
include("detector/network.jl")
include("detector/overlap.jl")
include("detector/stokes.jl")
include("detector/effective_psd.jl")
include("detector/observation.jl")
include("inspiral.jl")
include("estimator.jl")
include("simulation.jl")
include("snr.jl")
include("shot_noise.jl")
include("projected_shot_noise.jl")
include("cross_correlation.jl")
include("likelihood.jl")
include("compressed_likelihood.jl")

@doc raw"""
    gwbackground_turing_model(ℒ, prior_model)

Construct a Turing `@model` from a bound cross-correlation likelihood `ℒ` (created by
[`likelihood`](@ref)) and a caller-supplied `prior_model` returning a hyperparameter
`NamedTuple` `Λ`.

For catalog backgrounds ([`CompactBinaryBackground`](@ref)), evaluations record the derived
sites `total_merger_rate` and `importance_relative_ess` when available.

The normalized log likelihood is accumulated directly via `Turing.@addlogprob!` without an
explicit `data ~ ...` observed site. For predictive workflows, sample the counted pair-major
vector from `family(Λ)` for a family from [`distribution`](@ref), or obtain a full
[`CrossCorrelationMeasurement`](@ref) on the same [`CrossCorrelationEstimator`](@ref) with
[`project_background`](@ref) or `rand(rng, experiment)` from a [`simulation`](@ref).

Load `Turing` to activate this extension.
""" function gwbackground_turing_model end

# Catalog I/O
export ReferenceIntensityCatalog,
    CrossCorrelationEstimator,
    AbstractBackground,
    CompactBinaryBackground,
    AbstractWeighting,
    UniformWeights,
    Reweighting,
    BackgroundMoments,
    background_moments,
    phinney_kernel,
    propagation_distance_ratio,
    with_luminosity_distance,
    relative_ess,
    total_merger_rate,
    intensity_second_moment,
    importance_relative_ess,
    network_spectral_density_estimator,
    InspiralBackground,
    uniform_cumulative_mass_moment,
    uniform_prior_mass_moments,
    CrossCorrelationMeasurement,
    project_background,
    FixedSpectrumInjection,
    simulation,
    draw_num_events_per_segment,
    split_events_into_segments,
    simulate_cbc_background_data

# Detector network. Detector geometry is GWDetectors.Detector and noise curves are
# GWNoise.TabulatedPSD; the overlap comes from the response tensors, so elevation and
# arm tilt enter. effective_psd is the network S_eff in Hz⁻¹.
export Network,
    isotropic_overlap_reduction_function,
    overlap_reduction_function,
    pairwise_overlap_reduction_function,
    NORMALIZED_ORF_SCALE,
    stokes_overlap_reduction_functions,
    select_network,
    detector_pairs,
    effective_psd,
    gaussian_bin_scale,
    cross_correlation_standard_deviation,
    network_cross_power_std,
    frequency_bin_width,
    frequencies

# Redshift grid
export DEFAULT_Z_GRID

# Spectral density
export spectral_density,
    inner_product,
    spectral_snr_squared,
    spectral_snr,
    per_bin_snr_squared,
    Ωgw,
    characteristic_strain,
    characteristic_noise

# Waveforms. The generators live in FrequencyDomainWaveforms; this package stores
# the face-on intensity and the tidal-parameter hook.
export intensity, supports_tidal_parameters, waveform_parameters

# Constants and frequency grids
export SPEED_OF_LIGHT,
    GRAVITATIONAL_CONSTANT,
    SOLAR_MASS,
    SOLAR_MASS_IN_SECONDS,
    PARSEC,
    MEGAPARSEC,
    ISCO_ALPHA,
    INCLINATION_MEAN,
    INCLINATION_RAW_SECOND_MOMENT,
    AbstractFrequencySpacing,
    LinearSpacing,
    frequency_grid,
    bin_widths

# Gaussian likelihoods and Turing inference
export ShotNoise,
    expected_cross_correlation,
    cross_correlation_vector,
    analysis_mask,
    covariance,
    covariance_components,
    shot_noise_components,
    distribution,
    amplitude_weights,
    amplitude_estimate,
    amplitude_variance,
    likelihood,
    loglikelihood,
    gwbackground_turing_model

end

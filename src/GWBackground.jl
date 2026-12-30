"""
    GWBackground

Astrophysical stochastic gravitational-wave background modeling: reference catalogs,
redshift grids, detector networks, spectral-density models, Gaussian likelihoods, and
optional Turing inference.

Production catalogs are [`ReferenceIntensityCatalog`](@ref)s built from a frequency-domain
generator of `AbstractWaveforms` with an [`inclination`](@ref) model and evaluated by
solving a [`CBCBackgroundSpectrumProblem`](@ref) or
[`CBCBackgroundMomentsProblem`](@ref) with [`MonteCarlo`](@ref) or
[`ImportanceSampling`](@ref). A [`CrossCorrelationEstimator`](@ref)
defines the observing setup shared by [`project_background`](@ref) (segmented compact-binary
events) and [`distribution`](@ref).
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
using AbstractWaveforms:
    AbstractWaveformGenerator,
    AlignedSpinQuadrupolarWaveformGenerator,
    FrequencyDomain,
    polarizations,
    polarizations!
using GWDetectors: Detector, antenna_pattern, detector_tensor, project!
import GWDetectors
using GWNoise: GaussianNoise, InterpolatedPSD
using GWDistributions
using GWSourceParameters: CBCParameters, Catalog
using StructArrays: StructArray, StructArrays, StructVector
using CommonSolve: CommonSolve, init, solve
using Hubble

include("redshift.jl")
include("units.jl")
include("constants.jl")
include("frequency.jl")
include("waveform.jl")
include("inclination.jl")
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
include("plotting.jl")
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

With a catalog algorithm ([`MonteCarlo`](@ref) or [`ImportanceSampling`](@ref)), evaluations
record the derived sites `observer_merger_rate` (Hz) and `importance_relative_ess`.

The normalized log likelihood is accumulated directly via `DynamicPPL.@addlogprob!` without an
explicit `data ~ ...` observed site. For predictive workflows, sample the counted pair-major
vector from `family(Λ)` for a family from [`distribution`](@ref), or obtain a full
[`CrossCorrelationMeasurement`](@ref) on the same [`CrossCorrelationEstimator`](@ref) with
[`project_background`](@ref).

Load `Turing` or `DynamicPPL` to activate this extension.
""" function gwbackground_turing_model end

# Catalogs, prediction problems and observations
export ReferenceIntensityCatalog,
    QuadrupolarInclination,
    CrossCorrelationEstimator,
    CBCBackgroundSpectrumProblem,
    CBCBackgroundMomentsProblem,
    BackgroundMoments,
    MonteCarlo,
    ImportanceSampling,
    InspiralApproximation,
    init,
    solve,
    phinney_kernel,
    with_luminosity_distance,
    relative_ess,
    network_spectral_density_estimator,
    uniform_cumulative_mass_moment,
    uniform_prior_mass_moments,
    CrossCorrelationMeasurement,
    project_background,
    draw_num_events_per_segment,
    split_events_into_segments,
    simulate

# Detector network. Detector geometry is GWDetectors.Detector and noise curves are
# GWNoise.InterpolatedPSD; the overlap comes from the response tensors, so elevation and
# arm tilt enter. effective_psd is the network S_eff in Hz⁻¹.
export Network,
    orf,
    Stokes,
    NORMALIZED_ORF_SCALE,
    select_network,
    detector_pairs,
    effective_psd,
    pair_correlation_uncertainty,
    spectrum_uncertainty,
    frequency_bin_width,
    frequencies

# Plots, with methods in the Makie extension
export spectrumplot, spectrumplot!, orfplot, orfplot!, measurementplot, measurementplot!

# Redshift grid
export DEFAULT_Z_GRID

# Spectral density
export inner_product,
    snr²,
    snr,
    snr²_per_bin,
    Ωgw,
    characteristic_strain,
    characteristic_noise

# Waveforms. The caller picks a generator from any waveform package; this package
# stores the face-on intensity.
export intensity

# Constants and frequency grids
export SPEED_OF_LIGHT,
    GRAVITATIONAL_CONSTANT,
    SOLAR_MASS,
    SOLAR_MASS_IN_SECONDS,
    PARSEC,
    MEGAPARSEC,
    ISCO_ALPHA,
    AbstractFrequencySpacing,
    LinearSpacing,
    frequency_grid,
    bin_widths

# Isotropic averages: documented API that `using` does not bring into scope
public ISOTROPIC_DETECTOR_RESPONSE, inclination, inclination_moments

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

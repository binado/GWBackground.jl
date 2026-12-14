"""Gaussian detector-pair observation models and optional Turing inference."""
module GWBackgroundInference

using Distributions: Distributions, ContinuousMultivariateDistribution, MvNormal
using LinearAlgebra
using PDMats: PDMat
using Random: AbstractRNG
using GWBackground:
    GWBackground,
    AbstractBackgroundModel,
    CatalogModel,
    BackgroundMoments,
    INCLINATION_MEAN,
    INCLINATION_RAW_SECOND_MOMENT,
    NORMALIZED_ORF_SCALE,
    Network,
    SkySample,
    detector_pairs,
    background_moments,
    stokes_overlap_reduction_functions,
    overlap_reduction_function,
    pair_cross_power_std
using GWDistributions: year_to_second

include("likelihood.jl")
include("projected_shot_noise.jl")
include("compressed_likelihood.jl")

@doc raw"""
    gwbackground_turing_model(model, obs, data, prior_model)

Turing model for a pair-major data vector and a caller-supplied hyperprior.
Catalog evaluations record `total_merger_rate` and `importance_relative_ess`.
For a uniform catalog with detector-only, fixed, or projected noise, the observed data
and mean response are compressed once when constructing the model, and the compressed
score contributes to the log likelihood directly, without a separate `data` site. See
the "Noise models" page of the user guide for the derivation and its conditions.
Load Turing to activate this extension.
""" function gwbackground_turing_model end

export AbstractNoiseModel,
    DetectorNoise,
    DetectorAndShotNoise,
    PopulationDependentShotNoise,
    FixedShotNoise,
    ShotNoise,
    fix_shot_noise,
    observation_vector,
    analysis_mask,
    BackgroundMoments,
    background_moments,
    mean_cross_power,
    covariance,
    covariance_components,
    distribution,
    amplitude_weights,
    amplitude_estimate,
    amplitude_variance,
    gwbackground_turing_model

end

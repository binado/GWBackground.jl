"""Gaussian detector-pair observation models and optional Turing inference."""
module GWBackgroundInference

using Distributions: Distributions, AbstractMvNormal, MvNormal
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
For a uniform catalog with detector-only, fixed, or projected noise, compress the
observed data and mean response once when constructing the model. The compressed
score contributes to the model's log likelihood directly, without a separate
`data` observation site.

Let ``a`` be the redshift quadrature weights and ``F`` the matrix of mean
responses, so the proposal mean is ``Fa``. For detector-only and fixed noise,
``d`` and ``F`` are whitened by the covariance factor ``L``. A thin QR
``L^{-1}F = Q_1 R`` gives the squared residual norm

```math
\lVert Q_1^{\mathsf{T}}L^{-1}d - Ra \rVert^2
+ \lVert Q_2^{\mathsf{T}}L^{-1}d \rVert^2,
```

where ``[Q_1\;Q_2]`` is orthogonal and the last term is constant.
Projected shot noise applies the same compression in the complement of the
retained modes and uses the proposal's reduced covariance within those modes.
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

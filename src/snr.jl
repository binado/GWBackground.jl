"""
    snr(Sₕ, estimator::CrossCorrelationEstimator) -> Real
    snr(Sₕ, σ) -> Real

Matched-filter signal-to-noise ratio of the strain spectral density `Sₕ` in Hz⁻¹ for diagonal
Gaussian noise with standard deviations `σ`, the Euclidean norm of `Sₕ ./ σ`:

``\\mathrm{SNR}^2 = \\sum_i S_{h, i}^2 / \\sigma_i^2 = 2 T \\Delta f \\sum_i S_{h, i}^2 / S_{\\mathrm{eff}, i}^2``.

The `estimator` form takes `σ` from [`spectrum_uncertainty`](@ref)`(estimator)`, with `Sₕ` on
[`frequencies`](@ref)`(estimator)`. The terms of the sum, `abs2.(Sₕ ./ σ)`, are the squared SNR
per bin.
"""
function snr(Sₕ::AbstractVector{<:Real}, σ::AbstractVector{<:Real})
    # Broadcasting alone would accept a vector of length one.
    length(Sₕ) == length(σ) ||
        throw(DimensionMismatch(
            "the spectrum has $(length(Sₕ)) bins, but the noise has $(length(σ))",
        ))
    return norm(Sₕ ./ σ)
end

snr(Sₕ::AbstractVector{<:Real}, e::CrossCorrelationEstimator) = snr(
    Sₕ,
    spectrum_uncertainty(e),
)

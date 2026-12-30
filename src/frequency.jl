"""How a frequency axis is spaced. Add a spacing by defining `frequency_grid` on a subtype."""
abstract type AbstractFrequencySpacing end

"""Uniform spacing in frequency. The default for [`frequency_grid`](@ref)."""
struct LinearSpacing <: AbstractFrequencySpacing end

"""
    frequency_grid([spacing], minimum_frequency, maximum_frequency, n_frequencies) -> Vector{Float64}

`n_frequencies` points from `minimum_frequency` to `maximum_frequency` inclusive.
`spacing` defaults to [`LinearSpacing`](@ref).
"""
function frequency_grid(
    minimum_frequency::Real,
    maximum_frequency::Real,
    n_frequencies::Integer,
)
    return frequency_grid(
        LinearSpacing(),
        minimum_frequency,
        maximum_frequency,
        n_frequencies,
    )
end

function frequency_grid(
    ::LinearSpacing,
    minimum_frequency::Real,
    maximum_frequency::Real,
    n_frequencies::Integer,
)
    _check_frequency_grid(minimum_frequency, maximum_frequency, n_frequencies)
    return collect(range(
        Float64(minimum_frequency),
        Float64(maximum_frequency);
        length = n_frequencies,
    ))
end

function _check_frequency_grid(minimum_frequency, maximum_frequency, n_frequencies)
    n_frequencies >= 2 || throw(ArgumentError("n_frequencies must be at least 2"))
    minimum_frequency < maximum_frequency ||
        throw(ArgumentError("minimum_frequency must be less than maximum_frequency"))
    return nothing
end

"""
    bin_widths(frequencies) -> Vector{Float64}

Halfway-between-samples bin widths. Interior edges sit at the midpoints of adjacent
frequencies; the first and last edges extend by the adjacent half-interval, so a uniform
grid of spacing `Δf` returns that spacing in every bin, including the ends. Uneven
grids are allowed. This is the width used by per-bin SNR. [`frequency_bin_width`](@ref)
still requires a single spacing for [`pair_correlation_uncertainty`](@ref).
"""
function bin_widths(frequencies::AbstractVector{<:Real})
    n = length(frequencies)
    n >= 2 || throw(ArgumentError("at least two frequencies are required"))
    f = collect(Float64, frequencies)
    for k in 2:n
        f[k] > f[k - 1] || throw(ArgumentError("frequencies must be strictly increasing"))
    end
    edges = Vector{Float64}(undef, n + 1)
    @inbounds for i in 2:n
        edges[i] = 0.5 * (f[i - 1] + f[i])
    end
    edges[1] = f[1] - (edges[2] - f[1])
    edges[n + 1] = f[n] + (f[n] - edges[n])
    return edges[2:end] .- edges[1:(end - 1)]
end

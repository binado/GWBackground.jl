"""
    inner_product(a, b, Sₑ, T, Δf) -> Real

Discrete frequency-domain inner product ``\\langle a, b \\rangle`` for the diagonal Gaussian
noise model shared by [`snr²`](@ref) and [`pair_correlation_uncertainty`](@ref):

``\\langle a, b \\rangle = 2 T \\Delta f \\sum_i a_i b_i / S_{\\mathrm{eff}, i}^2 = \\sum_i a_i b_i / \\sigma_i^2``,

where ``\\sigma_i = S_{\\mathrm{eff}, i} / \\sqrt{2 T \\Delta f}``.

`a`, `b` and the network [`effective_psd`](@ref) `Sₑ` must have the same length. The
observation time `T` is in seconds (or a quantity) and the bin width `Δf` is in Hz, as from
[`frequency_bin_width`](@ref) on a uniform analysis grid.
"""
function inner_product(
    a::AbstractVector{<:Real},
    b::AbstractVector{<:Real},
    Sₑ::AbstractVector{<:Real},
    T::_RealOrQuantity,
    Δf::Real,
)
    return 2 * _seconds(T) * Δf * sum(a .* b ./ Sₑ.^2)
end

"""
    snr²(Sₕ, Sₑ, T, Δf) -> Real

Matched-filter **SNR²** ``\\langle S_h, S_h \\rangle`` of the strain spectral density `Sₕ` for a
diagonal Gaussian noise model; see [`inner_product`](@ref) for the arguments.
"""
snr²(
    Sₕ::AbstractVector{<:Real},
    Sₑ::AbstractVector{<:Real},
    T::_RealOrQuantity,
    Δf::Real,
) = inner_product(Sₕ, Sₕ, Sₑ, T, Δf)

"""
    snr(Sₕ, Sₑ, T, Δf) -> Real

Matched-filter signal-to-noise ratio, the square root of [`snr²`](@ref).
"""
snr(
    Sₕ::AbstractVector{<:Real},
    Sₑ::AbstractVector{<:Real},
    T::_RealOrQuantity,
    Δf::Real,
) = sqrt(snr²(Sₕ, Sₑ, T, Δf))

"""
    snr²_per_bin(Sₕ, Sₙ, T, Δf)

Per-bin ``2 T \\Delta f\\, S_h^2 / S_n^2``. `Sₙ` is the same quantity as
[`effective_psd`](@ref) (``S_n`` or ``S_{\\mathrm{eff}}``, Hz⁻¹). `Δf` is a scalar or a
vector from [`bin_widths`](@ref). `T` is in seconds (or a quantity). Summing this on a
uniform grid reproduces [`snr²`](@ref).
"""
function snr²_per_bin(
    Sₕ::AbstractArray{<:Real},
    Sₙ::AbstractArray{<:Real},
    T::_RealOrQuantity,
    Δf,
)
    t = _seconds(T)
    return @. 2 * t * Δf * Sₕ^2 / Sₙ^2
end

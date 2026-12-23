"""
    inner_product(a, b, effective_psd, observation_time, df) -> Real

Discrete frequency-domain inner product ``\\langle a, b \\rangle`` for the diagonal Gaussian
noise model shared by [`spectral_snr_squared`](@ref) and [`gaussian_bin_scale`](@ref):

``\\langle a, b \\rangle = 2 T \\Delta f \\sum_i a_i b_i / \\sigma_i^2``,

where ``\\sigma_i = \\mathrm{effective\\_psd}_i / \\sqrt{2 T \\Delta f}`` (equivalently
``\\langle a, b \\rangle = \\sum_i a_i b_i / (\\mathrm{effective\\_psd}_i^2 / (2 T \\Delta f))``).

Vectors `a`, `b`, and `effective_psd` must have the same length. `observation_time` is in
seconds (or a quantity), bin width ``\\Delta f =`` `df` is in Hz, and network [`effective_psd`](@ref) follows the
same convention as [`gaussian_bin_scale`](@ref) (use the same `df` as
[`frequency_bin_width`](@ref) on the analysis grid when binning is uniform).

With ``a = b`` equal to a strain spectral density ``S_h``, ``\\langle S_h, S_h \\rangle`` is
matched-filter **SNR²**; see [`spectral_snr_squared`](@ref).
"""
function inner_product(
    a::AbstractVector{<:Real},
    b::AbstractVector{<:Real},
    effective_psd::AbstractVector{<:Real},
    observation_time::_RealOrQuantity,
    df::Real,
)
    prefactor = 2 * _seconds(observation_time) * df
    return prefactor * sum(a .* b ./ effective_psd.^2)
end

"""
    spectral_snr_squared(spectral_density, effective_psd, observation_time, df) -> Real

Discrete matched-filter **SNR²** for a diagonal Gaussian noise model:

``\\mathrm{SNR}^2 = \\langle S_h, S_h \\rangle = \\sum_i S_{h,i}^2 / \\sigma_i^2``,

where ``S_{h,i}`` is the strain spectral density in bin ``i`` and

``\\sigma_i = \\mathrm{effective\\_psd}_i / \\sqrt{2 T \\Delta f}``,

with `observation_time` in seconds (or a quantity), frequency bin width ``\\Delta f =`` `df` in Hz, and
network [`effective_psd`](@ref) in the same convention as [`gaussian_bin_scale`](@ref) (its
per-bin scale matches this `σ` path when `df` is the same width used there, e.g. from
[`frequency_bin_width`](@ref) on the analysis frequency grid).

Implemented as [`inner_product`](@ref) with `a = b = spectral_density`.
"""
function spectral_snr_squared(
    spectral_density::AbstractVector{<:Real},
    effective_psd::AbstractVector{<:Real},
    observation_time::_RealOrQuantity,
    df::Real,
)
    return inner_product(
        spectral_density,
        spectral_density,
        effective_psd,
        observation_time,
        df,
    )
end

"""
    spectral_snr(spectral_density, effective_psd, observation_time, df) -> Real

``\\mathrm{SNR} = \\sqrt{\\mathrm{SNR}^2}`` with ``\\mathrm{SNR}^2`` from
[`spectral_snr_squared`](@ref).
"""
function spectral_snr(
    spectral_density::AbstractVector{<:Real},
    effective_psd::AbstractVector{<:Real},
    observation_time::_RealOrQuantity,
    df::Real,
)
    return sqrt(spectral_snr_squared(spectral_density, effective_psd, observation_time, df))
end

"""
    per_bin_snr_squared(spectral_density, noise, observation_time, Δf)

Per-bin ``2 T \\Delta f\\, S_h^2 / S_n^2``. `noise` is the same quantity as
[`effective_psd`](@ref) (``S_n`` or ``S_{\\mathrm{eff}}``, Hz⁻¹). `Δf` is a scalar or a
vector from [`bin_widths`](@ref). `observation_time` is in seconds (or a quantity). Summing this on a
uniform grid reproduces [`spectral_snr_squared`](@ref).
"""
function per_bin_snr_squared(
    spectral_density::AbstractArray{<:Real},
    noise::AbstractArray{<:Real},
    observation_time::_RealOrQuantity,
    Δf,
)
    T = _seconds(observation_time)
    return @. 2 * T * Δf * spectral_density^2 / noise^2
end

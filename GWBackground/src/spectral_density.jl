"""
    Ωgw(Sₕ, f, H₀)

Dimensionless gravitational-wave energy density per logarithmic frequency,

``\\Omega_{\\mathrm{GW}}(f) = \\frac{4\\pi^2}{3 H_0^2} f^3 S_h(f)``,

where `Sₕ` is the strain spectral density in Hz⁻¹, the solution of a
[`CBCBackgroundSpectrumProblem`](@ref),
and ``H_0`` is the Hubble constant.

`H₀` is a plain number in **km/s/Mpc** (matching hyperparameter `H₀` and `FlatLCDM`.`H₀`) or a
DynamicQuantities quantity with inverse-time dimensions.

`f` and `Sₕ` may be scalars or arrays; they broadcast together (e.g. same-length
vectors for one spectrum per frequency bin).
"""
function Ωgw(Sₕ, f, H₀::_RealOrQuantity)
    h₀ = _to_unit(H₀, _HUBBLE_UNIT) * _HUBBLE_UNIT_IN_HZ
    return @. 4π^2 / (3 * h₀^2) * f^3 * Sₕ
end

"""
    characteristic_strain(Sₕ, f)

``h_c(f) = \\sqrt{2 f S_h(f)}``.
"""
characteristic_strain(Sₕ, f) = @. sqrt(2 * f * Sₕ)

"""
    characteristic_noise(Sₙ, f, T)

``h_n(f) = \\sqrt{2 f S_n(f)} / (2 T f)^{1/4}``, with the observation time `T`
in seconds (or a quantity) and `Sₙ` the effective strain noise spectral density in Hz⁻¹.
"""
function characteristic_noise(Sₙ, f, T::_RealOrQuantity)
    t = _seconds(T)
    return @. sqrt(2 * f * Sₙ) / (2 * t * f)^0.25
end

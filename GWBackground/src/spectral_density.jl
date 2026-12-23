"""
    Ωgw(spectral_density, frequency, H₀)

Dimensionless gravitational-wave energy density per logarithmic frequency,

``\\Omega_{\\mathrm{GW}}(f) = \\frac{4\\pi^2}{3 H_0^2} f^3 S_h(f)``,

where ``S_h(f)`` is the strain spectral density (same units as [`spectral_density`](@ref)
on [`intensity`](@ref))
and ``H_0`` is the Hubble constant.

`H₀` is a plain number in **km/s/Mpc** (matching hyperparameter `H₀` and `FlatLCDM`.`H₀`) or a
DynamicQuantities quantity with inverse-time dimensions.

`frequency` and `spectral_density` may be scalars or arrays; they broadcast together (e.g. same-length
vectors for one spectrum per frequency bin).
"""
function Ωgw(spectral_density, frequency, H₀::_RealOrQuantity)
    h0_si = _to_unit(H₀, _HUBBLE_UNIT) * _HUBBLE_UNIT_IN_HZ
    pre = 4 * pi^2 / (3 * h0_si^2)
    return @. pre * frequency^3 * spectral_density
end

"""
    characteristic_strain(spectral_density, frequency)

``h_c(f) = \\sqrt{2 f S_h(f)}``.
"""
function characteristic_strain(spectral_density, frequency)
    return @. sqrt(2 * frequency * spectral_density)
end

"""
    characteristic_noise(noise, frequency, observation_time)

``h_n(f) = \\sqrt{2 f S_n(f)} / (2 T f)^{1/4}``, with `observation_time` in seconds
(or a quantity) and `noise` the effective strain noise spectral density in Hz⁻¹.
"""
function characteristic_noise(noise, frequency, observation_time::_RealOrQuantity)
    T = _seconds(observation_time)
    return @. sqrt(2 * frequency * noise) / (2 * T * frequency)^0.25
end

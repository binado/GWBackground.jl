const _FREQUENCY_UNIT = us"Hz"
const _MASS_UNIT = us"Constants.M_sun"

@doc raw"""
    pn_time_to_coalescence(f, m₁, m₂)

Time in seconds that a nonspinning binary takes from gravitational-wave frequency `f` in Hz
to coalescence, at second post-Newtonian order. `m₁` and `m₂` are detector-frame masses in
solar masses. Inputs may also be DynamicQuantities quantities. With ``v = (\pi M f)^{1/3}`` and ``\eta = m_1 m_2 / M^2``,

```math
u(f) = \frac{5M}{256\,\eta\,v^8}\left[1 + \left(\frac{743}{252} + \frac{11}{3}\eta\right)v^2
    - \frac{32\pi}{5}v^3
    + \left(\frac{3058673}{508032} + \frac{5429}{504}\eta + \frac{617}{72}\eta^2\right)v^4\right].
```

This inspiral expansion can become negative or nonmonotonic near merger. It has no merger
or ringdown prescription. Use a suitable timing model outside the inspiral regime.
This is ``-\Psi'(f)/2\pi`` for the TaylorF2 phase ``\Psi`` at the same order.
""" function pn_time_to_coalescence(f, m₁, m₂)
    f = _to_unit(f, _FREQUENCY_UNIT)
    m₁ = _to_unit(m₁, _MASS_UNIT)
    m₂ = _to_unit(m₂, _MASS_UNIT)
    f > 0 && m₁ > 0 && m₂ > 0 ||
        throw(ArgumentError("frequency and component masses must be positive"))
    M = (m₁ + m₂) * SOLAR_MASS_IN_SECONDS
    η = m₁ * m₂ / (m₁ + m₂)^2
    v = cbrt(π * M * f)
    series = evalpoly(
        v,
        (
            1.0,
            0.0,
            743 / 252 + 11 / 3 * η,
            -32π / 5,
            3058673 / 508032 + 5429 / 504 * η + 617 / 72 * η^2,
        ),
    )
    return 5 * M / (256 * η * v^8) * series
end

# Approximate all post-inspiral power as arriving at Schwarzschild ISCO.
function _isco_time(f, m₁, m₂)
    cutoff = ISCO_ALPHA / ((m₁ + m₂) * SOLAR_MASS_IN_SECONDS)
    f >= cutoff && return 0.0
    return pn_time_to_coalescence(f, m₁, m₂) - pn_time_to_coalescence(cutoff, m₁, m₂)
end

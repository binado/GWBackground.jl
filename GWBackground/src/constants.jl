# LALConstants.h literals (LAL >= 7). Tabulated, not derived, so inspiral amplitudes
# can match LAL. Hubble.jl uses the same parsec convention.

"""Speed of light in m/s."""
const SPEED_OF_LIGHT = 299792458.0

"""Newtonian constant in m³ kg⁻¹ s⁻² (LAL)."""
const GRAVITATIONAL_CONSTANT = 6.6743e-11

"""Solar mass in kg (LAL `MSUN_SI`)."""
const SOLAR_MASS = 1.988409870698050731911960804878414216e30

"""`G M_sun / c^3` in seconds (LAL `MTSUN_SI`)."""
const SOLAR_MASS_IN_SECONDS = 4.925490947641266978197229498498379006e-6

"""Parsec in meters (LAL `PC_SI`)."""
const PARSEC = 3.085677581491367278913937957796471611e16

"""Megaparsec in meters (`1e6 * PARSEC`)."""
const MEGAPARSEC = 1.0e6 * PARSEC

# H₀ in km/s/Mpc to inverse seconds, preserving numeric types for AD.
_hubble_constant_si(H₀::Real) = H₀ * 1000 / MEGAPARSEC

"""ISCO frequency coefficient `1 / (π 6^{3/2})`. `f_isco = ISCO_ALPHA / (M_det * MTSUN)`."""
const ISCO_ALPHA = 1 / (π * 6^1.5)

"""Inclination average of the face-on quadrupole factor, `⟨g⟩ = 2/5`."""
const INCLINATION_MEAN = 2 / 5

"""Raw second moment of that factor, `⟨g²⟩ = 71/315`, used by the shot-noise spectrum."""
const INCLINATION_RAW_SECOND_MOMENT = 71 / 315

# Plain SI values. The solar mass is the LAL literal (LALConstants.h, LAL >= 7) so inspiral
# amplitudes match LAL and the waveform generators; DynamicQuantities rounds it at 3.5e-10.
# The other constants agree with LAL to the last digit.

"""Speed of light in m/s."""
const SPEED_OF_LIGHT = ustrip(u"m/s", Constants.c)

"""Newtonian constant in m³ kg⁻¹ s⁻²."""
const GRAVITATIONAL_CONSTANT = ustrip(u"m^3/kg/s^2", Constants.G)

"""Solar mass in kg (LAL `MSUN_SI`)."""
const SOLAR_MASS = 1.988409870698050731911960804878414216e30

"""`G M_sun / c^3` in seconds (LAL `MTSUN_SI`)."""
const SOLAR_MASS_IN_SECONDS = ustrip(u"s", Constants.G * SOLAR_MASS * u"kg" / Constants.c^3)

"""Parsec in meters."""
const PARSEC = ustrip(u"m", Constants.pc)

"""Megaparsec in meters."""
const MEGAPARSEC = ustrip(u"m", Constants.Mpc)

# One km/s/Mpc in s⁻¹.
const _HUBBLE_UNIT_IN_HZ = ustrip(u"s^-1", u"km/s/Constants.Mpc")

# One merger Gpc⁻³ yr⁻¹ in Mpc⁻³ s⁻¹: rates are per Gpc³ and distances are in Mpc.
const _RATE_UNIT_IN_MPC3_HZ = ustrip(
    u"Constants.Mpc^-3 * s^-1",
    u"Constants.Gpc^-3 * yr^-1",
)

"""ISCO frequency coefficient `1 / (π 6^{3/2})`. `f_isco = ISCO_ALPHA / (M_det * MTSUN)`."""
const ISCO_ALPHA = 1 / (π * 6^1.5)

"""Inclination average of the face-on quadrupole factor, `⟨g⟩ = 2/5`."""
const MEAN_QUADRUPOLE_INTENSITY = 2 / 5

"""Raw second moment of that factor, `⟨g²⟩ = 71/315`, used by the shot-noise spectrum."""
const MEAN_SQUARED_QUADRUPOLE_INTENSITY = 71 / 315

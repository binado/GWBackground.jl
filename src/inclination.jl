# Inclination models: how the intensity of a source depends on its inclination, relative to
# face-on. A catalog stores its model, so predictions never assume one.

"""
    QuadrupolarInclination()

Inclination model of aligned-spin `(2, ±2)` radiation. The intensity at inclination `ι` is the
face-on intensity times `g(cos ι) = (1 + 6cos²ι + cos⁴ι)/8`, for isotropic orientations.
"""
struct QuadrupolarInclination end

"""
    inclination(generator)
    inclination(algorithm)

Inclination model of the radiation from a waveform generator, or of the catalog that an
algorithm averages. A generator without a method cannot build a
[`ReferenceIntensityCatalog`](@ref). To support another generator whose radiation is purely
aligned-spin `(2, ±2)`, add a method that returns [`QuadrupolarInclination`](@ref). A custom
algorithm needs a method only for shot noise.
"""
function inclination end

inclination(::AlignedSpinQuadrupolarWaveformGenerator) = QuadrupolarInclination()

"""
    inclination_moments(model) -> (; mean, mean_square, linear_weight, circular_weight)

Averages of an inclination model over isotropic orientations. `mean` and `mean_square` are the
raw moments `⟨g⟩` and `⟨g²⟩` of the intensity relative to face-on. `linear_weight` and
`circular_weight` multiply the `QQ + UU` and `VV` Stokes overlaps in the shot noise, relative
to `II`.
"""
function inclination_moments end

inclination_moments(::QuadrupolarInclination) = (;
    mean = 2 / 5,
    mean_square = 71 / 315,
    linear_weight = 1 / 71,
    circular_weight = 69 / 71,
)

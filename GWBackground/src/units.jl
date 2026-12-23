# Physical quantities are converted to plain numbers where they enter the package. Everything
# past that boundary works on plain numbers in the units below, which are also the units
# assumed for plain-number inputs.
const _TIME_UNIT = us"s"
const _HUBBLE_UNIT = us"km/s/Constants.Mpc"

const _Quantity = Union{AbstractQuantity, AbstractRealQuantity}
# `RealQuantity` is already a `Real`; `Quantity` is only a `Number`.
const _RealOrQuantity = Union{Real, AbstractQuantity}

# Plain numbers pass through, including `ForwardDiff.Dual`. `uconvert` allocates and throws a
# `DimensionError` for the wrong dimensions.
_to_unit(x, unit) = x
_to_unit(x::_Quantity, unit) = ustrip(uconvert(unit, uexpand(x)))

_seconds(t) = _to_unit(t, _TIME_UNIT)

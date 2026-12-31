# Time weighting of overlapping windowed segments. Segments start every stride `h`, in units of
# the segment duration, so the sum of their squared windows is periodic in time. Relative to its
# mean it is `G(t) = Σ_k c_k cis(2πk t / h)`, where `c_k` is the Fourier transform of the squared
# window at `k / h`, relative to `k = 0`.

const _HARMONIC_NODES = 4096
const _MAX_HARMONICS = 200

# Normalized transforms of the squared windows centered at 1/2. The common phase
# from shifting the origin disappears in the squared modulus.
_window_transform(::SineWindow, ν) = sinc(ν) + (sinc(ν - 1) + sinc(ν + 1)) / 2
_window_transform(::HannWindow, ν) = sinc(ν) +
    2 * (sinc(ν - 1) + sinc(ν + 1)) / 3 +
    (sinc(ν - 2) + sinc(ν + 2)) / 6

struct _OverlapWeight
    harmonics::Vector{Float64}
    stride::Float64
    noise_factor::Float64
end

function _fourier_weight(powers, stride, noise_factor)
    last = findlast(>(1.0e-7), powers)
    isnothing(last) && isapprox(noise_factor, 1) && return nothing
    return _OverlapWeight(powers[1:something(last, length(powers))], stride, noise_factor)
end

function _overlap_weight(window::Union{SineWindow, HannWindow}, stride)
    powers = [2abs2(_window_transform(window, k / stride)) for k in 1:_MAX_HARMONICS]
    return _fourier_weight(powers, stride, 1 + sum(powers))
end

# Fold onto one stride so the highest sampled frequency is independent of overlap.
function _overlap_weight(window::AbstractWindow, stride)
    x = ((1:_HARMONIC_NODES) .- 0.5) ./ _HARMONIC_NODES
    power = [
        sum(abs2(window((t + j) * stride)) for j in 0:(ceil(Int, inv(stride)) - 1))
        for t in x
    ]
    normalization = sum(power)
    isfinite(normalization) && normalization > 0 ||
        throw(ArgumentError("window must have finite positive power"))
    powers = map(1:_MAX_HARMONICS) do k
        2 * abs2(sum(power .* cispi.(-2 * k .* x)) / normalization)
    end
    return _fourier_weight(
        powers,
        stride,
        length(power) * sum(abs2, power) / normalization^2,
    )
end

# Coverage alternates between floor(1/h) and ceil(1/h). Its centered autocorrelation
# is a periodic triangle minus its mean. Complementing the pulse leaves it unchanged.
struct _RectangularWeight
    stride::Float64
    width::Float64
    noise_factor::Float64
end

function _overlap_weight(::TophatWindow, h)
    r = mod(inv(h), 1)
    iszero(r) && return nothing
    return _RectangularWeight(h, min(r, 1 - r), 1 + h^2 * r * (1 - r))
end

function (g::_RectangularWeight)(x, a, b)
    h, r = g.stride, g.width
    # Whole periods average to zero. The residual interval shifts by half a
    # period for each whole period removed from its length.
    u, v = 2a / h, 2b / h
    m, n = floor(u), floor(v)
    scale = (iszero(u) ? 1.0 : (u - m) / u) * (iszero(v) ? 1.0 : (v - n) / v)
    iszero(scale) && return 1.0
    d = abs(rem(x / h + (m + n) / 2, 1, RoundNearest))
    A, B = (u - m) / 2, (v - n) / 2
    triangle(t) = (_mean_abs(t + r, A, B) + _mean_abs(t - r, A, B)) / 2 - _mean_abs(t, A, B)
    return 1 + h^2 * scale * (triangle(d) + triangle(1 - d) + triangle(1 + d) - r^2)
end

function (g::_OverlapWeight)(x, a, b)
    total = 1.0
    for (k, power) in pairs(g.harmonics)
        u = 2 * k / g.stride
        total += power * cospi(u * x) * sinc(u * a) * sinc(u * b)
    end
    return total
end

# Moments for the shot covariance of `observation`. Uneven time weighting correlates two
# frequencies by the time between their crossings, which only `MonteCarlo` tracks per source.
function _observed_moments(background, observation)
    isnothing(observation.weight) && return BackgroundMoments(
        background,
        observation.frequencies,
    )
    background isa CBCBackground{<:MonteCarlo} ||
        throw(ArgumentError(
            "uneven weighting with $(observation.window) and overlap $(observation.segment_overlap) requires MonteCarlo",
        ))
    (; weight, time_to_coalescence) = observation
    return _weighted_moments(background, observation, time_to_coalescence, weight)
end

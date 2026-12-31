# Time weighting of overlapping windowed segments. Segments start every stride `h`, in units of
# the segment duration, so the sum of their squared windows is periodic in time. Relative to its
# mean it is `G(t) = Σ_k c_k cis(2πk t / h)`, where `c_k` is the Fourier transform of the squared
# window at `k / h`, relative to `k = 0`.

const _HARMONIC_NODES = 4096
const _MAX_HARMONICS = 200

# Normalized transforms of the squared windows centered at 1/2. The common phase
# from shifting the origin disappears in the squared modulus.
_window_transform(::TophatWindow, ν) = sinc(ν)
_window_transform(::SineWindow, ν) = sinc(ν) + (sinc(ν - 1) + sinc(ν + 1)) / 2
_window_transform(::HannWindow, ν) = sinc(ν) +
    2 * (sinc(ν - 1) + sinc(ν + 1)) / 3 +
    (sinc(ν - 2) + sinc(ν + 2)) / 6

function _harmonic_powers(window::Union{TophatWindow, SineWindow, HannWindow}, stride)
    return [2abs2(_window_transform(window, k / stride)) for k in 1:_MAX_HARMONICS]
end

# Fold onto one stride so the highest sampled frequency is independent of overlap.
function _harmonic_powers(window::AbstractWindow, stride)
    x = ((1:_HARMONIC_NODES) .- 0.5) ./ _HARMONIC_NODES
    power = [
        sum(abs2(window((t + j) * stride)) for j in 0:(ceil(Int, inv(stride)) - 1))
        for t in x
    ]
    normalization = sum(power)
    isfinite(normalization) && normalization > 0 ||
        throw(ArgumentError("window must have finite positive power"))
    return map(1:_MAX_HARMONICS) do k
        2 * abs2(sum(power .* cispi.(-2 * k .* x)) / normalization)
    end
end

function _overlap_harmonics(window::AbstractWindow, stride)
    powers = _harmonic_powers(window, stride)
    return powers[1:something(findlast(>(1.0e-7), powers), 0)]
end

# A rectangular window covers each instant either floor(1/h) or ceil(1/h) times.
# Use the exact variance here because its Fourier series converges slowly.
_noise_factor(::AbstractWindow, stride, powers) = 1 + sum(powers)
function _noise_factor(::TophatWindow, stride, powers)
    r = mod(inv(stride), 1)
    return 1 + stride^2 * r * (1 - r)
end

# Average of `G(t) G(t + x)` over time and over the crossing times inside two bins, for bins
# crossed `x` segments apart with half widths `a` and `b` in segments.
struct _OverlapWeight
    harmonics::Vector{Float64}
    stride::Float64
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
    isempty(observation.overlap_harmonics) && return BackgroundMoments(
        background,
        observation.frequencies,
    )
    weight = _OverlapWeight(observation.overlap_harmonics, observation.stride)
    return _weighted_moments(background, observation, pn_time_to_coalescence, weight)
end

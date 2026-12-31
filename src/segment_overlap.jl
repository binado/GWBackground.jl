# Time weighting of overlapping windowed segments. Segments start every stride `h`, in units of
# the segment duration, so the sum of their squared windows is periodic in time. Relative to its
# mean it is `G(t) = Σ_k c_k cis(2πk t / h)`, where `c_k` is the Fourier transform of the squared
# window at `k / h`, relative to `k = 0`.

const _HARMONIC_NODES = 4096
const _MAX_HARMONICS = 200

# Powers `2 |c_k|^2` for `k = 1, 2, ...`, up to the last one that matters. Empty when the
# segments weight time evenly.
function _overlap_harmonics(window::AbstractWindow, stride)
    x = ((1:_HARMONIC_NODES) .- 0.5) ./ _HARMONIC_NODES
    power = abs2.(window.(x))
    powers = map(1:_MAX_HARMONICS) do k
        2 * abs2(sum(power .* cispi.(-2 * k .* x ./ stride)) / sum(power))
    end
    return powers[1:something(findlast(>(1.0e-7), powers), 0)]
end

# Rectangular windows weight time evenly when a whole number of them overlaps everywhere.
function _overlap_harmonics(window::TophatWindow, stride)
    isinteger(inv(stride)) && return Float64[]
    return invoke(_overlap_harmonics, Tuple{AbstractWindow, Any}, window, stride)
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

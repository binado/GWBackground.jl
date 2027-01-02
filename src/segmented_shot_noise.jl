# Connected covariance of a segment average when chirps cross several segments. A source
# passes `f` and `f′` at different times, so its powers at the two frequencies may fall in
# different segments. Keeping only segment pairs up to some lag weights each source by a
# function of its crossing-time difference.

# Weight `g(x) = Σ_{|ℓ| ≤ L} (1 - |ℓ|/N) max(0, 1 - |ℓ - x|)` of a source whose crossings are
# `x` segments apart. It is continuous and linear between integers, so it equals
# `Σ_k slope_change_k |x - knot_k| / 2`. The slope changes only at 0, ±L and ±(L + 1).
struct _LagWeight
    knots::NTuple{5, Float64}
    slope_changes::NTuple{5, Float64}
end

function _LagWeight(num_segments::Integer, max_lag::Union{Nothing, Integer})
    N = num_segments
    L = min(something(max_lag, N - 1), N - 1)
    edge = 1 - L / N
    return _LagWeight(
        (-(L + 1), -L, 0, L, L + 1),
        (edge, 1 / N - edge, -2 / N, 1 / N - edge, edge),
    )
end

# Mean of `|x + s + t|` for `s` and `t` uniform on `[-a, a]` and `[-b, b]`.
function _mean_abs(x, a, b)
    abs(x) >= a + b && return abs(x)
    a, b = max(a, b), min(a, b)
    if b <= 1.0e-8 * a
        antiderivative(y) = y * abs(y) / 2
        return (antiderivative(x + a) - antiderivative(x - a)) / (2 * a)
    end
    second(y) = abs(y)^3 / 6
    return (second(x + a + b) - second(x + a - b) - second(x - a + b) + second(x - a - b)) /
        (4 * a * b)
end

# Weight averaged over the crossing times inside two bins centered `x` segments apart, with
# half widths `a` and `b` in segments.
function (g::_LagWeight)(x, a, b)
    total = 0.0
    for k in 1:5
        total += g.slope_changes[k] * _mean_abs(x - g.knots[k], a, b)
    end
    return total / 2
end

# Prepare intrinsic timing data once per draw, before the threaded redshift loop.
_timing_data(callback, p) = (p.mass_1, p.mass_2)
function _timing_data(g::IMRPhenomD, p)
    (; chi_1, chi_2) = AlignedSpins(p.spins)
    reference = iszero(fref(g)) ? fmin(g) : fref(g)
    return IMRPhenomDCoefficients(p.mass_1, p.mass_2, chi_1, chi_2, reference, p.phase)
end

function _reference_timing(catalog::ReferenceIntensityCatalog, timing)
    (; intrinsic, reference_redshift, reference_distance) = catalog
    sources = _reference_sources(intrinsic, reference_redshift, reference_distance)
    return map(sources) do source
        _timing_data(timing, CBCParameters(Catalog(), source))
    end
end

# Only PhenomD uses mass-frequency scaling. Its dimensionless phase depends on
# Mf, mass ratio and spins, so t(f; sM) = s t(sf; M) for peak-relative times.
_crossing_time(::IMRPhenomD, coeffs, s, f) = s *
    chirp_time(s * f, coeffs; reference = :peak)
_crossing_time(callback, masses, s, f) = callback(f, s * masses[1], s * masses[2])

# Interpolated intensity of one source at one node, and the center and half width of the
# interval of crossing times of each bin in units of the segment duration. Redshift
# scales the detector-frame masses by
# `s = (1 + z) / (1 + z_ref)`.
function _source_at_node!(
    power,
    center,
    halfwidth,
    prepared::_PreparedCatalog,
    grid,
    time_to_coalescence,
    timing_data,
    source,
    node,
)
    (; interp_index, interp_fraction) = prepared
    catalog = _catalog(prepared)
    (; frequencies, bin_widths, segment_duration) = grid
    s = (1 + prepared.redshift[node]) / (1 + catalog.reference_redshift)
    data = timing_data[source]
    for bin in eachindex(frequencies)
        i = interp_index[bin, node]
        w = interp_fraction[bin, node]
        power[bin] = i == 0 ?
            0.0 :
            (1 - w) * catalog.intensity[i, source] + w * catalog.intensity[i + 1, source]
        if iszero(power[bin])
            center[bin] = halfwidth[bin] = 0.0
            continue
        end
        f, δ = frequencies[bin], bin_widths[bin] / 2
        enter = _crossing_time(time_to_coalescence, data, s, f - δ) / segment_duration
        leave = _crossing_time(time_to_coalescence, data, s, f + δ) / segment_duration
        isfinite(enter) && isfinite(leave) ||
            throw(ArgumentError(
                "non-finite crossing time at bin $f Hz for source $source at node $node",
            ))
        enter >= leave ||
            throw(ArgumentError(
                "crossing time to coalescence increases across bin $f Hz for source $source at node $node",
            ))
        center[bin] = (enter + leave) / 2
        halfwidth[bin] = (enter - leave) / 2
    end
    return nothing
end

# Second moments on the observed grid at each redshift node, `(nfreq, nfreq, nnode)`, already
# weighted by the time between the crossings of two bins.
struct _WeightedNodeMoments
    values::Array{Float64, 3}
end

# Second moments of the equally weighted catalog, weighted by the time between crossings, one
# matrix per redshift node.
function _segmented_node_moments(
    prepared::_PreparedCatalog,
    grid,
    time_to_coalescence,
    weight,
)
    nfreq, nnode = size(prepared.interp_index)
    timing_data = _reference_timing(_catalog(prepared), time_to_coalescence)
    moments = zeros(nfreq, nfreq, nnode)
    Threads.@threads :dynamic for node in 1:nnode
        power, center, halfwidth = zeros(nfreq), zeros(nfreq), zeros(nfreq)
        moment = view(moments, :, :, node)
        for source in eachindex(timing_data)
            _source_at_node!(
                power,
                center,
                halfwidth,
                prepared,
                grid,
                time_to_coalescence,
                timing_data,
                source,
                node,
            )
            for j in 1:nfreq
                iszero(power[j]) && continue
                for i in 1:j
                    iszero(power[i]) && continue
                    lag = center[i] - center[j]
                    moment[i, j] += power[i] *
                        power[j] *
                        weight(lag, halfwidth[i], halfwidth[j])
                end
            end
        end
        moment .*= prepared.intensity_scale[node]^2 / length(timing_data)
        LinearAlgebra.copytri!(moment, 'U')
    end
    return _WeightedNodeMoments(moments)
end

function _add_node_second_moment!(
    moment,
    ::_PreparedCatalog,
    nodes::_WeightedNodeMoments,
    node,
    weight,
)
    moment .+= weight .* view(nodes.values, :, :, node)
    return moment
end

function _second_moment(
    prepared::_PreparedCatalog,
    nodes::_WeightedNodeMoments,
    second_moment_weights,
)
    nfreq, _, nnode = size(nodes.values)
    moment = _matvec(reshape(nodes.values, nfreq^2, nnode), second_moment_weights)
    return _inclination_moments(prepared).mean_square .* reshape(moment, nfreq, nfreq)
end

# Moments with every source weighted by `weight(x, a, b)`, for crossings `x` segments apart in
# bins that last `2a` and `2b` segments.
function _weighted_moments(
    background::CBCBackground{<:MonteCarlo},
    observation,
    time_to_coalescence,
    weight,
)
    (; frequencies, bin_widths) = observation
    all(bin_widths .< 2 .* frequencies) ||
        throw(ArgumentError("every frequency bin must lie at positive frequencies"))
    prepared = _prepare_catalog(background, frequencies)
    nodes = _segmented_node_moments(prepared, observation, time_to_coalescence, weight)
    return BackgroundMoments(_CatalogMomentsSolver(prepared, nodes))
end

_weighted_moments(background, observation, time_to_coalescence, weight) = throw(
    ArgumentError(
        "weighting sources by their crossing times requires a CBCBackground with MonteCarlo, " *
            "got $(_background_name(background))",
    ),
)

function _prepare_prediction(strategy::ShotNoise.Segmented, background, observation)
    (; num_segments, window, segment_overlap, time_to_coalescence) = observation
    _contiguous(window, segment_overlap) ||
        throw(ArgumentError(
            "ShotNoise.Segmented requires contiguous segments with TophatWindow()",
        ))
    weight = _LagWeight(num_segments, strategy.lags === :all ? num_segments - 1 : 0)
    return _weighted_moments(background, observation, time_to_coalescence, weight)
end

# The moments already carry the lag weights, so the covariance is assembled as for `Full`.
_prepare_shot_noise(::ShotNoise.Segmented, background, observation) = _prepare_shot_noise(
    ShotNoise.Full(),
    background,
    observation,
)

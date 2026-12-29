# Multiplicative factor taking the per-pair projected power to `γ_ab S_h`: the 2 from the
# unpolarized +/× split (`S_h = 2/T Σ|h|²`) times the 5/2 ORF normalization
# (`γ = 5/2 ΣFF`). It multiplies the spectrum; it is not a divisor.
const _PAIR_RESPONSE_SCALE = 2 * NORMALIZED_ORF_SCALE

"""
    CrossCorrelationMeasurement(estimator, X, segment_counts)

One realized cross-correlation measurement on a detector network.

`X` holds the unnormalized per-pair estimator
``X_{ab}(f) = \\Gamma_{ab}(f)\\,\\bar{C}^{\\mathrm{draft}}_{ab}(f)`` in the order of
[`detector_pairs`](@ref)`(measurement)` with shape `(npair, nfreq)`, columns in band order,
where ``\\mathbb{E}[X_{ab}(f)\\mid\\Lambda] = \\Gamma_{ab}(f) S_h(f\\mid\\Lambda)``.
Retaining the unnormalized ``X_{ab}(f)`` preserves bins where ``\\Gamma_{ab}(f) = 0``.

The estimator-based constructor copies the estimator's bands, the canonical pair labels
of its network and the supplied matrix and counts. Use [`frequencies`](@ref) for the flat
vector of bin centers and [`select_network`](@ref) to take the rows of a sub-network.
"""
struct CrossCorrelationMeasurement{B <: Tuple}
    bands::B
    pairs::Vector{Tuple{Symbol, Symbol}}
    X::Matrix{Float64}
    segment_counts::Vector{Int}
    function CrossCorrelationMeasurement(
        bands::Tuple,
        pairs::Vector{Tuple{Symbol, Symbol}},
        X::Matrix{Float64},
        segment_counts::Vector{Int},
    )
        checked = _normalize_bands(bands)
        allunique(pairs) || throw(ArgumentError("detector pairs must be unique"))
        all(pair -> pair[1] < pair[2], pairs) ||
            throw(ArgumentError(
                "detector pairs must name two distinct detectors in sorted order",
            ))
        size(X, 1) == length(pairs) ||
            throw(DimensionMismatch("X must have one row per detector pair"))
        size(X, 2) == sum(length, checked) ||
            throw(DimensionMismatch("X must have one column per frequency center"))
        return new{typeof(checked)}(checked, pairs, X, segment_counts)
    end
end

function CrossCorrelationMeasurement(
    e::CrossCorrelationEstimator,
    X::AbstractMatrix{<:Real},
    counts::AbstractVector{<:Integer},
)
    return CrossCorrelationMeasurement(
        e.bands,
        detector_pairs(e.network),
        Matrix{Float64}(X),
        Vector{Int}(counts),
    )
end

frequencies(m::CrossCorrelationMeasurement) = _flatten_bands(m.bands)

"""
    detector_pairs(measurement) -> Vector{Tuple{Symbol,Symbol}}

Copy of the detector pair labels, one per row of the measurement.
"""
detector_pairs(m::CrossCorrelationMeasurement) = copy(m.pairs)

"""
    select_network(measurement, network) -> CrossCorrelationMeasurement

Independent copy of `measurement` restricted to the pairs of `network`, with rows in
[`detector_pairs`](@ref)`(network)` order. Bands and segment counts are retained. Throws an
`ArgumentError` when a pair of `network` is missing from the measurement.
"""
function select_network(m::CrossCorrelationMeasurement, network::Network)
    targets = detector_pairs(network)
    rows = map(targets) do pair
        row = findfirst(==(pair), m.pairs)
        row === nothing &&
            throw(ArgumentError("measurement has no row for detector pair $(pair)"))
        row
    end
    return CrossCorrelationMeasurement(
        m.bands,
        targets,
        m.X[rows, :],
        copy(m.segment_counts),
    )
end

# Sky position, polarization angle and geocentric GPS arrival time under the names that
# `GWDetectors.project!` reads.
function _event_sky(source::NamedTuple, segment_center::Real)
    for key in (:right_ascension, :declination, :polarization_angle)
        haskey(source, key) ||
            throw(ArgumentError(
                "source is missing the `$key` column; sky position and polarization angle " *
                    "are required (a default would silently collapse the sky distribution)",
            ))
    end
    return (;
        ra = source.right_ascension,
        dec = source.declination,
        psi = source.polarization_angle,
        geocent_time = segment_center + source.arrival_time,
    )
end

function _projection_pairs(network::Network)
    pairs = detector_pairs(network)
    isempty(pairs) &&
        throw(ArgumentError("background projection needs at least two detectors"))
    index = Dict(name => i for (i, name) in enumerate(network.names))
    return [(index[a], index[b]) for (a, b) in pairs]
end

# Detector strains of one event, with phases relative to the segment center.
function _project_event!(
    strain,
    polarizations,
    source,
    generator,
    network,
    grid,
    segment_center,
)
    sky = _event_sky(source, segment_center)
    polarizations!(polarizations, grid, CBCParameters(Catalog(), source), generator)
    for (column, detector) in zip(eachcol(strain), network.detectors)
        project!(
            column,
            polarizations,
            sky,
            detector;
            frequencies = grid,
            start_time = segment_center,
        )
    end
    return strain
end

function _add_pair_power!(power, strain, pairs)
    for (p, (a, b)) in enumerate(pairs)
        @inbounds for f in axes(strain, 1)
            power[f, p] += real(conj(strain[f, a]) * strain[f, b])
        end
    end
    return power
end

function _projection_frequencies(frequencies::AbstractRange{<:Real})
    return range(
        Float64(first(frequencies));
        step = Float64(step(frequencies)),
        length = length(frequencies),
    )
end

# Noise of one segment. Coefficients are those of the segment's own Fourier modes, so the
# spacing is `1 / segment_duration` whatever the bin width.
function _detector_noise(network, frequencies, segment_duration, outside)
    S = [curve(f; outside) for f in frequencies, curve in network.psds]
    return GaussianNoise(S, inv(segment_duration))
end

# Start a segment from its detector noise, or from zero for quiet projection.
_start_segment!(strain, rng, ::Nothing) = fill!(strain, 0)
_start_segment!(strain, rng, noise::GaussianNoise) = rand!(rng, noise, strain)

# Noise stream of segment `s`: none for quiet projection, else a local Xoshiro seeded from
# the per-segment seed drawn before threading.
_segment_rng(::Nothing, s) = nothing
_segment_rng(seeds::AbstractVector{UInt64}, s) = Xoshiro(seeds[s])

function _band_modes(e::CrossCorrelationEstimator, band)
    return e.segment_duration * step(band)
end

# GPS time of the center of each segment.
_segment_centers(e::CrossCorrelationEstimator) = range(
    e.start_time + e.segment_duration / 2;
    step = e.segment_duration,
    length = e.num_segments,
)

function _validate_projection(e::CrossCorrelationEstimator, outside::Symbol)
    outside in (:error, :zero) || throw(ArgumentError("outside must be :error or :zero"))
    for band in e.bands
        modes = _band_modes(e, band)
        modes >= 1 - 1.0e-8 &&
            isapprox(modes, round(modes); atol = 1.0e-8, rtol = 1.0e-8) ||
            throw(ArgumentError(
                "each bin must contain a positive whole number of segment Fourier modes",
            ))
    end
    return nothing
end

# Per-band projection grid, coherent weight `r` and optional detector noise.
# Preparing the noise here checks PSD coverage before any worker starts.
function _projection_band(
    e::CrossCorrelationEstimator,
    band,
    detector_noise::Bool,
    outside::Symbol,
)
    grid = _projection_frequencies(band)
    noise = detector_noise ?
        _detector_noise(e.network, grid, e.segment_duration, outside) :
        nothing
    return (; grid, coherent_weight = inv(sqrt(round(_band_modes(e, band)))), noise)
end

function _projection_buffers(band, num_detectors::Integer, num_pairs::Integer)
    num_frequencies = length(band.grid)
    return (;
        polarizations = Matrix{ComplexF64}(undef, num_frequencies, 2),
        event_strain = Matrix{ComplexF64}(undef, num_frequencies, num_detectors),
        segment_strain = Matrix{ComplexF64}(undef, num_frequencies, num_detectors),
        incoherent = zeros(Float64, num_frequencies, num_pairs),
        coherent = zeros(Float64, num_frequencies, num_pairs),
    )
end

function _project_segment!(
    buffers,
    bands,
    segment,
    segment_center,
    noise_rng,
    pairs,
    generator,
    network,
)
    for (band, buffer) in zip(bands, buffers)
        _start_segment!(buffer.segment_strain, noise_rng, band.noise)
    end
    for source in segment
        for (band, buffer) in zip(bands, buffers)
            _project_event!(
                buffer.event_strain,
                buffer.polarizations,
                source,
                generator,
                network,
                band.grid,
                segment_center,
            )
            _add_pair_power!(buffer.incoherent, buffer.event_strain, pairs)
            buffer.segment_strain .+= buffer.event_strain
        end
    end
    for buffer in buffers
        _add_pair_power!(buffer.coherent, buffer.segment_strain, pairs)
    end
    return buffers
end

# Accumulated incoherent and coherent pair powers of a contiguous chunk of segments, one
# `(incoherent, coherent)` entry per band. Scratch arrays are owned by the chunk and reused
# for every segment in it.
function _project_chunk(segments, centers, indices, seeds, bands, pairs, generator, network)
    buffers = _projection_buffers.(bands, length(network), length(pairs))
    for s in indices
        _project_segment!(
            buffers,
            bands,
            segments[s],
            centers[s],
            _segment_rng(seeds, s),
            pairs,
            generator,
            network,
        )
    end
    return collect(Tuple{Matrix{Float64}, Matrix{Float64}}, _pair_powers.(buffers))
end

@inline averaged_pair_correlation(incoherent, coherent, r) = (1 - r) * incoherent +
    r * coherent

_pair_powers(buffer) = (buffer.incoherent, buffer.coherent)

"""
    project_background(rng, estimator, segments, generator;
                       detector_noise=false, outside=:error)
        -> CrossCorrelationMeasurement

Project compact-binary events, already assigned to the segments of `estimator`, onto its
network and bands. `segments` holds one vector of events per estimator segment, in segment
order, such as the views of [`split_events_into_segments`](@ref); an event is a `NamedTuple`
and empty segments are empty vectors. Each event needs the sky fields `right_ascension`,
`declination` and `polarization_angle`, the `arrival_time` in seconds relative to the segment
center, and the waveform parameters of `generator` (a frequency-domain `AbstractWaveforms`
generator), including `luminosity_distance` in Mpc. Arrival times are read, never resampled.
`segment_counts` are the segment lengths.

Every band of a composed estimator evaluates the same events, each band with its own
whole-mode check and coherent weight `r = 1 / sqrt(round(segment_duration * Δf))`.
Segment `i` is centered at the GPS time `start_time + (i - 1/2) * segment_duration` of the
estimator. `GWDetectors.project!` projects each waveform entirely into its segment with the
detector orientation at the event's arrival; the rotation of the Earth during a signal is
neglected. Per segment and band the summed detector strains form the coherent pair power,
together with detector noise when `detector_noise` is set; individual events form the
incoherent pair power. The returned [`CrossCorrelationMeasurement`](@ref) holds
`2 * NORMALIZED_ORF_SCALE * ((1 - r) * incoherent + r * coherent) / (num_segments * segment_duration)`
per pair, rows in [`detector_pairs`](@ref) order and columns in band order, so that
``\\mathbb{E}[X_{ab}(f)\\mid\\Lambda] = \\Gamma_{ab}(f) S_h(f\\mid\\Lambda)``.

Quiet projection consumes no random numbers. With `detector_noise`, one `UInt64` seed per
segment is drawn from `rng` in segment order and each segment, empty or not, uses its own
local `Xoshiro`; replaying from the same `rng` state reproduces the noise. `outside` is
passed to each PSD curve and applies at frequencies its table does not cover: `:error`
throws a `DomainError` before any projection and `:zero` leaves that detector noiseless
there.

Segments run in at most `Threads.nthreads()` contiguous chunks, so memory grows with the
thread count, not the number of segments. Results differ across thread counts only by
summation roundoff.

Throws a `DimensionMismatch` when the number of segments differs from
`estimator.num_segments`, and an `ArgumentError` for an invalid `outside` or bins that do
not hold a positive whole number of segment Fourier modes. Worker failures propagate.
"""
function project_background(
    rng::AbstractRNG,
    e::CrossCorrelationEstimator,
    segments::AbstractVector{<:AbstractVector{<:NamedTuple}},
    generator::AbstractWaveformGenerator{FrequencyDomain};
    detector_noise::Bool = false,
    outside::Symbol = :error,
)
    length(segments) == e.num_segments ||
        throw(DimensionMismatch(
            "expected $(e.num_segments) segments, got $(length(segments))",
        ))
    Base.require_one_based_indexing(segments)
    counts = map(length, segments)
    _validate_projection(e, outside)
    network = e.network
    pairs = _projection_pairs(network)
    bands = _projection_band.(Ref(e), e.bands, detector_noise, outside)
    centers = _segment_centers(e)
    seeds = detector_noise ?
        UInt64[rand(rng, UInt64) for _ in eachindex(segments)] :
        nothing

    num_chunks = min(length(segments), Threads.nthreads())
    chunks = collect(Iterators.partition(
        eachindex(segments),
        cld(length(segments), num_chunks),
    ))
    partials = Vector{Vector{Tuple{Matrix{Float64}, Matrix{Float64}}}}(
        undef,
        length(chunks),
    )
    Threads.@threads for c in eachindex(chunks)
        partials[c] = _project_chunk(
            segments,
            centers,
            chunks[c],
            seeds,
            bands,
            pairs,
            generator,
            network,
        )
    end

    total = first(partials)
    for partial in Iterators.drop(partials, 1)
        for ((incoherent, coherent), (chunk_incoherent, chunk_coherent)) in zip(
                total,
                partial,
            )
            incoherent .+= chunk_incoherent
            coherent .+= chunk_coherent
        end
    end
    duration = e.num_segments * e.segment_duration
    spectrum = reduce(
        hcat,
        [
            _PAIR_RESPONSE_SCALE .*
                permutedims(
                    @. averaged_pair_correlation(incoherent, coherent, band.coherent_weight)
                ) ./
                duration
            for (band, (incoherent, coherent)) in zip(bands, total)
        ],
    )
    return CrossCorrelationMeasurement(e, spectrum, counts)
end

"""
    FixedSpectrumInjection(spectrum)

Injection of a fixed strain power spectral density `spectrum` ``S_h(f)`` in Hz⁻¹, given on
the frequency grid of the [`CrossCorrelationEstimator`](@ref) it is bound to with
[`FixedSpectrumSimulation`](@ref). The spectrum is borrowed and read on every draw.
"""
struct FixedSpectrumInjection{V <: AbstractVector{<:Real}}
    spectrum::V
end

"""
    FixedSpectrumSimulation(estimator, injection::FixedSpectrumInjection; detector_noise=false, expected_count=1.0)

Bind a fixed-spectrum injection to a [`CrossCorrelationEstimator`](@ref). Draw a full
[`CrossCorrelationMeasurement`](@ref) with `rand([rng], experiment)`; every draw is an
independent realization that owns its frequencies, estimator matrix and counts. Binding
stores settings and input references only: it consumes no random numbers and evaluates no
detector response or PSD. Compact-binary events are projected with
[`project_background`](@ref) instead.

Each measurement's `X` holds the unnormalized per-pair estimator
``X_{ab}(f) = \\Gamma_{ab}(f)\\,\\bar{C}^{\\mathrm{draft}}_{ab}(f)`` with shape
`(npair, nfreq)` in [`detector_pairs`](@ref) order and
``\\mathbb{E}[X_{ab}(f)\\mid\\Lambda] = \\Gamma_{ab}(f) S_h(f\\mid\\Lambda)``, retaining
unnormalized ``X_{ab}(f)`` at ``\\Gamma_{ab}(f) = 0``. `segment_counts` has one entry per
estimator segment. Unlike a draw from a Gaussian family returned by
[`distribution`](@ref), which is a counted pair-major vector, a simulation draw is a full
measurement.

The noise-free estimator is ``\\Gamma_{ab}(f) S_h(f)``. `segment_counts` is Poisson
metadata with mean `expected_count` per estimator segment and never scales the power.
With `detector_noise` set, each entry gains independent normal noise with the
[`pair_correlation_uncertainty`](@ref) of the estimator, which is infinite outside
PSD coverage.
"""
struct FixedSpectrumSimulation{E, I, S}
    estimator::E
    injection::I
    detector_noise::Bool
    settings::S

    function FixedSpectrumSimulation(
        e::CrossCorrelationEstimator,
        i::FixedSpectrumInjection;
        detector_noise::Bool = false,
        expected_count::Real = 1.0,
    )
        _validate_fixed(e, i, expected_count)
        settings = (; expected_count)
        return new{typeof(e), typeof(i), typeof(settings)}(e, i, detector_noise, settings)
    end
end

function _validate_fixed(
    e::CrossCorrelationEstimator,
    i::FixedSpectrumInjection,
    expected_count::Real,
)
    length(i.spectrum) == length(frequencies(e)) ||
        throw(DimensionMismatch("strain spectral density must match the frequency grid"))
    expected_count >= 0 || throw(ArgumentError("expected_count must be nonnegative"))
    return nothing
end

Random.rand(rng::AbstractRNG, s::FixedSpectrumSimulation) = _draw(rng, s.injection, s)
Random.rand(s::FixedSpectrumSimulation) = rand(Random.default_rng(), s)

function _draw(rng::AbstractRNG, i::FixedSpectrumInjection, s::FixedSpectrumSimulation)
    e = s.estimator
    counts = rand(rng, Poisson(s.settings.expected_count), e.num_segments)
    spectrum = _pair_overlap_matrix(e) .* permutedims(i.spectrum)
    if s.detector_noise
        spectrum .+= pair_correlation_uncertainty(e) .* randn(rng, size(spectrum))
    end
    return CrossCorrelationMeasurement(e, spectrum, counts)
end

# Segment counts and event segmentation. Counts are drawn once over the whole exposure and
# a flat vector of events is split into per-segment views without copying.

"""
    draw_num_events_per_segment(rng, observation_time, observer_rate_hz, segment_duration) -> Vector{Int}

Independent Poisson event counts, one per segment in segment order, drawn from `rng`.

`observation_time` and `segment_duration` are plain numbers in seconds or DynamicQuantities
quantities, and `observer_rate_hz` is the observer-frame merger rate in Hz. The exposure
must divide into a whole, positive number of segments: the ratio to `segment_duration` is
compared to its nearest integer with absolute tolerance `8eps(Float64(ratio))` and zero
relative tolerance. Each count has mean `observer_rate_hz * segment_duration`; a zero rate
returns every segment with a zero count.

Throws an `ArgumentError` for a nonpositive or nonfinite duration, a nonfinite or negative
rate, or a fractional or zero number of segments.
"""
function draw_num_events_per_segment(
    rng::AbstractRNG,
    observation_time::_RealOrQuantity,
    observer_rate_hz::Real,
    segment_duration::_RealOrQuantity,
)::Vector{Int}
    exposure = _seconds(observation_time)
    duration = _seconds(segment_duration)
    isfinite(exposure) && exposure > 0 ||
        throw(ArgumentError(
            "observation_time must be positive and finite, got $observation_time",
        ))
    isfinite(duration) && duration > 0 ||
        throw(ArgumentError(
            "segment_duration must be positive and finite, got $segment_duration",
        ))
    isfinite(observer_rate_hz) && observer_rate_hz >= 0 ||
        throw(ArgumentError(
            "observer_rate_hz must be nonnegative and finite, got $observer_rate_hz",
        ))
    ratio = exposure / duration
    isfinite(ratio) ||
        throw(ArgumentError(
            "observation_time / segment_duration must be finite, got $ratio",
        ))
    num_segments = round(ratio)
    isapprox(ratio, num_segments; atol = 8eps(Float64(ratio)), rtol = 0) ||
        throw(ArgumentError(
            "observation_time must be a whole number of segments; got $ratio segments of " *
                "$duration s",
        ))
    num_segments >= 1 ||
        throw(ArgumentError("observation_time must contain at least one segment"))
    return rand(rng, Poisson(observer_rate_hz * duration), Int(num_segments))
end

"""
    split_events_into_segments(events, counts) -> Vector{<:AbstractVector}

Split the flat vector of `events` (`NamedTuple`s in segment order, such as the
`StructVector` returned by `rand(rng, pop, n)`) into one view per segment. Segment `i`
holds the next `counts[i]` events, so counts `[2, 0, 3]` give views of events 1–2, an empty
range and events 3–5. Event data is never copied: the views alias `events`.

Throws an `ArgumentError` for a negative count and a `DimensionMismatch` when the counts do
not sum to the number of events.
"""
function split_events_into_segments(
    events::AbstractVector{<:NamedTuple},
    counts::AbstractVector{<:Integer},
)
    all(>=(0), counts) || throw(ArgumentError("event counts must be nonnegative"))
    total = sum(Int, counts; init = 0)
    total == length(events) ||
        throw(DimensionMismatch(
            "event counts sum to $total but there are $(length(events)) events",
        ))
    offsets = (firstindex(events) - 1) .+ cumsum(Int.(counts))
    return [
        view(events, (stop - Int(count) + 1):stop)
        for (count, stop) in zip(counts, offsets)
    ]
end

"""
    with_luminosity_distance(events::StructVector, redshifts::RedshiftDistribution;
                             distance_ratio = Returns(1.0))

A copy of `events` with a `luminosity_distance` field, the gravitational-wave luminosity
distance in Mpc of each event's `redshift`: `Hubble.luminosity_distance` in the cosmology
of `redshifts.params`, times `distance_ratio(z, redshifts.params)`, which is one by default
as in general relativity. The other columns are shared with `events`.

Throws an `ArgumentError` when `events` already has a `luminosity_distance` field.
"""
function with_luminosity_distance(
    events::StructVector,
    redshifts::RedshiftDistribution;
    distance_ratio = Returns(1.0),
)
    :luminosity_distance in propertynames(StructArrays.components(events)) &&
        throw(ArgumentError(
            "events already have a `luminosity_distance` field; it is derived from `redshift`",
        ))
    cosmology = Hubble.ustrip(Hubble.cosmology(redshifts.params))
    distance = Hubble.luminosity_distance.(Ref(cosmology), events.redshift) .*
        _gw_to_em_distance_ratios(distance_ratio, events.redshift, redshifts.params)
    return StructArray((;
        StructArrays.components(events)...,
        luminosity_distance = distance,
    ))
end

"""
    simulate(rng, estimator, pop, generator;
                                 distance_ratio=Returns(1.0), detector_noise=false,
                                 outside=:error)
        -> CrossCorrelationMeasurement

Simulate a compact-binary background measurement on `estimator` from the `GWDistributions`
`Population` `pop`, such as `merge(intrinsic, extrinsic(redshifts))`, with the
frequency-domain waveform `generator`. It runs these stages:

1. [`draw_num_events_per_segment`](@ref) with the estimator's `observation_time`, its
   `segment_duration` `T` and the observer-frame rate `observer_merger_rate(pop[:redshift])`;
2. `rand(rng, timed, sum(counts))` with `timed = pop` when `pop` has an `arrival_time` entry
   and otherwise `pop` merged with `arrival_time = Uniform(-T / 2, T / 2)`;
3. [`with_luminosity_distance`](@ref) with `pop[:redshift]` and `distance_ratio`, so `pop` must not have a
   `luminosity_distance` entry of its own;
4. [`split_events_into_segments`](@ref) and [`project_background`](@ref) with the same `rng`
   and remaining keywords.

Every random stage draws from `rng` in that order, so the measurement replays from an equal
RNG state.
"""
function simulate(
    rng::AbstractRNG,
    estimator::CrossCorrelationEstimator,
    pop::Population,
    generator::AbstractWaveformGenerator{FrequencyDomain};
    distance_ratio = Returns(1.0),
    detector_noise::Bool = false,
    outside::Symbol = :error,
)::CrossCorrelationMeasurement
    T = estimator.segment_duration
    redshifts = pop[:redshift]
    counts = draw_num_events_per_segment(
        rng,
        estimator.observation_time,
        observer_merger_rate(redshifts),
        T,
    )
    timed = :arrival_time in keys(pop) ?
        pop :
        merge(pop, Population(; arrival_time = Uniform(-T / 2, T / 2)))
    events = with_luminosity_distance(
        rand(rng, timed, sum(counts)),
        redshifts;
        distance_ratio,
    )
    segments = split_events_into_segments(events, counts)
    return project_background(rng, estimator, segments, generator; detector_noise, outside)
end

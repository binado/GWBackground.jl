# Multiplicative factor taking the per-pair projected power to `γ_ab S_h`: the 2 from the
# unpolarized +/× split (`S_h = 2/T Σ|h|²`) times the 5/2 ORF normalization
# (`γ = 5/2 ΣFF`). It multiplies the spectrum; it is not a divisor.
const _PAIR_RESPONSE_SCALE = 2 * NORMALIZED_ORF_SCALE

"""
    CrossCorrelationMeasurement(estimator, cross_correlation_estimator, segment_counts)

One realized cross-correlation measurement on a detector network.

`cross_correlation_estimator` holds the unnormalized per-pair estimator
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
    cross_correlation_estimator::Matrix{Float64}
    segment_counts::Vector{Int}
    function CrossCorrelationMeasurement(
            bands::Tuple,
            pairs::Vector{Tuple{Symbol, Symbol}},
            cross_correlation_estimator::Matrix{Float64},
            segment_counts::Vector{Int}
        )
        checked = _normalize_bands(bands)
        allunique(pairs) || throw(ArgumentError("detector pairs must be unique"))
        all(pair -> pair[1] < pair[2], pairs) ||
            throw(ArgumentError("detector pairs must name two distinct detectors in sorted order"))
        size(cross_correlation_estimator, 1) == length(pairs) ||
            throw(DimensionMismatch("cross_correlation_estimator must have one row per detector pair"))
        size(cross_correlation_estimator, 2) == sum(length, checked) ||
            throw(DimensionMismatch("cross_correlation_estimator must have one column per frequency center"))
        return new{typeof(checked)}(checked, pairs, cross_correlation_estimator, segment_counts)
    end
end

function CrossCorrelationMeasurement(
        e::CrossCorrelationEstimator, X::AbstractMatrix{<:Real}, counts::AbstractVector{<:Integer}
    )
    return CrossCorrelationMeasurement(
        e.bands, detector_pairs(e.network), Matrix{Float64}(X), Vector{Int}(counts)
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
        m.bands, targets, m.cross_correlation_estimator[rows, :], copy(m.segment_counts)
    )
end

function _event_sky(source::NamedTuple)
    for key in (:right_ascension, :declination, :polarization_angle)
        haskey(source, key) || throw(
            ArgumentError(
                "source is missing the `$key` column; sky position and polarization angle " *
                    "are required (a default would silently collapse the sky distribution)"
            )
        )
    end
    return (source.right_ascension, source.declination, source.polarization_angle)
end

function _projection_pairs(network::Network)
    pairs = detector_pairs(network)
    isempty(pairs) && throw(ArgumentError("background projection needs at least two detectors"))
    index = Dict(name => i for (i, name) in enumerate(network.names))
    return [(index[a], index[b]) for (a, b) in pairs]
end

function _project_event!(strain, source, generator, network, frequencies)
    polarizations = hphc_fd(frequencies, waveform_parameters(source, generator), generator)
    right_ascension, declination, polarization_angle = _event_sky(source)
    for (d, detector) in enumerate(network.detectors)
        plus, cross = antenna_pattern(
            right_ascension, declination, polarization_angle, 0.0, detector
        )
        delay = time_delay_from_geocenter(right_ascension, declination, 0.0, detector)
        @inbounds for f in eachindex(frequencies)
            strain[f, d] = (plus * polarizations[f, 1] + cross * polarizations[f, 2]) *
                cis(-2π * frequencies[f] * delay)
        end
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
    return range(Float64(first(frequencies)); step = Float64(step(frequencies)), length = length(frequencies))
end

"""
    project_background(sources, generator, network, frequencies; observation_time) -> CrossCorrelationMeasurement

Incoherent pair cross-correlation estimator of the supplied event rows, in Hz⁻¹,
divided by `observation_time` (in years). No random numbers are drawn. `segment_counts`
is one entry, the number of events.

Returns a [`CrossCorrelationMeasurement`](@ref) whose `cross_correlation_estimator` holds
``X_{ab}(f) = \\Gamma_{ab}(f)\\,\\bar{C}^{\\mathrm{draft}}_{ab}(f)`` with
``\\mathbb{E}[X_{ab}(f)\\mid\\Lambda] = \\Gamma_{ab}(f) S_h(f\\mid\\Lambda)``, retaining
unnormalized ``X_{ab}(f)`` at ``\\Gamma_{ab}(f) = 0``.
"""
function project_background(
        sources,
        generator::AbstractWaveformGenerator,
        network::Network,
        frequencies::AbstractRange{<:Real};
        observation_time::Real
    )
    observation_time > 0 || throw(ArgumentError("observation_time must be positive"))
    duration = year_to_second(observation_time)
    pairs = _projection_pairs(network)
    grid = _projection_frequencies(frequencies)
    strain = Matrix{ComplexF64}(undef, length(grid), length(network))
    power = zeros(Float64, length(grid), length(pairs))
    for source in sources
        _project_event!(strain, source, generator, network, grid)
        _add_pair_power!(power, strain, pairs)
    end
    spectrum = _PAIR_RESPONSE_SCALE .* permutedims(power) ./ duration
    return CrossCorrelationMeasurement(
        (grid,), detector_pairs(network), spectrum, [length(sources)]
    )
end

function _detector_noise_amplitudes(network, frequencies, segment_duration, outside)
    return [
        sqrt(segment_duration * psd(f, curve; outside) / 4)
            for f in frequencies, curve in network.psds
    ]
end

function _add_detector_noise!(strain, rng, amplitudes)
    for i in eachindex(strain, amplitudes)
        strain[i] += amplitudes[i] * complex(randn(rng), randn(rng))
    end
    return strain
end

# Number of rows in a pool of named event columns; all columns must share it.
function _pool_size(sources::NamedTuple)
    columns = values(sources)
    pool_size = isempty(columns) ? 0 : length(first(columns))
    all(column -> length(column) == pool_size, columns) ||
        throw(DimensionMismatch("all event pool columns must have the same length"))
    return pool_size
end

"""
    CBCBackgroundInjection(sources, generator; observer_rate_hz)

Compact-binary background injection drawn from an event pool. `sources` is a `NamedTuple`
of equal-length columns (one row per merger, including `right_ascension`, `declination`
and `polarization_angle`), `generator` is a `FrequencyDomainWaveforms` waveform generator
and `observer_rate_hz` is the observer-frame merger rate in Hz of the population and
redshift window the pool describes.

The injection borrows the columns without copying them. Edits between draws affect later
realizations, and column lengths are checked again on every draw. Bind it to a
[`CrossCorrelationEstimator`](@ref) with [`simulation`](@ref).
"""
struct CBCBackgroundInjection{S <: NamedTuple, G <: AbstractWaveformGenerator, R <: Real}
    sources::S
    generator::G
    observer_rate_hz::R
    function CBCBackgroundInjection(
            sources::S, generator::G; observer_rate_hz::R
        ) where {S <: NamedTuple, G <: AbstractWaveformGenerator, R <: Real}
        isfinite(observer_rate_hz) && observer_rate_hz >= 0 ||
            throw(ArgumentError("observer_rate_hz must be finite and nonnegative"))
        _pool_size(sources)
        return new{S, G, R}(sources, generator, observer_rate_hz)
    end
end

"""
    FixedSpectrumInjection(spectrum)

Injection of a fixed strain power spectral density `spectrum` ``S_h(f)`` in Hz⁻¹, given on
the frequency grid of the [`CrossCorrelationEstimator`](@ref) it is bound to with
[`simulation`](@ref). The spectrum is borrowed and read on every draw.
"""
struct FixedSpectrumInjection{V <: AbstractVector{<:Real}}
    spectrum::V
end

struct _Simulation{E, I, S}
    estimator::E
    injection::I
    detector_noise::Bool
    settings::S
end

function _band_modes(e::CrossCorrelationEstimator, band)
    return e.segment_duration * step(band)
end

function _validate_cbc(e::CrossCorrelationEstimator, outside::Symbol)
    outside in (:error, :zero) || throw(ArgumentError("outside must be :error or :zero"))
    for band in e.bands
        modes = _band_modes(e, band)
        modes >= 1 - 1.0e-8 && isapprox(modes, round(modes); atol = 1.0e-8, rtol = 1.0e-8) ||
            throw(ArgumentError("each bin must contain a positive whole number of segment Fourier modes"))
    end
    return nothing
end

function _validate_fixed(e::CrossCorrelationEstimator, i::FixedSpectrumInjection, expected_count::Real)
    length(i.spectrum) == length(frequencies(e)) ||
        throw(DimensionMismatch("strain spectral density must match the frequency grid"))
    expected_count >= 0 || throw(ArgumentError("expected_count must be nonnegative"))
    return nothing
end

"""
    simulation(estimator, injection::CBCBackgroundInjection; detector_noise=false, outside=:error)
    simulation(estimator, injection::FixedSpectrumInjection; detector_noise=false, expected_count=1.0)

Bind an injection to a [`CrossCorrelationEstimator`](@ref). Draw a full
[`CrossCorrelationMeasurement`](@ref) with `rand([rng], experiment)`; every draw is an
independent realization that owns its frequencies, estimator matrix and counts. Binding
stores settings and input references only: it consumes no random numbers and evaluates no
waveform, detector response or PSD.

Each measurement's `cross_correlation_estimator` holds the unnormalized per-pair estimator
``X_{ab}(f) = \\Gamma_{ab}(f)\\,\\bar{C}^{\\mathrm{draft}}_{ab}(f)`` with shape
`(npair, nfreq)` in [`detector_pairs`](@ref) order and
``\\mathbb{E}[X_{ab}(f)\\mid\\Lambda] = \\Gamma_{ab}(f) S_h(f\\mid\\Lambda)``, retaining
unnormalized ``X_{ab}(f)`` at ``\\Gamma_{ab}(f) = 0``. `segment_counts` has one entry per
estimator segment. Unlike a draw from a Gaussian family returned by
[`distribution`](@ref), which is a counted pair-major vector, a simulation draw is a full
measurement.

# CBC injections

Each segment gets a Poisson count with mean `observer_rate_hz * segment_duration`. Draws
select distinct pool rows across all segments; rows become eligible again on the next draw.
Counts, event rows and arrival times are drawn once per realization and every band of a composed
estimator evaluates the same events, each with its own whole-mode check and coherent weight.
Event arrival times are uniform about the segment center, detector geometry is fixed at
GMST zero and each waveform is projected entirely into its assigned segment. The estimator
blends the incoherent event power with the coherent segment power (including detector noise
when `detector_noise` is set) with coherent weight `1 / sqrt(segment_duration * Δf)`.
Detector noise uses a separate random stream, so toggling it keeps counts, selected rows and
arrival times for the same seed.

Binding requires a frequency range in which each bin holds a positive whole number of
segment Fourier modes. `outside` is passed to `psd` for detector noise at frequencies a PSD
table does not cover: `:error` throws a `DomainError` at draw time and `:zero` leaves that
detector noiseless there. A draw needing more rows than the pool holds throws an
`ArgumentError`.

# Fixed spectra

The noise-free estimator is ``\\Gamma_{ab}(f) S_h(f)``. `segment_counts` is Poisson
metadata with mean `expected_count` per estimator segment and never scales the power.
With `detector_noise` set, each entry gains independent normal noise with the
[`cross_correlation_standard_deviation`](@ref) of the estimator, which is infinite outside
PSD coverage.
"""
function simulation(
        e::CrossCorrelationEstimator, i::CBCBackgroundInjection;
        detector_noise::Bool = false, outside::Symbol = :error
    )
    _validate_cbc(e, outside)
    return _Simulation(e, i, detector_noise, (; outside))
end

function simulation(
        e::CrossCorrelationEstimator, i::FixedSpectrumInjection;
        detector_noise::Bool = false, expected_count::Real = 1.0
    )
    _validate_fixed(e, i, expected_count)
    return _Simulation(e, i, detector_noise, (; expected_count))
end

Random.rand(rng::AbstractRNG, s::_Simulation) = _draw(rng, s.injection, s)
Random.rand(s::_Simulation) = rand(Random.default_rng(), s)

function _draw(rng::AbstractRNG, i::CBCBackgroundInjection, s::_Simulation)
    e = s.estimator
    network = e.network
    segment_duration = e.segment_duration
    pairs = _projection_pairs(network)
    sources = i.sources
    pool_size = _pool_size(sources)

    counts = rand(rng, Poisson(i.observer_rate_hz * segment_duration), e.num_segments)
    required = sum(counts)
    required <= pool_size ||
        throw(ArgumentError("the event pool has $pool_size rows, but the draw requires $required"))
    rows = required == 0 ? Int[] : randperm(rng, pool_size)

    # A separate stream keeps counts, row selection and arrival times identical
    # when detector noise is toggled.
    noise_rng = Xoshiro(rand(rng, UInt64))
    bands = map(e.bands) do band
        grid = _projection_frequencies(band)
        event_strain = Matrix{ComplexF64}(undef, length(grid), length(network))
        return (;
            grid,
            ratio = inv(sqrt(round(_band_modes(e, band)))),
            amplitudes = s.detector_noise ?
                _detector_noise_amplitudes(network, grid, segment_duration, s.settings.outside) :
                nothing,
            event_strain,
            segment_strain = similar(event_strain),
            incoherent = zeros(Float64, length(grid), length(pairs)),
            coherent = zeros(Float64, length(grid), length(pairs)),
        )
    end
    next_row = 1
    for count in counts
        for band in bands
            fill!(band.segment_strain, 0)
        end
        for _ in 1:count
            row = rows[next_row]
            next_row += 1
            source = map(column -> column[row], sources)
            arrival_time = (rand(rng) - 0.5) * segment_duration
            for band in bands
                grid = band.grid
                _project_event!(band.event_strain, source, i.generator, network, grid)
                _add_pair_power!(band.incoherent, band.event_strain, pairs)
                @inbounds for f in eachindex(grid)
                    phase = cis(-2π * grid[f] * arrival_time)
                    for d in axes(band.event_strain, 2)
                        band.segment_strain[f, d] += phase * band.event_strain[f, d]
                    end
                end
            end
        end
        for band in bands
            if band.amplitudes !== nothing
                _add_detector_noise!(band.segment_strain, noise_rng, band.amplitudes)
            end
            _add_pair_power!(band.coherent, band.segment_strain, pairs)
        end
    end
    duration = e.num_segments * segment_duration
    spectrum = reduce(
        hcat, map(bands) do band
            power = @. (1 - band.ratio) * band.incoherent + band.ratio * band.coherent
            _PAIR_RESPONSE_SCALE .* permutedims(power) ./ duration
        end
    )
    return CrossCorrelationMeasurement(e, spectrum, counts)
end

function _draw(rng::AbstractRNG, i::FixedSpectrumInjection, s::_Simulation)
    e = s.estimator
    counts = rand(rng, Poisson(s.settings.expected_count), e.num_segments)
    spectrum = _pair_overlap_matrix(e) .* permutedims(i.spectrum)
    if s.detector_noise
        spectrum .+= cross_correlation_standard_deviation(e) .* randn(rng, size(spectrum))
    end
    return CrossCorrelationMeasurement(e, spectrum, counts)
end

# Segment counts and event segmentation. Counts are drawn once over the whole exposure and
# a flat set of event columns is split into per-segment views without copying.

"""
    draw_num_events_per_segment(rng, observation_time, observer_rate_hz, segment_duration) -> Vector{Int}

Independent Poisson event counts, one per segment in segment order, drawn from `rng`.

`observation_time` is in Julian years, `observer_rate_hz` is the observer-frame merger rate
in Hz and `segment_duration` is in seconds. The exposure `year_to_second(observation_time)`
must divide into a whole, positive number of segments: the ratio to `segment_duration` is
compared to its nearest integer with absolute tolerance `8eps(Float64(ratio))` and zero
relative tolerance. Each count has mean `observer_rate_hz * segment_duration`; a zero rate
returns every segment with a zero count.

Throws an `ArgumentError` for a nonpositive or nonfinite duration, a nonfinite or negative
rate, or a fractional or zero number of segments.
"""
function draw_num_events_per_segment(
        rng::AbstractRNG, observation_time::Real, observer_rate_hz::Real,
        segment_duration::Real,
    )::Vector{Int}
    isfinite(observation_time) && observation_time > 0 ||
        throw(ArgumentError("observation_time must be positive and finite, got $observation_time"))
    isfinite(segment_duration) && segment_duration > 0 ||
        throw(ArgumentError("segment_duration must be positive and finite, got $segment_duration"))
    isfinite(observer_rate_hz) && observer_rate_hz >= 0 ||
        throw(ArgumentError("observer_rate_hz must be nonnegative and finite, got $observer_rate_hz"))
    ratio = year_to_second(observation_time) / segment_duration
    isfinite(ratio) ||
        throw(ArgumentError("observation_time / segment_duration must be finite, got $ratio"))
    num_segments = round(ratio)
    isapprox(ratio, num_segments; atol = 8eps(Float64(ratio)), rtol = 0) || throw(
        ArgumentError(
            "observation_time must be a whole number of segments; got $ratio segments of " *
                "$segment_duration s"
        )
    )
    num_segments >= 1 || throw(ArgumentError("observation_time must contain at least one segment"))
    return rand(rng, Poisson(observer_rate_hz * segment_duration), Int(num_segments))
end

"""
    split_events_into_segments(events, counts) -> Vector{<:NamedTuple}

Split the flat event columns `events` (a `NamedTuple` of equal-length vectors, rows in
segment order) into one `NamedTuple` of column views per segment. Segment `i` holds the
next `counts[i]` rows, so counts `[2, 0, 3]` give views of rows 1–2, an empty range and
rows 3–5. Column data is never copied: the views alias `events`.

Throws an `ArgumentError` for a negative count and a `DimensionMismatch` when the columns
have different lengths or the counts do not sum to the number of rows.
"""
function split_events_into_segments(
        events::NamedTuple, counts::AbstractVector{<:Integer},
    )::Vector{<:NamedTuple}
    all(>=(0), counts) || throw(ArgumentError("event counts must be nonnegative"))
    columns = values(events)
    num_rows = isempty(columns) ? 0 : length(first(columns))
    all(column -> length(column) == num_rows, columns) ||
        throw(DimensionMismatch("all event columns must have the same length"))
    total = sum(Int, counts; init = 0)
    total == num_rows || throw(
        DimensionMismatch("event counts sum to $total but the event columns have $num_rows rows")
    )
    stops = cumsum(Int.(counts))
    return [
        _segment_view(events, stop - count + 1, stop) for (count, stop) in zip(counts, stops)
    ]
end

function _segment_view(events::NamedTuple, start::Int, stop::Int)
    return map(column -> view(column, (firstindex(column) - 1) .+ (start:stop)), events)
end

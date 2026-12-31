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

# Detector noise of the segments on the bins of `grid`. One coefficient stands for all the modes
# of a bin. Each segment evaluates the noise curves at a random frequency of the bin, common to
# the detectors, so the variance of every pair averages to the mean noise product over the bin,
# as in `pair_correlation_uncertainty`.
struct _BinNoise{G <: AbstractRange}
    curves::Vector{InterpolatedPSD}
    grid::G
    covered::Matrix{Bool}
    segment_duration::Float64
    spectral_index::Float64
end

function _detector_noise(network, grid, segment_duration, spectral_index, outside)
    covered = [_covers(curve, f, step(grid)) for f in grid, curve in network.psds]
    if outside === :error && !all(covered)
        bin = findfirst(!, vec(all(covered; dims = 2)))
        throw(DomainError(grid[bin], "frequency bin outside PSD coverage"))
    end
    return _BinNoise(network.psds, grid, covered, segment_duration, spectral_index)
end

# Start a segment from its detector noise, or from zero for quiet projection. Coefficients are
# those of the segment's own Fourier modes, `E|n|² = w S segment_duration / 2`, so a pair has the
# weight `w` of its mode.
_start_segment!(strain, rng, ::Nothing) = fill!(strain, 0)
function _start_segment!(strain, rng, noise::_BinNoise)
    (; curves, grid, covered, segment_duration, spectral_index) = noise
    for i in axes(strain, 1)
        f = grid[i] + (rand(rng) - 0.5) * step(grid)
        w = _mode_weight(f, grid[i], spectral_index)
        for d in axes(strain, 2)
            curve = curves[d]
            S = covered[i, d] ?
                curve(clamp(f, first(curve.frequencies), last(curve.frequencies))) :
                0.0
            strain[i, d] = sqrt(w * S * segment_duration / 2) * randn(rng, ComplexF64)
        end
    end
    return strain
end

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

# Whole waveforms in independent segments cannot represent windows or overlaps.
function _check_contiguous(e::CrossCorrelationEstimator)
    _contiguous(e.window, e.overlap) ||
        throw(ArgumentError(
            "simulation requires contiguous segments with TophatWindow(); got $(e.window) " *
                "with overlap $(e.overlap)",
        ))
    return nothing
end

function _validate_projection(e::CrossCorrelationEstimator, outside::Symbol)
    _check_contiguous(e)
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
        _detector_noise(e.network, grid, e.segment_duration, e.spectral_index, outside) :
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

_averaged_pair_correlation(incoherent, coherent, coherent_weight) = (1 - coherent_weight) *
    incoherent +
    coherent_weight * coherent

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
local `Xoshiro`; replaying from the same `rng` state reproduces the noise. Its variance is the
[`pair_correlation_uncertainty`](@ref) of the estimator squared, averaged over each bin.
`outside` applies to bins that a noise curve does not fully cover: `:error` throws a
`DomainError` before any projection and `:zero` leaves that detector noiseless there.

Segments run in at most `Threads.nthreads()` contiguous chunks, so memory grows with the
thread count, not the number of segments. Results differ across thread counts only by
summation roundoff.

Throws a `DimensionMismatch` when the number of segments differs from
`estimator.num_segments`, and an `ArgumentError` for windowed or overlapping segments, an
invalid `outside` or bins that do not hold a positive whole number of segment Fourier modes.
Worker failures propagate.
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
                    @. _averaged_pair_correlation(
                        incoherent,
                        coherent,
                        band.coherent_weight,
                    )
                ) ./
                duration
            for (band, (incoherent, coherent)) in zip(bands, total)
        ],
    )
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
distance in Mpc of each event's `redshift`: `Hubble.luminosity_distance` with
`redshifts.cosmology`, times `distance_ratio(z)`, which is one by default as in general
relativity. The other columns are shared with `events`.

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
    distance = Hubble.luminosity_distance.(Ref(redshifts.cosmology), events.redshift) .*
        distance_ratio.(events.redshift)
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
3. [`with_luminosity_distance`](@ref) with `pop[:redshift]` and `distance_ratio(z)`, so `pop`
   must not have a `luminosity_distance` entry of its own;
4. [`split_events_into_segments`](@ref) and [`project_background`](@ref) with the same `rng`
   and remaining keywords.

Windowed or overlapping segments raise an `ArgumentError`.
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
    _check_contiguous(estimator)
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

_simulation_intrinsic(bg::CBCBackground{<:MonteCarlo}, Λ) = bg.algorithm.catalog.proposal
_simulation_intrinsic(bg::CBCBackground{<:ImportanceSampling}, Λ) = _catalog_target(
    bg.algorithm.catalog,
    bg.intrinsic(Λ),
)
function _simulation_intrinsic(bg::CBCBackground{<:InspiralApproximation}, Λ)
    population = bg.intrinsic(Λ)
    _uniform_mass_law(population)
    return population
end

function _simulation_population(bg::CBCBackground, Λ)
    intrinsic = _simulation_intrinsic(bg, Λ)
    :theta_jn in keys(intrinsic) &&
        throw(ArgumentError(
            "the background averages over isotropic inclinations, omit theta_jn",
        ))
    (; minimum_redshift, maximum_redshift) = bg.algorithm
    cosmo = _cosmology(bg.cosmology, Λ)
    redshifts = RedshiftDistribution(
        _merger_rate(bg.merger_rate, Λ, cosmo),
        cosmo;
        minimum_redshift,
        maximum_redshift,
    )
    oriented = merge(intrinsic, Population(; inclination = UniformCosine()))
    return merge(oriented, extrinsic(redshifts))
end

"""
    simulate(rng, estimator, background::CBCBackground, generator, Λ;
             detector_noise = false, outside = :error)

Draw events from the same model used by [`distribution`](@ref). The algorithm sets the
redshift window. [`MonteCarlo`](@ref) draws fresh sources from the catalog proposal,
while [`ImportanceSampling`](@ref) and [`InspiralApproximation`](@ref) draw from
`background.intrinsic(Λ)`. Sky location and inclination are isotropic. Polarization,
coalescence phase and arrival time are uniform.

Use the waveform generator that built the catalog. Its inclination model is checked,
but the catalog does not record the waveform itself. For the inspiral approximation,
the generator determines the simulated waveform and may differ from the analytic cutoff.
Use the population overload for custom orientations or deliberate model mismatches.
"""
function simulate(
    rng::AbstractRNG,
    estimator::CrossCorrelationEstimator,
    background::CBCBackground,
    generator::AbstractWaveformGenerator{FrequencyDomain},
    Λ::NamedTuple;
    detector_noise::Bool = false,
    outside::Symbol = :error,
)
    if background.algorithm isa _CatalogAlgorithm
        inclination(generator) == inclination(background) ||
            throw(ArgumentError("generator and catalog have different inclination models"))
    end
    pop = _simulation_population(background, Λ)
    return simulate(
        rng,
        estimator,
        pop,
        generator;
        distance_ratio = Base.Fix2(background.distance_ratio, Λ),
        detector_noise,
        outside,
    )
end

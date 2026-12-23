# Benchmark the direct compact-binary simulation on the downstream workload of
# GWBackground.jl#163: 1,600 segments of 2,048 s on eight detectors, 2–200 Hz in 1 Hz bins,
# with detector noise. Run from the repository root with the workspace environment and the
# thread count to measure:
#
#     julia --project=. --threads=4 scripts/benchmark_cbc_simulation.jl
#
# One warm-up draw is followed by three full draws, each from a fresh `Xoshiro(41)`. The
# script reports the median elapsed seconds and allocated bytes, the event count, bytes per
# event, the machine and the Julia version, and checks that the timed draws are identical.
# The one-year figure scales the median time to 15,409 segments and is an extrapolation.

using FrequencyDomainWaveforms: IMRPhenomXAS_NRTidalv3
using GWBackground: CrossCorrelationEstimator, Network, simulate_cbc_background_data
using GWDistributions:
    MadauDickinson,
    OrderedUniformSourceMassPair,
    Population,
    RedshiftDistribution,
    UniformAlignedSpin,
    UniformCosine,
    UniformTidal,
    extrinsic
using Random: Xoshiro

const NUM_SEGMENTS = 1_600
const SEGMENTS_PER_YEAR = 15_409
const SEGMENT_DURATION = 2048.0
const SEED = 41
const NUM_DRAWS = 3

const ESTIMATOR = CrossCorrelationEstimator(
    Network([:E1, :E2, :E3, :C1, :S1, :R1, :S2, :R2]),
    2.0:1.0:200.0;
    num_segments = NUM_SEGMENTS,
    segment_duration = SEGMENT_DURATION,
)
const REDSHIFTS = RedshiftDistribution(
    MadauDickinson();
    params = (;
        H₀ = 67.66,
        Ωₘ = 0.3096,
        γ = 2.35,
        κ = 4.4,
        z_peak = 2.14,
        R₀ = 240.0,
        xi_0 = 1.0,
        xi_n = 1.91,
    ),
    minimum_redshift = 0.35,
    maximum_redshift = 20.0,
)
const SPIN = UniformAlignedSpin(; a_max = 0.05)
const TIDE = UniformTidal(; Λ_max = 2000.0)
const POPULATION = merge(
    Population(;
        source_frame_mass = OrderedUniformSourceMassPair(; low = 1.0, high = 2.5),
        spin_1z = SPIN,
        spin_2z = SPIN,
        lambda_1 = TIDE,
        lambda_2 = TIDE,
        inclination = UniformCosine(),
    ),
    extrinsic(REDSHIFTS),
)
const GENERATOR = IMRPhenomXAS_NRTidalv3(;
    minimum_frequency = 2.0,
    reference_frequency = 20.0,
)

function draw()
    return simulate_cbc_background_data(
        Xoshiro(SEED),
        ESTIMATOR,
        POPULATION,
        GENERATOR;
        detector_noise = true,
        outside = :zero,
    )
end

# Median of an odd number of values.
middle(values) = sort(collect(values))[cld(length(values), 2)]

function main()
    println("Julia ", VERSION, " on ", Sys.MACHINE)
    println("CPU: ", first(Sys.cpu_info()).model, " (", Sys.CPU_THREADS, " logical CPUs)")
    println("Memory: ", round(Sys.total_memory() / 2^30; digits = 1), " GiB")
    println("Julia threads: ", Threads.nthreads())

    warmup = @timed draw()
    println("Warm-up draw: ", round(warmup.time; digits = 2), " s")
    GC.gc()
    timings = map(1:NUM_DRAWS) do _
        timing = @timed draw()
        GC.gc()
        return timing
    end
    measurements = map(timing -> timing.value, timings)
    identical = all(
        m -> m.segment_counts == first(measurements).segment_counts &&
            m.cross_correlation_estimator ==
                first(measurements).cross_correlation_estimator,
        measurements,
    )
    identical || error("timed draws from Xoshiro($SEED) differ")

    seconds = middle(timing.time for timing in timings)
    bytes = middle(timing.bytes for timing in timings)
    events = sum(first(measurements).segment_counts)
    println(
        "Draw seconds: ",
        join(round.([timing.time for timing in timings]; digits = 2), ", "),
    )
    println("Median seconds: ", round(seconds; digits = 2))
    println(
        "Median allocated: ",
        bytes,
        " bytes (",
        round(bytes / 2^30; digits = 2),
        " GiB)",
    )
    println("Events: ", events)
    println("Bytes per event: ", round(Int, bytes / events))
    println(
        "Extrapolated to $SEGMENTS_PER_YEAR segments: ",
        round(seconds * SEGMENTS_PER_YEAR / NUM_SEGMENTS; digits = 1),
        " s",
    )
    return nothing
end

main()

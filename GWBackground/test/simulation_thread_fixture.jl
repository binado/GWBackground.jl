# Project a cached event draw in a fresh Julia process. `test_simulation.jl` runs this
# script with different thread counts and compares the outputs bit for bit.
#
#     julia --project=<test env> -t <threads> simulation_thread_fixture.jl input.jld2 output.jld2
#
# The input holds the cached `counts`, flat `events` columns and `segment_duration`, plus the
# estimator `detectors` and `frequencies`, the projection `seed` and `segment_batch_size`.
# The output holds `nthreads`, the projected `segment_counts` and the `quiet` and `noisy`
# estimator matrices.

using FrequencyDomainWaveforms: TaylorF2
using GWBackground: CrossCorrelationEstimator, Network, project_background, split_events_into_segments
using JLD2: JLD2
using Random: Xoshiro

input, output = ARGS
fixture = JLD2.load(input)
counts = fixture["counts"]
estimator = CrossCorrelationEstimator(
    Network(fixture["detectors"]), fixture["frequencies"];
    num_segments = length(counts), segment_duration = fixture["segment_duration"],
)
segments = split_events_into_segments(fixture["events"], counts)
options = (; segment_batch_size = fixture["segment_batch_size"])
quiet = project_background(Xoshiro(fixture["seed"]), estimator, segments, TaylorF2(); options...)
noisy = project_background(
    Xoshiro(fixture["seed"]), estimator, segments, TaylorF2(); detector_noise = true, options...
)
JLD2.jldsave(
    output;
    nthreads = Threads.nthreads(),
    segment_counts = noisy.segment_counts,
    quiet = quiet.cross_correlation_estimator,
    noisy = noisy.cross_correlation_estimator,
)

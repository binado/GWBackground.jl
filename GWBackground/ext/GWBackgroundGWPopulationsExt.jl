module GWBackgroundGWPopulationsExt

using GWBackground:
    GWBackground,
    CrossCorrelationEstimator,
    CrossCorrelationMeasurement,
    draw_num_events_per_segment,
    project_background,
    split_events_into_segments
using GWPopulations: Population, with_luminosity_distance
using Distributions: Uniform
using FrequencyDomainWaveforms: AbstractWaveformGenerator, FrequencyDomain
using GWDistributions: total_merger_rate
using Random: AbstractRNG

function GWBackground.simulate_cbc_background_data(
        rng::AbstractRNG, estimator::CrossCorrelationEstimator,
        pop::Population, generator::AbstractWaveformGenerator{FrequencyDomain};
        detector_noise::Bool = false, outside::Symbol = :error,
        segment_batch_size::Integer = 100,
    )::CrossCorrelationMeasurement
    T = estimator.segment_duration
    rate = total_merger_rate(pop[:redshift])
    counts = draw_num_events_per_segment(rng, estimator.observation_time, rate, T)
    timed = :arrival_time in keys(pop) ? pop :
        merge(pop, Population(; arrival_time = Uniform(-T / 2, T / 2)))
    events = with_luminosity_distance(rand(rng, timed, sum(counts)), timed)
    segments = split_events_into_segments(events, counts)
    return project_background(
        rng, estimator, segments, generator;
        detector_noise, outside, segment_batch_size,
    )
end

end

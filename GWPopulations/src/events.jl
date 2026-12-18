"""
    IsotropicDeclination()

Declination of an isotropic sky position: density `cos(δ) / 2` on `[-π/2, π/2]`.
"""
struct IsotropicDeclination <: ContinuousUnivariateDistribution end

Base.minimum(::IsotropicDeclination) = -π / 2
Base.maximum(::IsotropicDeclination) = π / 2
Distributions.insupport(::IsotropicDeclination, x::Real) = -π / 2 <= x <= π / 2
Distributions.logpdf(d::IsotropicDeclination, x::Real) =
    insupport(d, x) ? log(cos(x) / 2) : -Inf
Distributions.pdf(d::IsotropicDeclination, x::Real) = exp(logpdf(d, x))
Distributions.cdf(::IsotropicDeclination, x::Real) = (sin(clamp(x, -π / 2, π / 2)) + 1) / 2
Distributions.quantile(::IsotropicDeclination, p::Real) = asin(2p - 1)
Base.rand(rng::AbstractRNG, d::IsotropicDeclination) = quantile(d, rand(rng))

"""
    extrinsic(redshift_distribution::RedshiftDistribution) -> Population

Redshift and isotropic orientation of an event: `redshift`, `right_ascension` uniform on
`[0, 2π)`, `declination` ([`IsotropicDeclination`](@ref)), `polarization_angle` uniform on
`[0, π)`, and `coa_phase` uniform on `[0, 2π)`. Angles are in radians.
"""
extrinsic(redshift_distribution::RedshiftDistribution) = Population(;
    redshift = redshift_distribution,
    right_ascension = Uniform(0, 2π),
    declination = IsotropicDeclination(),
    polarization_angle = Uniform(0, π),
    coa_phase = Uniform(0, 2π),
)

_draw(rng::AbstractRNG, pop::Population, n::Integer) = rand(rng, pop, n)
_draw(alg::QuasiMonteCarlo.SamplingAlgorithm, pop::Population, n::Integer) =
    QuasiMonteCarlo.sample(n, pop, alg)

"""
    draw_event_pool(sampler, intrinsic::Population, redshift_distribution, n)

Draw `n` events from `merge(intrinsic, extrinsic(redshift_distribution))` and return
`(; sources, observer_rate_hz)`. `sampler` is an `AbstractRNG` for i.i.d. draws or a
`QuasiMonteCarlo.SamplingAlgorithm`. `sources` also holds `luminosity_distance`, the
gravitational-wave distance in Mpc. The observer-frame rate in events per second is integrated
over the same redshift window as the draws.
"""
function draw_event_pool(
        sampler::Union{AbstractRNG, QuasiMonteCarlo.SamplingAlgorithm},
        intrinsic::Population,
        redshift_distribution::RedshiftDistribution,
        n::Integer
    )
    observer_rate_hz = total_merger_rate(redshift_distribution)
    isfinite(observer_rate_hz) && observer_rate_hz > 0 ||
        throw(ArgumentError("observer-frame merger rate must be finite and positive"))
    drawn = _draw(sampler, merge(intrinsic, extrinsic(redshift_distribution)), n)
    luminosity_distance = gw_luminosity_distance.(Ref(redshift_distribution), drawn.redshift)
    return (; sources = (; drawn..., luminosity_distance), observer_rate_hz)
end

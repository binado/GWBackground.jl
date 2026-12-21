"""
    IsotropicDeclination()

Declination of an isotropic sky position: density `cos(δ) / 2` on `[-π/2, π/2]`.
"""
struct IsotropicDeclination <: ContinuousUnivariateDistribution end

Base.minimum(::IsotropicDeclination) = -π / 2
Base.maximum(::IsotropicDeclination) = π / 2
Distributions.insupport(::IsotropicDeclination, x::Real) = -π / 2 <= x <= π / 2
Distributions.logpdf(d::IsotropicDeclination, x::Real) = insupport(d, x) ?
    log(cos(x) / 2) :
    -Inf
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

"""
    with_luminosity_distance(events::NamedTuple, pop::Population) -> NamedTuple

`events` with an extra `luminosity_distance` column: the gravitational-wave luminosity distance
in Mpc of each `events.redshift` under the redshift law `pop[:redshift]`. `events` is a scalar
row, such as `rand(rng, pop)`, or columns, such as `rand(rng, pop, n)` or
`QuasiMonteCarlo.sample(n, pop, alg)`. The result shares the existing columns of `events`.
"""
function with_luminosity_distance(events::NamedTuple, pop::Population)
    z = pop[:redshift]
    luminosity_distance = gw_luminosity_distance.(Ref(z), events.redshift)
    return (; events..., luminosity_distance)
end

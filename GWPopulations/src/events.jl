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
in Mpc of each `events.redshift` under the redshift law `pop[:redshift]`. The electromagnetic
distance is evaluated directly with Hubble and multiplied by the redshift law's GW-to-EM
distance ratio. `events` is a scalar
row, such as `rand(rng, pop)`, or columns, such as `rand(rng, pop, n)` or
`QuasiMonteCarlo.sample(n, pop, alg)`. The result shares the existing columns of `events`.
"""
function with_luminosity_distance(events::NamedTuple, pop::Population)
    z = pop[:redshift]
    params = z.params
    (haskey(params, :Ξ₀) || haskey(params, :Ξₙ)) &&
        throw(ArgumentError("use xi_0 and xi_n for modified propagation"))
    haskey(params, :xi_0) == haskey(params, :xi_n) ||
        throw(ArgumentError("xi_0 and xi_n must be supplied together"))
    c = Hubble.ustrip(Hubble.cosmology(params))
    luminosity_distance = Hubble.luminosity_distance.(Ref(c), events.redshift) .*
        distance_ratio.(Ref(z), events.redshift)
    return (; events..., luminosity_distance)
end

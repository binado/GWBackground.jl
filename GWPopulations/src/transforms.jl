# Clamp strictly inside (0, 1) so scrambled nets that hit 0.0 or 1.0 stay finite.
_interior(u::Real) = clamp(u, eps(Float64), 1 - eps(Float64))

"""
    unit_transform(dist, U::AbstractMatrix{<:Real}) -> AbstractMatrix

Map a `length(dist) × n` matrix `U` of unit-hypercube points to `n` samples of `dist`, one per
column. [`QuasiMonteCarlo.sample`](@ref) uses it for quasi-Monte Carlo sampling.

Built-in methods cover univariate laws, `AbstractMvNormal`, `MvLogNormal`, `Product`,
`OrderedUniformSourceMassPair`, and `OrderedGaussianMassPair`. Extend it for another joint law.
"""
function unit_transform end

unit_transform(dist::UnivariateDistribution, U::AbstractMatrix{<:Real}) = quantile.(
    Ref(dist),
    _interior.(U),
)

function unit_transform(dist::AbstractMvNormal, U::AbstractMatrix{<:Real})
    z = quantile.(Normal(), _interior.(U))
    return Distributions.unwhiten(cov(dist), z) .+ mean(dist)
end

unit_transform(dist::MvLogNormal, U::AbstractMatrix{<:Real}) = exp.(unit_transform(
    dist.normal,
    U,
))

unit_transform(dist::Product, U::AbstractMatrix{<:Real}) = reduce(
    vcat,
    (unit_transform(d, view(U, j:j, :)) for (j, d) in enumerate(dist.v))
)

function unit_transform(law::OrderedUniformSourceMassPair, U::AbstractMatrix{<:Real})
    primary = GWDistributions.MaxOfTwoUniforms(law.low, law.high - law.low)
    m1 = quantile.(Ref(primary), U[1, :])
    m2 = @. law.low + (m1 - law.low) * U[2, :]
    return [m1'; m2']
end

function unit_transform(law::OrderedGaussianMassPair, U::AbstractMatrix{<:Real})
    component = Normal(law.mass_mean, law.mass_sigma)
    s1 = @. sqrt(_interior(U[1, :]))
    s2 = @. _interior(U[2, :]) * s1
    return [quantile.(Ref(component), s1)'; quantile.(Ref(component), s2)']
end

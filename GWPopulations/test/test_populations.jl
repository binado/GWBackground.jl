using Test
using ForwardDiff
using GWPopulations
using Distributions:
    ContinuousMultivariateDistribution,
    MvLogNormal,
    MvNormal,
    MvNormalCanon,
    Normal,
    Uniform,
    cdf,
    insupport,
    logpdf,
    product_distribution,
    quantile
using LinearAlgebra: I
import QuasiMonteCarlo
using Random
using Statistics: cov, mean, var

@testset "ordered mass, spin, tide, and cosine laws" begin
    uniform = OrderedUniformSourceMassPair(; low = 1.1, high = 2.5)
    @test logpdf(uniform, (2.0, 1.5)) ≈ log(2) - 2 * log(1.4)
    @test logpdf(uniform, (1.5, 2.0)) == -Inf
    @test logpdf(uniform, (3.0, 1.2)) == -Inf
    drawn = rand(MersenneTwister(1), uniform)
    @test insupport(uniform, (drawn[1], drawn[2]))

    gaussian = OrderedGaussianMassPair(; mass_mean = 1.4, mass_sigma = 0.1)
    component = Normal(1.4, 0.1)
    @test logpdf(gaussian, (1.5, 1.3)) ≈
        log(2) + logpdf(component, 1.5) + logpdf(component, 1.3)
    @test logpdf(gaussian, (1.3, 1.5)) == -Inf

    spin = UniformAlignedSpin()
    @test minimum(spin) == -0.05
    @test maximum(spin) == 0.05
    @test logpdf(spin, 0.0) ≈ -log(0.1)
    @test logpdf(spin, 0.2) == -Inf

    tide = UniformTidal()
    @test logpdf(tide, 1000.0) ≈ -log(2000)
    @test logpdf(tide, -1.0) == -Inf

    cosine = UniformCosine()
    @test logpdf(cosine, π / 2) ≈ -log(2)
    @test cdf(cosine, π / 2) ≈ 0.5
    @test quantile(cosine, 0.5) ≈ π / 2
    @test cdf(cosine, -1.0) == 0.0
    @test cdf(cosine, 4.0) == 1.0
end

SOBOL(seed) = QuasiMonteCarlo.SobolSample(; R = QuasiMonteCarlo.OwenScramble(;
    base = 2,
    rng = MersenneTwister(seed),
))

const COBA_COLUMNS = (
    :source_frame_mass_1,
    :source_frame_mass_2,
    :spin_1z,
    :spin_2z,
    :lambda_1,
    :lambda_2,
    :inclination,
)

@testset "population construction" begin
    pop = coba(OrderedUniformSourceMassPair(; low = 1.0, high = 2.5))
    @test pop isa Population
    @test keys(pop) ==
        (:source_frame_mass, :spin_1z, :spin_2z, :lambda_1, :lambda_2, :inclination)
    @test colnames(pop) == COBA_COLUMNS
    @test pop.dist == product_distribution(pop.dist.dists)
    @test length(pop) == 7

    sub = pop[(:inclination, :source_frame_mass)]
    @test keys(sub) == (:source_frame_mass, :inclination)
    @test_throws ArgumentError pop[()]
    @test_throws ArgumentError pop[(:source_frame_mass_1,)]

    both = merge(pop, Population(; extra = Uniform()))
    @test colnames(both) == (COBA_COLUMNS..., :extra)
    @test_throws ArgumentError merge(pop, Population(; spin_1z = Uniform()))
    # A univariate entry may not shadow a column of a joint entry.
    @test_throws ArgumentError Population(; m = MvNormal(zeros(2), I), m_1 = Uniform())
end

@testset "COBA i.i.d. draws and log density" begin
    pop = coba(OrderedUniformSourceMassPair(; low = 1.0, high = 2.5))
    samples = rand(MersenneTwister(2), pop, 8)
    @test keys(samples) == COBA_COLUMNS
    @test samples == rand(MersenneTwister(2), pop, 8)
    @test all(samples.source_frame_mass_1 .>= samples.source_frame_mass_2)
    @test all(abs.(samples.spin_1z) .<= 0.05)
    @test all(0 .<= samples.lambda_1 .<= 2000)
    @test all(isempty, rand(MersenneTwister(2), pop, 0))
    @test_throws ArgumentError rand(MersenneTwister(2), pop, -1)

    full = logpdf(pop, samples)
    masses = logpdf(pop[(:source_frame_mass,)], samples)
    @test all(isfinite, full)
    @test all(full .< masses)
    @test full ≈
        [
            logpdf(
                pop[:source_frame_mass],
                [s.source_frame_mass_1, s.source_frame_mass_2],
            ) +
                sum(logpdf(pop[k], s[k]) for k in COBA_COLUMNS[3:end])
            for s in (map(c -> c[i], samples) for i in 1:8)
        ]
    outside = merge(samples, (source_frame_mass_2 = fill(10.0, 8),))
    @test all(logpdf(pop, outside) .== -Inf)

    # Differentiating w.r.t. mass hyperparameters must not fail on a Float64 buffer.
    dlow = ForwardDiff.derivative(1.0) do low
        sum(logpdf(coba(OrderedUniformSourceMassPair(; low, high = 2.5)), samples))
    end
    @test dlow ≈ 8 * (2 / (2.5 - 1.0))
end

@testset "log density validates its columns" begin
    pop = coba(OrderedUniformSourceMassPair(; low = 1.0, high = 2.5))
    samples = rand(MersenneTwister(3), pop, 6)
    @test_throws ArgumentError logpdf(pop, Base.structdiff(samples, (; spin_2z = nothing)))
    @test_throws ArgumentError logpdf(
        pop,
        Base.structdiff(samples, (; source_frame_mass_2 = nothing)),
    )
    @test_throws DimensionMismatch logpdf(
        pop,
        merge(samples, (; spin_1z = samples.spin_1z[1:3])),
    )
    @test_throws DimensionMismatch logpdf(
        pop,
        merge(samples, (; source_frame_mass_2 = samples.source_frame_mass_2[1:3])),
    )
    # Columns outside the population may be absent or ragged.
    spin = pop[(:spin_1z,)]
    only_spin = logpdf(spin, (; spin_1z = samples.spin_1z, other = [1.0]))
    @test length(only_spin) == 6 && all(isfinite, only_spin)
end

@testset "COBA quasi-Monte Carlo draws" begin
    pop = coba(OrderedUniformSourceMassPair(; low = 1.0, high = 2.5))
    n = 2^12
    draws = QuasiMonteCarlo.sample(n, pop, SOBOL(42))
    @test keys(draws) == COBA_COLUMNS
    @test all(col -> length(col) == n, draws)
    @test all(draws.source_frame_mass_1 .>= draws.source_frame_mass_2)
    @test all(1.0 .<= draws.source_frame_mass_2) && all(draws.source_frame_mass_1 .<= 2.5)
    @test all(abs.(draws.spin_1z) .<= 0.05) && all(abs.(draws.spin_2z) .<= 0.05)
    @test all(0.0 .<= draws.lambda_1 .<= 2000.0) && all(0.0 .<= draws.lambda_2 .<= 2000.0)
    @test all(0.0 .<= draws.inclination .<= π)
    @test all(isfinite, logpdf(pop, draws))

    # Exact moments for ordered uniform pair on [1.0, 2.5] and isotropic cosine inclination.
    @test mean(draws.source_frame_mass_1) ≈ 2.0 atol = 5.0e-3
    @test mean(draws.source_frame_mass_2) ≈ 1.5 atol = 5.0e-3
    @test var(draws.source_frame_mass_1) ≈ (1.5^2) / 18 atol = 5.0e-3
    @test var(draws.source_frame_mass_2) ≈ (1.5^2) / 18 atol = 5.0e-3
    @test mean(draws.spin_1z) ≈ 0.0 atol = 1.0e-3
    @test mean(draws.lambda_1) ≈ 1000.0 atol = 5.0
    @test mean(cos.(draws.inclination)) ≈ 0.0 atol = 5.0e-3
    @test mean(abs2, cos.(draws.inclination)) ≈ 1 / 3 atol = 5.0e-3

    @test QuasiMonteCarlo.sample(16, pop, SOBOL(7)) ==
        QuasiMonteCarlo.sample(16, pop, SOBOL(7))
    @test QuasiMonteCarlo.sample(16, pop, SOBOL(7)) !=
        QuasiMonteCarlo.sample(16, pop, SOBOL(8))

    # Ordered Gaussian mass pair moments: E[max/min] = μ ± σ/√π, Var = σ²(1 - 1/π).
    μ, σ = 1.4, 0.1
    gauss = coba(OrderedGaussianMassPair(; mass_mean = μ, mass_sigma = σ))
    gdraws = QuasiMonteCarlo.sample(n, gauss, SOBOL(99))
    @test all(gdraws.source_frame_mass_1 .>= gdraws.source_frame_mass_2)
    @test all(isfinite, logpdf(gauss, gdraws))
    @test mean(gdraws.source_frame_mass_1) ≈ μ + σ / sqrt(π) atol = 3.0e-3
    @test mean(gdraws.source_frame_mass_2) ≈ μ - σ / sqrt(π) atol = 3.0e-3
    @test var(gdraws.source_frame_mass_1) ≈ σ^2 * (1 - 1 / π) atol = 3.0e-3
    @test var(gdraws.source_frame_mass_2) ≈ σ^2 * (1 - 1 / π) atol = 3.0e-3

    # Clamping keeps the Gaussian Rosenblatt transform finite at u = 0 or 1.
    edge = unit_transform(gauss[:source_frame_mass], [0.0 1.0; 0.0 1.0])
    @test all(isfinite, edge) && all(edge[1, :] .>= edge[2, :])

    # RandomSample takes any positive n.
    rdraws = QuasiMonteCarlo.sample(
        10,
        pop,
        QuasiMonteCarlo.RandomSample(MersenneTwister(11)),
    )
    @test keys(rdraws) == COBA_COLUMNS
    @test length(rdraws.source_frame_mass_1) == 10
    @test all(isfinite, logpdf(pop, rdraws))

    # A subpopulation keeps the full population's leading Sobol coordinates.
    full = QuasiMonteCarlo.sample(16, pop, QuasiMonteCarlo.SobolSample())
    sub = QuasiMonteCarlo.sample(
        16,
        pop[(:spin_2z, :source_frame_mass, :spin_1z)],
        QuasiMonteCarlo.SobolSample(),
    )
    @test keys(sub) == (:source_frame_mass_1, :source_frame_mass_2, :spin_1z, :spin_2z)
    @test all(sub[k] == full[k] for k in keys(sub))

    @test_throws ArgumentError QuasiMonteCarlo.sample(0, pop, QuasiMonteCarlo.SobolSample())
    @test_throws ArgumentError QuasiMonteCarlo.sample(
        -4,
        pop,
        QuasiMonteCarlo.SobolSample(),
    )
    @test_throws ArgumentError QuasiMonteCarlo.sample(
        10,
        pop,
        QuasiMonteCarlo.SobolSample(),
    )
    @test_throws ArgumentError QuasiMonteCarlo.sample(
        0,
        pop,
        QuasiMonteCarlo.RandomSample(MersenneTwister(1)),
    )
end

struct _SumPair <: ContinuousMultivariateDistribution end
Base.length(::_SumPair) = 2
GWPopulations.unit_transform(::_SumPair, U::AbstractMatrix{<:Real}) = [
    U[1, :]'
    (U[1, :] .+ U[2, :])'
]

struct _UnsupportedJoint <: ContinuousMultivariateDistribution end
Base.length(::_UnsupportedJoint) = 2

struct _BadShapeJoint <: ContinuousMultivariateDistribution end
Base.length(::_BadShapeJoint) = 2
GWPopulations.unit_transform(::_BadShapeJoint, U::AbstractMatrix{<:Real}) = zeros(
    1,
    size(U, 2),
)

@testset "joint laws and the unit_transform hook" begin
    joint(d) = Population(; xy = d, z = Uniform(0.0, 2.0))

    iso = joint(MvNormal(zeros(2), I))
    @test colnames(iso) == (:xy_1, :xy_2, :z)
    @test all(isfinite, logpdf(iso, rand(MersenneTwister(1), iso, 16)))
    iso_draws = QuasiMonteCarlo.sample(2^12, iso, SOBOL(123))
    @test all(isfinite, logpdf(iso, iso_draws))
    @test cov(hcat(iso_draws.xy_1, iso_draws.xy_2)) ≈ [1.0 0.0; 0.0 1.0] atol = 3.0e-2
    @test mean(iso_draws.z) ≈ 1.0 atol = 5.0e-3

    μ = [1.5, -0.5]
    Σ = [2.0 0.9; 0.9 1.2]
    corr_draws = QuasiMonteCarlo.sample(2^12, joint(MvNormal(μ, Σ)), SOBOL(321))
    @test [mean(corr_draws.xy_1), mean(corr_draws.xy_2)] ≈ μ atol = 2.0e-2
    @test cov(hcat(corr_draws.xy_1, corr_draws.xy_2)) ≈ Σ atol = 5.0e-2

    @test all(isfinite, unit_transform(MvNormal(μ, Σ), [0.0 1.0; 0.0 1.0]))
    @test all(isfinite, unit_transform(Normal(), [0.0 1.0]))

    canon = MvNormalCanon([1.0, -2.0], [2.0 0.5; 0.5 1.5])
    canon_draws = QuasiMonteCarlo.sample(2^11, joint(canon), SOBOL(456))
    @test [mean(canon_draws.xy_1), mean(canon_draws.xy_2)] ≈ mean(canon) atol = 2.0e-2
    @test cov(hcat(canon_draws.xy_1, canon_draws.xy_2)) ≈ cov(canon) atol = 4.0e-2

    mln = MvLogNormal(MvNormal([0.0, 0.2], [0.1 0.02; 0.02 0.15]))
    mln_draws = QuasiMonteCarlo.sample(2^11, joint(mln), SOBOL(654))
    @test all(>(0.0), mln_draws.xy_1) && all(>(0.0), mln_draws.xy_2)
    @test all(isfinite, logpdf(joint(mln), mln_draws))
    @test [mean(mln_draws.xy_1), mean(mln_draws.xy_2)] ≈ mean(mln) atol = 3.0e-2

    prod = product_distribution([Uniform(-1.0, 3.0), Normal(2.0, 0.5)])
    prod_draws = QuasiMonteCarlo.sample(2^11, joint(prod), SOBOL(789))
    @test all(isfinite, logpdf(joint(prod), prod_draws))
    @test mean(prod_draws.xy_1) ≈ 1.0 atol = 1.0e-2
    @test mean(prod_draws.xy_2) ≈ 2.0 atol = 1.0e-2
    @test var(prod_draws.xy_2) ≈ 0.25 atol = 2.0e-2

    custom = QuasiMonteCarlo.sample(2^10, joint(_SumPair()), SOBOL(101))
    @test all(custom.xy_1 .<= custom.xy_2 .<= custom.xy_1 .+ 1.0)
    @test mean(custom.xy_2) ≈ 1.0 atol = 5.0e-3

    @test_throws MethodError QuasiMonteCarlo.sample(
        8,
        joint(_UnsupportedJoint()),
        QuasiMonteCarlo.SobolSample(),
    )
    @test_throws DimensionMismatch QuasiMonteCarlo.sample(
        8,
        joint(_BadShapeJoint()),
        QuasiMonteCarlo.SobolSample(),
    )
end

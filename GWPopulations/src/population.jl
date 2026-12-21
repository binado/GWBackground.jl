_colnames(name::Symbol, ::UnivariateDistribution) = (name,)
_colnames(name::Symbol, dist::MultivariateDistribution) = ntuple(
    i -> Symbol(name, :_, i),
    length(dist),
)

function _colnames(dist::Distributions.ProductNamedTupleDistribution)
    return foldl(pairs(dist.dists); init = ()) do acc, (name, law)
        (acc..., _colnames(name, law)...)
    end
end

"""
    Population(; name = law, ...)
    Population(entries::NamedTuple)
    Population(dist::Distributions.ProductNamedTupleDistribution)

A source population: independent univariate or multivariate laws, one per named entry,
wrapping a `Distributions.ProductNamedTupleDistribution` (field `dist`).

Samples are flat `NamedTuple`s of columns: a univariate entry `k` gives column `k`, and a
`d`-dimensional entry `k` gives columns `k_1, …, k_d` ([`colnames`](@ref)); the column names
must be unique. Entry order is column order and quasi-Monte Carlo coordinate order.

- `rand([rng], pop)` draws one sample as a row of scalars.
- `rand([rng], pop, n)` and `QuasiMonteCarlo.sample(n, pop, alg)` draw columns.
- `logpdf(pop, columns)` scores them.
- `pop[name]` is the law of an entry, `pop[names]` the population of those entries, and
  `merge(a, b)` the population of the entries of both.
"""
struct Population{D <: Distributions.ProductNamedTupleDistribution}
    dist::D
    function Population(dist::D) where {D <: Distributions.ProductNamedTupleDistribution}
        names = _colnames(dist)
        allunique(names) ||
            throw(ArgumentError("entry names give duplicate columns: $names"))
        return new{D}(dist)
    end
end

Population(entries::NamedTuple) = Population(product_distribution(entries))
Population(; entries...) = Population(NamedTuple(entries))

_laws(pop::Population) = pop.dist.dists

Base.keys(pop::Population) = keys(_laws(pop))
Base.getindex(pop::Population, name::Symbol) = _laws(pop)[name]

function Base.getindex(pop::Population, names::Tuple{Vararg{Symbol}})
    isempty(names) && throw(ArgumentError("select at least one entry"))
    unknown = setdiff(names, keys(pop))
    isempty(unknown) || throw(ArgumentError("unknown entries: $(join(unknown, ", "))"))
    # Keep `pop`'s order so a subpopulation uses the same leading QMC coordinates.
    return Population(NamedTuple{filter(in(names), keys(pop))}(_laws(pop)))
end

function Base.merge(a::Population, b::Population)
    shared = intersect(keys(a), keys(b))
    isempty(shared) ||
        throw(ArgumentError("populations share entries: $(join(shared, ", "))"))
    return Population(merge(_laws(a), _laws(b)))
end

"""
    colnames(pop::Population) -> Tuple{Vararg{Symbol}}

Column names of a sample of `pop`: `k` for a univariate entry `k`, `k_1, …, k_d` for a
`d`-dimensional one.
"""
colnames(pop::Population) = _colnames(pop.dist)

"Number of columns in a sample of `pop`."
Base.length(pop::Population) = length(colnames(pop))

# `d × n` blocks, one per entry, to a flat NamedTuple of columns.
_block(x::AbstractVector) = reshape(x, 1, :)
_block(x::AbstractMatrix) = x

function _columns(pop::Population, blocks::Tuple)
    rows = foldl(blocks; init = ()) do acc, X
        (acc..., (X[i, :] for i in axes(X, 1))...)
    end
    return NamedTuple{colnames(pop)}(rows)
end

"""
    rand([rng], pop::Population, n) -> NamedTuple

`n` i.i.d. samples of `pop` as columns named by [`colnames`](@ref).
"""
function Random.rand(rng::AbstractRNG, pop::Population, n::Integer)
    n >= 0 || throw(ArgumentError("n must be non-negative, got $n"))
    return _columns(pop, map(law -> _block(rand(rng, law, n)), values(_laws(pop))))
end

Random.rand(pop::Population, n::Integer) = rand(Random.default_rng(), pop, n)

"""
    rand([rng], pop::Population) -> NamedTuple

One sample of `pop` as a row of scalars named by [`colnames`](@ref): the single row of
`rand(rng, pop, 1)`, with the same random stream.
"""
Random.rand(rng::AbstractRNG, pop::Population) = map(only, rand(rng, pop, 1))

Random.rand(pop::Population) = rand(Random.default_rng(), pop)

_check_sample_count(::QuasiMonteCarlo.SamplingAlgorithm, n::Integer) = n > 0 ||
    throw(ArgumentError("n must be positive, got $n"))

_check_sample_count(::QuasiMonteCarlo.SobolSample, n::Integer) = n > 0 && ispow2(n) ||
    throw(ArgumentError("n must be a positive power of two for SobolSample, got $n"))

"""
    QuasiMonteCarlo.sample(n, pop::Population, alg::QuasiMonteCarlo.SamplingAlgorithm)
        -> NamedTuple

`n` samples of `pop` as columns named by [`colnames`](@ref), from `alg`, such as
`SobolSample(; R = OwenScramble(; base = 2, rng))`. Points of the unit hypercube are mapped
onto each entry by [`unit_transform`](@ref), the leading entries taking the leading
coordinates. `SobolSample` needs `n` to be a positive power of two.
"""
function QuasiMonteCarlo.sample(
    n::Integer,
    pop::Population,
    alg::QuasiMonteCarlo.SamplingAlgorithm,
)
    _check_sample_count(alg, n)
    laws = values(_laws(pop))
    dims = map(length, laws)
    U = QuasiMonteCarlo.sample(n, sum(dims), alg)
    offsets = Base.front(cumsum((0, dims...)))
    blocks = map(laws, offsets, dims) do law, offset, d
        X = unit_transform(law, view(U, (offset + 1):(offset + d), :))
        size(X) == (d, n) ||
            throw(DimensionMismatch(
                "unit_transform for $(typeof(law)) returned $(size(X)), expected $((d, n))",
            ))
        X
    end
    return _columns(pop, blocks)
end

_entry_logpdf(law::UnivariateDistribution, name::Symbol, columns::NamedTuple) = logpdf.(
    Ref(law),
    columns[name],
)

_entry_logpdf(law::MultivariateDistribution, name::Symbol, columns::NamedTuple) = logpdf(
    law,
    stack((columns[c] for c in _colnames(name, law)); dims = 1),
)

"""
    logpdf(pop::Population, columns::NamedTuple) -> Vector

Log density of each sample in `columns`, laid out as `rand(pop, n)` returns them. Columns
that are not in `pop` are ignored; score some entries with `logpdf(pop[names], columns)`.
"""
function Distributions.logpdf(pop::Population, columns::NamedTuple)
    absent = setdiff(colnames(pop), keys(columns))
    isempty(absent) || throw(ArgumentError("columns are missing: $(join(absent, ", "))"))
    terms = map(keys(pop), values(_laws(pop))) do name, law
        _entry_logpdf(law, name, columns)
    end
    return reduce(+, terms)
end

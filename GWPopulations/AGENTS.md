# GWPopulations

Gravitational-wave source populations, quasi-Monte Carlo / i.i.d. sampling, and catalogue I/O. Entry point: `src/GWPopulations.jl`.

- `Population` (`src/population.jl`) wraps a `Distributions.ProductNamedTupleDistribution` (field `dist`): independent named laws, built with `Population(; name = law, ...)`. Its constructor rejects entries whose column names collide. `pop[name]` is an entry's law, `pop[names]` a subpopulation (kept in `pop`'s order), `merge(a, b)` refuses shared entries.
- Samples are flat columnar `NamedTuple`s: a univariate entry `k` is column `k`, a `d`-dimensional entry `k` is columns `k_1 … k_d` (`colnames`). `rand([rng], pop, n)` and `QuasiMonteCarlo.sample(n, pop, alg)` draw columns, `rand([rng], pop)` one scalar row; `logpdf(pop, columns)` scores them. These methods live on the wrapper only: defining them for `ProductNamedTupleDistribution` itself would be type piracy. `rand(pop.dist)` gives Distributions' row samples.
- QMC maps unit-hypercube blocks through `unit_transform(dist, U)` (`src/transforms.jl`), with `U` of size `length(dist) × n`. Extend it for a new joint law.
- `coba(mass)` (`src/coba.jl`) builds the source-frame BNS population; `extrinsic(z)` (`src/events.jl`) adds redshift and isotropic orientation, and `with_luminosity_distance(events, pop)` adds the distance in Mpc under `pop[:redshift]`. Simulations use i.i.d. draws; QMC is for importance sampling only.
- This package knows nothing about segments, arrival-time windows or detectors: GWBackground segments and projects events.
- `read_population_file` (`src/io.jl`): CSV and HDF5 catalogue reader.
- `QuasiMonteCarlo` is loaded with `import QuasiMonteCarlo` (never exporting `sample`, to avoid clashing with `Turing.sample`).
- Underlying distribution laws come from `GWDistributions` (GravitationalWaves.jl); do not copy them into this repo. `IsotropicDeclination` is local until it moves upstream.

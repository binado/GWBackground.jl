"""
    GWPopulations

Gravitational-wave source populations as products of named laws (`Population`), columnar
i.i.d. and quasi-Monte Carlo sampling (`rand`, `QuasiMonteCarlo.sample`), column log densities
(`logpdf`), event orientation and distances (`extrinsic`, `with_luminosity_distance`), and
CSV/HDF5 catalogue I/O (`read_population_file`).
"""
module GWPopulations

using Distributions
using GWDistributions
import Hubble
using HDF5
import QuasiMonteCarlo
using Random

include("population.jl")
include("transforms.jl")
include("coba.jl")
include("events.jl")
include("io.jl")

export Population,
    colnames,
    unit_transform,
    coba,
    extrinsic,
    IsotropicDeclination,
    with_luminosity_distance,
    read_population_file,
    OrderedUniformSourceMassPair,
    OrderedGaussianMassPair,
    UniformAlignedSpin,
    UniformTidal,
    UniformCosine

end

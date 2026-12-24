using Test
using GWBackground

@test Base.get_extension(GWBackground, :GWBackgroundDynamicPPLExt) === nothing
include("background_models.jl")
include("test_units.jl")
include("test_detector.jl")
include("test_spectral_density.jl")
include("test_snr.jl")
include("test_frequency.jl")
include("test_waveforms.jl")
include("test_reference_catalog.jl")
include("test_inspiral.jl")
include("test_prediction_problems.jl")
include("test_simulation.jl")
include("test_series.jl")
include("test_io.jl")
include("test_model_construction.jl")
include("test_likelihood.jl")
include("test_compressed_likelihood.jl")
include("test_exports.jl")
include("test_catalog_turing.jl")
include("test_integration.jl")
include("test_makie.jl")

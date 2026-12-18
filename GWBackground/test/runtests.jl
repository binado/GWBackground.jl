using Test
using GWBackground

@test Base.get_extension(GWBackground, :GWBackgroundTuringExt) === nothing
# Core projection loads without GWPopulations; the convenience method lives in its extension.
@test Base.get_extension(GWBackground, :GWBackgroundGWPopulationsExt) === nothing
@test isempty(methods(GWBackground.simulate_cbc_background_data))

include("test_detector.jl")
include("test_spectral_density.jl")
include("test_snr.jl")
include("test_frequency.jl")
include("test_waveforms.jl")
include("test_reference_catalog.jl")
include("test_inspiral.jl")
include("test_background_factories.jl")
include("test_simulation.jl")
include("test_io.jl")
include("test_model_construction.jl")
include("test_likelihood.jl")
include("test_compressed_likelihood.jl")
include("test_exports.jl")
include("test_catalog_turing.jl")
include("test_integration.jl")

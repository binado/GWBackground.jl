using Test
using GWBackground

# Test group, from `Pkg.test(; test_args = ["core"])`. CI runs `core` and `turing` in parallel.
const _GROUP = isempty(ARGS) ? "all" : only(ARGS)
_GROUP in ("all", "core", "turing") || throw(ArgumentError("unknown test group $_GROUP"))

@test Base.get_extension(GWBackground, :GWBackgroundDynamicPPLExt) === nothing
include("background_models.jl")
if _GROUP in ("all", "core")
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
end
if _GROUP in ("all", "turing")
    include("test_catalog_turing.jl")
end
if _GROUP in ("all", "core")
    include("test_integration.jl")
    include("test_makie.jl")
end

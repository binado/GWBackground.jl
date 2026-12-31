# Plot functions. Their methods live in `ext/GWBackgroundMakieExt.jl`.

"""
    spectrumplot(f, Sₕ; H₀ = nothing, figure = (;), axis = (;), kwargs...)
    spectrumplot(position, f, Sₕ; H₀ = nothing, axis = (;), kwargs...)
    spectrumplot!(ax, f, Sₕ; H₀ = nothing, kwargs...)

Plot a strain spectral density `Sₕ` in Hz⁻¹ over `f` in Hz on logarithmic axes, or
[`Ωgw`](@ref) when `H₀` is given. Bins without power, such as those above the merger cutoff,
are gaps in the line. Other keywords go to `lines!`.

Load a Makie backend to activate this function.
"""
function spectrumplot end

"""See [`spectrumplot`](@ref)."""
function spectrumplot! end

"""
    orfplot(network, f; figure = (;), axis = (;), legend = (;), kwargs...)
    orfplot(position, network, f; axis = (;), legend = (;), kwargs...)
    orfplot!(ax, network, f; kwargs...)

Plot the normalized overlap reduction function [`orf`](@ref) of every detector pair of
`network` over `f` in Hz. `legend` holds keywords of `axislegend`, such as `position`. Other
keywords go to `lines!`.

Load a Makie backend to activate this function.
"""
function orfplot end

"""See [`orfplot`](@ref)."""
function orfplot! end

"""
    measurementplot(measurement, estimator; standardized = false, figure = (;), axis = (;), legend = (;), kwargs...)
    measurementplot(position, measurement, estimator; standardized = false, axis = (;), legend = (;), kwargs...)
    measurementplot!(ax, measurement, estimator; standardized = false, kwargs...)

Plot the cross-correlation of every detector pair of `measurement` with the detector-noise
standard deviation [`pair_correlation_uncertainty`](@ref)`(estimator)` as error bars. Bins that the noise curves do not fully cover have
an infinite standard deviation and are left out. With `standardized = true`, values and error
bars are divided by it, which keeps every bin visible when the noise varies strongly over the band. Throws an `ArgumentError` when `estimator` has other bands or
detector pairs than `measurement`. `legend` holds keywords of
`axislegend`. Other keywords go to `scatter!`.

Load a Makie backend to activate this function.
"""
function measurementplot end

"""See [`measurementplot`](@ref)."""
function measurementplot! end

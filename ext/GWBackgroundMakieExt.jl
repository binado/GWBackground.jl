module GWBackgroundMakieExt

using GWBackground:
    CrossCorrelationEstimator,
    CrossCorrelationMeasurement,
    Network,
    detector_pairs,
    frequencies,
    orf,
    pair_correlation_uncertainty,
    Ωgw
import GWBackground:
    measurementplot,
    measurementplot!,
    orfplot,
    orfplot!,
    spectrumplot,
    spectrumplot!
using Makie: Axis, Figure, Makie, axislegend, errorbars!, lines!, scatter!

const Position = Union{Makie.GridPosition, Makie.GridSubposition}

pair_label((a, b)) = "$(a)–$(b)"

# A logarithmic axis cannot show empty bins; `NaN` breaks the line there.
positive_or_nan(x) = x > 0 ? float(x) : oftype(float(x), NaN)

function spectrumplot!(ax, f::AbstractVector, Sₕ::AbstractVector; H₀ = nothing, kwargs...)
    values = isnothing(H₀) ? Sₕ : Ωgw(Sₕ, f, H₀)
    return lines!(ax, f, positive_or_nan.(values); kwargs...)
end

function orfplot!(ax, network::Network, f::AbstractVector; kwargs...)
    pairs = detector_pairs(network)
    isempty(pairs) && throw(ArgumentError("orfplot needs at least two detectors"))
    return map(pairs) do (a, b)
        γ = orf(network[a].detector, network[b].detector, f)
        lines!(ax, f, γ; label = pair_label((a, b)), kwargs...)
    end
end

function measurementplot!(
    ax,
    m::CrossCorrelationMeasurement,
    e::CrossCorrelationEstimator;
    standardized = false,
    kwargs...,
)
    m.bands == e.bands && detector_pairs(m) == detector_pairs(e.network) ||
        throw(ArgumentError(
            "the estimator must have the bands and detector pairs of the measurement",
        ))
    f = frequencies(m)
    return map(
        detector_pairs(m),
        eachrow(m.X),
        eachrow(pair_correlation_uncertainty(e)),
    ) do pair, X, error
        kept = isfinite.(error)
        scale = standardized ? error[kept] : one.(error[kept])
        y, Δy = X[kept] ./ scale, error[kept] ./ scale
        points = scatter!(ax, f[kept], y; label = pair_label(pair), kwargs...)
        errorbars!(ax, f[kept], y, Δy; color = points.color)
        points
    end
end

spectrum_axis(H₀) = (;
    xlabel = "Frequency (Hz)",
    ylabel = isnothing(H₀) ?
        Makie.L"S_h(f)\;(\mathrm{Hz}^{-1})" :
        Makie.L"\Omega_\mathrm{GW}(f)",
    xscale = log10,
    yscale = log10,
)
const ORF_AXIS = (;
    xlabel = "Frequency (Hz)",
    ylabel = Makie.L"\gamma_{ab}(f)",
    xscale = log10,
)
measurement_axis(standardized) = (;
    xlabel = "Frequency (Hz)",
    ylabel = standardized ?
        Makie.L"X_{ab}(f) / \sigma_{ab}(f)" :
        Makie.L"X_{ab}(f)\;(\mathrm{Hz}^{-1})",
)

function spectrumplot(
    position::Position,
    f::AbstractVector,
    Sₕ::AbstractVector;
    H₀ = nothing,
    axis = (;),
    kwargs...,
)
    ax = Axis(position; spectrum_axis(H₀)..., axis...)
    return Makie.AxisPlot(ax, spectrumplot!(ax, f, Sₕ; H₀, kwargs...))
end

function orfplot(
    position::Position,
    network::Network,
    f::AbstractVector;
    axis = (;),
    legend = (;),
    kwargs...,
)
    ax = Axis(position; ORF_AXIS..., axis...)
    plots = orfplot!(ax, network, f; kwargs...)
    axislegend(ax; legend...)
    return Makie.AxisPlot(ax, first(plots))
end

function measurementplot(
    position::Position,
    m::CrossCorrelationMeasurement,
    e::CrossCorrelationEstimator;
    standardized = false,
    axis = (;),
    legend = (;),
    kwargs...,
)
    ax = Axis(position; measurement_axis(standardized)..., axis...)
    plots = measurementplot!(ax, m, e; standardized, kwargs...)
    axislegend(ax; legend...)
    return Makie.AxisPlot(ax, first(plots))
end

function in_new_figure(plot, args...; figure = (;), kwargs...)
    fig = Figure(; figure...)
    ax, p = plot(fig[1, 1], args...; kwargs...)
    return Makie.FigureAxisPlot(fig, ax, p)
end

spectrumplot(f::AbstractVector, Sₕ::AbstractVector; kwargs...) = in_new_figure(
    spectrumplot,
    f,
    Sₕ;
    kwargs...,
)
orfplot(network::Network, f::AbstractVector; kwargs...) = in_new_figure(
    orfplot,
    network,
    f;
    kwargs...,
)
measurementplot(
    m::CrossCorrelationMeasurement,
    e::CrossCorrelationEstimator;
    kwargs...,
) = in_new_figure(measurementplot, m, e; kwargs...)

end

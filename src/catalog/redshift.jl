# Redshift integration kernel, scale-factor quadrature, and log-frequency interpolation.

"""
    phinney_kernel(redshift, merger_rate, distance_ratio, cosmology, reference_distance)

`K(z)` in mergers per second per unit redshift. `merger_rate` is the source-frame
rate density in Gpc⁻³ yr⁻¹, and `distance_ratio` the ratio of the gravitational-wave to the
electromagnetic luminosity distance.
"""
function phinney_kernel(
    redshift::AbstractVector{<:Real},
    merger_rate::AbstractVector{<:Real},
    distance_ratio::AbstractVector{<:Real},
    cosmology::AbstractCosmology,
    reference_distance::Real,
)
    cosmo = ustrip(cosmology)
    prefactor = _RATE_UNIT_IN_MPC3_HZ * 4π * hubble_distance(cosmo) * reference_distance^2
    return [
        prefactor *
            merger_rate[i] /
            ((1 + redshift[i])^3 * E(cosmo, redshift[i]) * distance_ratio[i]^2)
        for i in eachindex(redshift)
    ]
end

function _scale_factor_quadrature(minimum_redshift, maximum_redshift, n_nodes)
    lower = 1 / (1 + maximum_redshift)
    upper = 1 / (1 + minimum_redshift)
    nodes, weights = gausslegendre(n_nodes)
    midpoint = (upper + lower) / 2
    half = (upper - lower) / 2
    scale = reverse(midpoint .+ half .* nodes)
    quadrature = reverse(half .* weights)
    redshift = @. 1 / scale - 1
    return redshift, quadrature ./ scale.^2
end

function _precompute_log_interp(
    query::AbstractMatrix{<:Real},
    reference::AbstractVector{<:Real},
)
    nfreq, nnode = size(query)
    nref = length(reference)
    indices = Matrix{Int}(undef, nfreq, nnode)
    fractions = Matrix{Float64}(undef, nfreq, nnode)
    ref_end = reference[end]
    for node in 1:nnode, bin in 1:nfreq
        q = query[bin, node]
        if q > ref_end
            indices[bin, node] = 0
            fractions[bin, node] = 0.0
        else
            idx = clamp(searchsortedlast(reference, q), 1, nref - 1)
            span = reference[idx + 1] - reference[idx]
            indices[bin, node] = idx
            fractions[bin, node] = clamp((q - reference[idx]) / span, 0.0, 1.0)
        end
    end
    return indices, fractions
end

function _redshifted_mean_intensity(
    intensity_scale,
    interp_index,
    interp_fraction,
    mean_intensity,
)
    nfreq, nnode = size(interp_index)
    T = promote_type(eltype(mean_intensity), Float64)
    out = Matrix{T}(undef, nfreq, nnode)
    @inbounds for node in 1:nnode
        scale = intensity_scale[node]
        for bin in 1:nfreq
            idx = interp_index[bin, node]
            if idx == 0
                out[bin, node] = zero(T)
            else
                f = interp_fraction[bin, node]
                val = (1 - f) * mean_intensity[idx] + f * mean_intensity[idx + 1]
                out[bin, node] = scale * val
            end
        end
    end
    return out
end

# Catalog spectrum and moments solvers: Λ-dependent redshift integrals, second moments,
# and likelihood evaluation hooks.

# `gram` is the equal-weight Gram matrix, a time-weighted node table from
# `shot_noise/timing.jl`, or `nothing` when draw weights depend on `Λ`.
struct _CatalogMomentsSolver{P <: _PreparedCatalog, G}
    prepared::P
    gram::G
end

function BackgroundSpectrum(
    bg::CBCBackground{<:_CatalogAlgorithm},
    frequencies::AbstractVector,
)
    return BackgroundSpectrum(_prepare_catalog(bg, frequencies))
end

function BackgroundMoments(
    bg::CBCBackground{<:_CatalogAlgorithm},
    frequencies::AbstractVector,
)
    prepared = _prepare_catalog(bg, frequencies)
    return BackgroundMoments(_CatalogMomentsSolver(prepared, _prepare_gram(bg.algorithm)))
end

_redshifted_mean_intensity(prepared::_MonteCarloPrepared, ::Nothing) = prepared.precomputed

_redshifted_mean_intensity(
    prepared::_ImportancePrepared,
    weights::AbstractVector,
) = _redshifted_mean_intensity(
    prepared.intensity_scale,
    prepared.interp_index,
    prepared.interp_fraction,
    _matvec(_catalog(prepared).intensity, weights),
)

_inclination_moments(prepared::_PreparedCatalog) = inclination_moments(inclination(
    prepared.background,
))

_strain_psd(prepared::_PreparedCatalog, kernel, weights) = _inclination_moments(
    prepared,
).mean .*
    (_redshifted_mean_intensity(prepared, weights) * kernel)

# Quantities on the redshift nodes for one `Λ`. `kernel` includes the quadrature weights.
function _redshift_integrand(prepared::_PreparedCatalog, Λ::NamedTuple)
    (; background, redshift, redshift_weights) = prepared
    cosmo = _cosmology(background.cosmology, Λ)
    rate = rate_density.(_merger_rate(background.merger_rate, Λ, cosmo), redshift)
    ratio = _gw_to_em_distance_ratios(background.distance_ratio, redshift, Λ)
    kernel = redshift_weights .*
        phinney_kernel(redshift, rate, ratio, cosmo, _catalog(prepared).reference_distance)
    return (; cosmo, rate, ratio, kernel)
end

# One solution serves the luminosity distances and the total rate. Nothing here needs the
# lookback time.
const _DISTANCE_SOLVER = BackgroundSolver(; lookback = false)

_distance_solution(prepared::_PreparedCatalog, state) = solve(
    state.cosmo,
    _DISTANCE_SOLVER;
    grid = prepared.redshift,
)

_observer_merger_rate(prepared::_PreparedCatalog, state, sol) = observer_merger_rate(
    sol,
    prepared.redshift_weights,
    state.rate,
)

function _second_moment_weights(prepared::_PreparedCatalog, state, sol)
    reference_distance = _catalog(prepared).reference_distance
    gw_distance = state.ratio .* luminosity_distance(sol)
    return @. state.kernel * (reference_distance / gw_distance)^2
end

# Add an interpolated node Gram, including the node's squared intensity scale.
function _add_node_second_moment!(
    moment,
    prepared::_PreparedCatalog,
    gram::AbstractMatrix,
    node,
    weight,
)
    nfreq = size(prepared.interp_index, 1)
    coeff = weight * prepared.intensity_scale[node]^2
    @inbounds for b2 in 1:nfreq
        j = prepared.interp_index[b2, node]
        j == 0 && continue
        f2 = prepared.interp_fraction[b2, node]
        w2_0 = 1 - f2
        w2_1 = f2
        for b1 in 1:b2
            i = prepared.interp_index[b1, node]
            i == 0 && continue
            f1 = prepared.interp_fraction[b1, node]
            w1_0 = 1 - f1
            w1_1 = f1
            val = w1_0 * (w2_0 * gram[i, j] + w2_1 * gram[i, j + 1]) +
                w1_1 * (w2_0 * gram[i + 1, j] + w2_1 * gram[i + 1, j + 1])
            contrib = coeff * val
            moment[b1, b2] += contrib
            if b1 != b2
                moment[b2, b1] += contrib
            end
        end
    end
    return moment
end

function _second_moment(
    prepared::_PreparedCatalog,
    gram::AbstractMatrix,
    second_moment_weights,
)
    nfreq, nnode = size(prepared.interp_index)
    T = promote_type(eltype(gram), eltype(second_moment_weights))
    moment = zeros(T, nfreq, nfreq)
    for node in 1:nnode
        _add_node_second_moment!(moment, prepared, gram, node, second_moment_weights[node])
    end
    return _inclination_moments(prepared).mean_square .* moment
end

_gram(solver::_CatalogMomentsSolver, ::Nothing) = solver.gram
function _gram(solver::_CatalogMomentsSolver, weights::AbstractVector)
    intensity = _catalog(solver.prepared).intensity
    return (intensity .* weights') * transpose(intensity)
end

# The spectrum alone needs neither distances nor the total rate.
function (prepared::_PreparedCatalog)(Λ::NamedTuple)
    kernel = _redshift_integrand(prepared, Λ).kernel
    weights, _ = _draw_weights(prepared, Λ; strict = true)
    return _strain_psd(prepared, kernel, weights)
end

function _catalog_moments(solver::_CatalogMomentsSolver, Λ::NamedTuple; strict::Bool)
    prepared = solver.prepared
    state = _redshift_integrand(prepared, Λ)
    sol = _distance_solution(prepared, state)
    weights, ess = _draw_weights(prepared, Λ; strict)
    return (;
        strain_psd = _strain_psd(prepared, state.kernel, weights),
        intensity_second_moment_rate = _second_moment(
            prepared,
            _gram(solver, weights),
            _second_moment_weights(prepared, state, sol),
        ),
        observer_merger_rate = _observer_merger_rate(prepared, state, sol),
        importance_relative_ess = ess,
    )
end

(solver::_CatalogMomentsSolver)(Λ::NamedTuple) = _catalog_moments(solver, Λ; strict = true)

# Skip the second moment when moments are asked only for the mean.
_spectral_density(
    background::BackgroundMoments{<:_CatalogMomentsSolver},
    Λ::NamedTuple,
) = background.solver.prepared(Λ)

# Likelihood evaluations reject bad importance ratios through a NaN ESS instead of throwing.
function _evaluate(background::BackgroundSpectrum{<:_PreparedCatalog}, Λ::NamedTuple)
    prepared = background.solver
    state = _redshift_integrand(prepared, Λ)
    weights, ess = _draw_weights(prepared, Λ; strict = false)
    return (;
        strain_psd = _strain_psd(prepared, state.kernel, weights),
        intensity_second_moment_rate = nothing,
        observer_merger_rate = _observer_merger_rate(
            prepared,
            state,
            _distance_solution(prepared, state),
        ),
        importance_relative_ess = ess,
    )
end

_evaluate(
    background::BackgroundMoments{<:_CatalogMomentsSolver},
    Λ::NamedTuple,
) = _catalog_moments(background.solver, Λ; strict = false)

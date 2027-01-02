# Importance weights, validation, and Kish effective sample size diagnostics.

# NaN or +Inf log weights are bugs in the target density, not a statistical property of
# the sample. `-Inf` (a draw outside the target's support) is legitimate.
_isbad_log_weight(value) = isnan(value) || value == Inf

function _check_log_weights(log_weights::AbstractVector{<:Real})
    for (index, value) in pairs(log_weights)
        _isbad_log_weight(value) &&
            throw(ArgumentError(
                "log importance weight $index is $value; the target density must return " *
                    "finite values or -Inf",
            ))
    end
    return log_weights
end

"""
Kish effective sample size as a fraction of the draw count. Zero when every draw lies
outside the target's support (all `-Inf`); NaN or `+Inf` log weights throw, unless
`strict = false`, which returns `NaN` so a sampler can reject the point instead of aborting.
"""
function relative_ess(log_weights::AbstractVector{<:Real}; strict::Bool = true)
    isempty(log_weights) && throw(ArgumentError("log_weights must not be empty"))
    if strict
        _check_log_weights(log_weights)
    elseif any(_isbad_log_weight, log_weights)
        return float(eltype(log_weights))(NaN)
    end
    offset = maximum(log_weights)
    isfinite(offset) || return zero(float(eltype(log_weights)))
    weights = exp.(log_weights .- offset)
    return sum(weights)^2 / (length(log_weights) * sum(abs2, weights))
end

function _catalog_target(catalog, population)
    target = _check_intrinsic_population(population)
    proposal = catalog.proposal
    issetequal(colnames(target), colnames(proposal)) ||
        throw(ArgumentError(
            "the target population has columns $(colnames(target)), but the catalog " *
                "proposal has $(colnames(proposal))",
        ))
    return target
end

# Draw weights and relative ESS for one `Λ`. `MonteCarlo` folds equal weights into
# `prepared.precomputed`, so it never allocates a length-n vector. `strict = false` lets
# NaN/`+Inf` propagate as a NaN ESS during sampling instead of throwing.
_draw_weights(::_MonteCarloPrepared, ::NamedTuple; strict::Bool) = (nothing, 1.0)

function _draw_weights(prepared::_ImportancePrepared, Λ::NamedTuple; strict::Bool)
    catalog = _catalog(prepared)
    target = _catalog_target(catalog, prepared.background.intrinsic(Λ))
    log_ratios = logpdf(target, catalog.intrinsic) .- prepared.precomputed
    ess = relative_ess(log_ratios; strict)
    return exp.(log_ratios) ./ length(log_ratios), ess
end

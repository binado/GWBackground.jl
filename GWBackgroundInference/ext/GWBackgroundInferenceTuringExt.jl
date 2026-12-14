module GWBackgroundInferenceTuringExt

using GWBackgroundInference: GWBackgroundInference, AbstractNoiseModel, _evaluate, _evaluate_compressed,
    _finite_moments, _prepare_likelihood, distribution
using LinearAlgebra: PosDefException
using Turing

# Reject invalid proposals without hiding unrelated model errors.
function _proposal(obs, m)
    _finite_moments(m) || return nothing
    try
        return distribution(obs, m)
    catch err
        err isa PosDefException || rethrow()
        return nothing
    end
end

function GWBackgroundInference.gwbackground_turing_model(
        model, obs::AbstractNoiseModel, data::AbstractVector, prior_model
    )
    return _turing_model(prior_model, model, obs, data, _prepare_likelihood(model, obs, data))
end

_turing_model(prior_model, model, obs, data, ::Nothing) = _direct_model(model, obs, data, prior_model)
_turing_model(prior_model, model, obs, data, likelihood) = _compressed_model(likelihood, prior_model)

@model function _direct_model(model, obs, data, prior_model)
    Λ ~ to_submodel(prior_model, false)
    m, ess = _evaluate(model, Λ, obs; strict = false)
    if ess !== nothing
        total_merger_rate := m.total_merger_rate
        importance_relative_ess := ess
    end
    d = _proposal(obs, m)
    if d === nothing
        Turing.@addlogprob! -Inf
        return nothing
    end
    data ~ d
    return nothing
end

@model function _compressed_model(likelihood, prior_model)
    Λ ~ to_submodel(prior_model, false)
    m, ess = _evaluate_compressed(likelihood, Λ; strict = false)
    total_merger_rate := m.total_merger_rate
    importance_relative_ess := ess
    Turing.@addlogprob! (; loglikelihood = m.loglikelihood)
    return nothing
end

end

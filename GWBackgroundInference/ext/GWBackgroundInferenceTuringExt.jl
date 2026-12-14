module GWBackgroundInferenceTuringExt

using GWBackgroundInference: GWBackgroundInference, AbstractNoiseModel, _evaluate, _finite_moments,
    _prepare_likelihood, distribution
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
    likelihood = _prepare_likelihood(model, obs, data)
    return _gwbackground_model(model, obs, data, prior_model, likelihood)
end

@model function _gwbackground_model(model, obs, data, prior_model, likelihood)
    Λ ~ to_submodel(prior_model, false)
    m, ess = _evaluate(model, Λ, obs, likelihood; strict = false)
    if ess !== nothing
        total_merger_rate := m.total_merger_rate
        importance_relative_ess := ess
    end
    if likelihood === nothing
        d = _proposal(obs, m)
        if d === nothing
            Turing.@addlogprob! -Inf
            return nothing
        end
        data ~ d
    else
        Turing.@addlogprob! (; loglikelihood = m.loglikelihood)
    end
    return nothing
end

end

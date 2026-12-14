module GWBackgroundInferenceTuringExt

using GWBackgroundInference: GWBackgroundInference, AbstractNoiseModel, _evaluate, _finite_moments, distribution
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

@model function GWBackgroundInference.gwbackground_turing_model(
        model, obs::AbstractNoiseModel, data::AbstractVector, prior_model
    )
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

end

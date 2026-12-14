module GWBackgroundTuringExt

using GWBackground: GWBackground, _AbstractCrossCorrelationLikelihood, _evaluate_likelihood
using Turing

function GWBackground.gwbackground_turing_model(
        ℒ::_AbstractCrossCorrelationLikelihood, prior_model
    )
    return _gwbackground_turing_model(ℒ, prior_model)
end

@model function _gwbackground_turing_model(ℒ, prior_model)
    Λ ~ to_submodel(prior_model, false)
    result = _evaluate_likelihood(ℒ, Λ)
    if result.total_merger_rate !== nothing
        total_merger_rate := result.total_merger_rate
    end
    if result.importance_relative_ess !== nothing
        importance_relative_ess := result.importance_relative_ess
    end
    Turing.@addlogprob! (; loglikelihood = result.loglikelihood)
    return nothing
end

end

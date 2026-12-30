module GWBackgroundDynamicPPLExt

using GWBackground: GWBackground, _AbstractLikelihood, _evaluate_likelihood
using DynamicPPL: @addlogprob!, @model, to_submodel

function GWBackground.gwbackground_turing_model(ℒ::_AbstractLikelihood, prior_model)
    return _gwbackground_turing_model(ℒ, prior_model)
end

@model function _gwbackground_turing_model(ℒ, prior_model)
    Λ ~ to_submodel(prior_model, false)
    result = _evaluate_likelihood(ℒ, Λ)
    if result.observer_merger_rate !== nothing
        observer_merger_rate := result.observer_merger_rate
    end
    if result.importance_relative_ess !== nothing
        importance_relative_ess := result.importance_relative_ess
    end
    @addlogprob! (; loglikelihood = result.loglikelihood)
    return nothing
end

end

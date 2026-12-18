import numpy as np
import pytensor.tensor as pt

from bambi.backend.pymc.links import logit
from bambi.backend.pymc.transform.register import transforms_registry
from bambi.families.builtin import (
    AdjacentCategory,
    Beta,
    BetaBinomial,
    Bernoulli,
    Categorical,
    ContinuationRatio,
    Cumulative,
    CureExponential,
    CureGamma,
    CureWeibullPH,
    CureWeibull,
    Exponential,
    Gamma,
    HurdleGamma,
    Multinomial,
    OrderedBeta,
    OrderedStereotype,
    StoppingRatio,
    Weibull,
    WeibullPH,
)


@transforms_registry.transform_predictor(AdjacentCategory, "p")
def _(predictor, parameters, inverse_link):
    # q_k = P(Y = k + 1 | Y in {k, k + 1}) = F(predictor - threshold_k)
    threshold = parameters["threshold"]
    if predictor == 0:
        # An additive predictor with no predictors, e.g. p ~ 0.
        # shape: (K, )
        predictor = -threshold
    else:
        # (n, ) -> (n, 1) to compare each observation with K thresholds, giving (n, K).
        predictor = pt.shape_padright(predictor) - threshold

    # q_k / (1 - q_k) = p_{k+1} / p_k, where p_k = P(Y = k).
    if inverse_link is logit:
        # With a logit link, the predictor already gives the adjacent log odds.
        log_odds = predictor
    else:
        probability = inverse_link(predictor)
        log_odds = pt.log(probability) - pt.log1p(-probability)

    # Cumulative sums give log(p_k / p_1). The first category has log weight zero.
    log_weights = pt.concatenate(
        [pt.zeros_like(log_odds[..., :1]), pt.cumsum(log_odds, axis=-1)], axis=-1
    )

    # Softmax normalizes these relative weights into category probabilities.
    return pt.special.softmax(log_weights, axis=-1)


@transforms_registry.transform_parameters(AdjacentCategory)
def _(parameters):
    return {"p": parameters["p"]}


@transforms_registry.transform_data(Bernoulli)
def _(data):
    if not np.all(np.isin(data, (0, 1))):
        raise ValueError("Numeric response must be all 0 and 1 for 'bernoulli' family")
    return {"observed": data}


@transforms_registry.transform_parameters(Beta)
def _(parameters):
    mu = parameters["mu"]
    kappa = parameters["kappa"]
    return {"alpha": mu * kappa, "beta": (1 - mu) * kappa}


@transforms_registry.transform_parameters(BetaBinomial)
def _(parameters):
    mu = parameters["mu"]
    kappa = parameters["kappa"]
    return {"alpha": mu * kappa, "beta": (1 - mu) * kappa}


@transforms_registry.transform_predictor(Categorical, "p")
@transforms_registry.transform_predictor(Multinomial, "p")
def _probabilities_from_reference_logits(predictor, _parameters, inverse_link):
    # Add the reference category to K logits: (n, K) -> (n, K + 1).
    zeros = pt.zeros((predictor.shape[0], 1))
    return inverse_link(pt.concatenate((zeros, predictor), axis=-1))


@transforms_registry.transform_predictor(ContinuationRatio, "p")
def _(predictor, parameters, inverse_link):
    # q_k = P(Y > k | Y >= k) = F(predictor - threshold_k)
    threshold = parameters["threshold"]
    if predictor == 0:
        # An additive predictor with no predictors, e.g. p ~ 0.
        # shape: (K, )
        predictor = -threshold
    else:
        # (n, ) -> (n, 1) to compare each observation with K thresholds, giving (n, K).
        predictor = pt.shape_padright(predictor) - threshold

    continuation = inverse_link(predictor)
    stopping = 1 - continuation
    survival = pt.cumprod(continuation, axis=-1)
    return pt.concatenate(
        [
            stopping[..., :1],
            stopping[..., 1:] * survival[..., :-1],
            survival[..., -1:],
        ],
        axis=-1,
    )


@transforms_registry.transform_parameters(ContinuationRatio)
def _(parameters):
    return {"p": parameters["p"]}


@transforms_registry.transform_predictor(Cumulative, "p")
def _(predictor, parameters, inverse_link):
    # P(Y = k) = F(threshold_k - predictor) - F(threshold_{k - 1} - predictor)
    threshold = parameters["threshold"]

    if predictor == 0:
        # When the model does not have any predictors. PyMC will reshape accordingly.
        predictor = threshold
    else:
        # (n, ) -> (n, 1) to compare each observation with K thresholds, giving (n, K).
        predictor = threshold - pt.shape_padright(predictor)

    probability = inverse_link(predictor)
    # K cumulative probabilities define K + 1 categories: (..., K) -> (..., K + 1).
    probability = pt.concatenate(
        [
            pt.shape_padright(probability[..., 0]),
            probability[..., 1:] - probability[..., :-1],
            pt.shape_padright(1 - probability[..., -1]),
        ],
        axis=-1,
    )

    return probability


@transforms_registry.transform_predictor(Cumulative, "threshold")
def _(predictor, _parameters, inverse_link):
    # The first cutpoint is free, while positive gaps order the remaining cutpoints.
    predictor = inverse_link(predictor)
    increments = pt.concatenate([predictor[..., :1], pt.softplus(predictor[..., 1:])], axis=-1)
    return pt.cumsum(increments, axis=-1)


@transforms_registry.transform_parameters(Cumulative)
def _(parameters):
    return {"p": parameters["p"]}


@transforms_registry.transform_parameters(Exponential)
def _(parameters):
    return {"lam": 1 / parameters["mu"]}


@transforms_registry.transform_parameters(Gamma)
def _(parameters):
    return {
        "mu": parameters["mu"],
        "sigma": parameters["mu"] / (parameters["alpha"] ** 0.5),
    }


@transforms_registry.transform_parameters(HurdleGamma)
def _(parameters):
    return {
        "mu": parameters["mu"],
        "sigma": parameters["mu"] / (parameters["alpha"] ** 0.5),
        "psi": parameters["psi"],
    }


@transforms_registry.transform_parameters(OrderedBeta)
def _(parameters):
    # Cutpoints are sampled unconstrained. The exponential guarantees c0 < c1.
    cut0 = parameters["cut0"]
    return {
        "mu": parameters["mu"],
        "kappa": parameters["kappa"],
        "c0": cut0,
        "c1": cut0 + pt.exp(parameters["logdelta"]),
    }


@transforms_registry.transform_predictor(OrderedStereotype, "p")
def _(predictor, parameters, _inverse_link):
    # K positive increments summing to one give 0 = phi_1 < ... < phi_{K+1} = 1.
    # (..., K) -> (..., K + 1)
    delta = parameters["delta"]
    phi = pt.concatenate(
        [
            pt.zeros_like(delta[..., :1]),
            pt.cumsum(delta[..., :-1], axis=-1),
            pt.ones_like(delta[..., :1]),
        ],
        axis=-1,
    )

    # Fix alpha_1 = 0. The remaining category intercepts are free.
    # (..., K) -> (..., K + 1)
    alpha = parameters["alpha"]
    alpha = pt.concatenate([pt.zeros_like(alpha[..., :1]), alpha], axis=-1)

    if predictor == 0:
        # With no predictors, eta = 0 and the category log weights reduce to alpha.
        # shape: (..., K + 1)
        log_weights = alpha
    else:
        # log(p_c / p_1) = alpha_c + phi_c * eta.
        # (n, ) -> (n, 1) to broadcast across K + 1 categories, giving (n, K + 1).
        log_weights = alpha + phi * pt.shape_padright(pt.as_tensor_variable(predictor))

    return pt.special.softmax(log_weights, axis=-1)


@transforms_registry.transform_predictor(OrderedStereotype, "delta")
def _(predictor, _parameters, inverse_link):
    # Add the reference logit for the K increments: (..., K - 1) -> (..., K).
    reference = pt.zeros((*predictor.shape[:-1], 1), dtype=predictor.dtype)
    return inverse_link(pt.concatenate([reference, predictor], axis=-1))


@transforms_registry.transform_parameters(OrderedStereotype)
def _(parameters):
    return {"p": parameters["p"]}


@transforms_registry.transform_predictor(StoppingRatio, "p")
def _(predictor, parameters, inverse_link):
    # P(Y = k) = F(threshold_k - predictor) * prod_(j=1)^(k-1)(1 - F(threshold_j - predictor))
    threshold = parameters["threshold"]

    if predictor == 0:
        # An additive predictor with no predictors, e.g. p ~ 0.
        # shape: (K, )
        predictor = threshold
    else:
        # (n, ) -> (n, 1) to compare each observation with K thresholds, giving (n, K).
        predictor = threshold - pt.shape_padright(predictor)

    probability = inverse_link(predictor)
    survival = pt.cumprod(1 - probability, axis=-1)
    return pt.concatenate(
        [
            probability[..., :1],
            probability[..., 1:] * survival[..., :-1],
            survival[..., -1:],
        ],
        axis=-1,
    )


@transforms_registry.transform_parameters(StoppingRatio)
def _(parameters):
    return {"p": parameters["p"]}


@transforms_registry.transform_parameters(Weibull)
def _(parameters):
    mu = parameters["mu"]
    alpha = parameters["alpha"]
    return {
        "alpha": alpha,
        "beta": mu / pt.gamma(1 + 1 / alpha),
    }


@transforms_registry.transform_parameters(WeibullPH)
def _(parameters):
    alpha = parameters["alpha"]
    # PyMC parametrization implies S(t) = exp(-(t / beta)**alpha),
    # but we want S(t) = exp(-lam * t**alpha).
    # So we have beta^(-alpha) = lam, or beta = lam^(-1 / alpha).
    return {"alpha": alpha, "beta": parameters["lam"] ** (-1 / alpha)}


@transforms_registry.transform_parameters(CureWeibull)
def _(parameters):
    alpha = parameters["alpha"]
    return {
        "alpha": alpha,
        "beta": parameters["mu"] / pt.gamma(1 + 1 / alpha),
        "cure": parameters["cure"],
    }


@transforms_registry.transform_parameters(CureExponential)
def _(parameters):
    return {"lam": 1 / parameters["mu"], "cure": parameters["cure"]}


@transforms_registry.transform_parameters(CureGamma)
def _(parameters):
    return {
        "mu": parameters["mu"],
        "sigma": parameters["mu"] / parameters["alpha"] ** 0.5,
        "cure": parameters["cure"],
    }


@transforms_registry.transform_parameters(CureWeibullPH)
def _(parameters):
    return {
        "alpha": parameters["alpha"],
        "beta": parameters["lam"] ** (-1 / parameters["alpha"]),
        "cure": parameters["cure"],
    }

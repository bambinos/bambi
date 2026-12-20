from copy import copy
import warnings

import numpy as np

from bambi.families.builtin import (
    Bernoulli,
    Binomial,
    Cumulative,
    Gaussian,
    StudentT,
    VonMises,
)
from bambi.parameters import MarginalParameter, parameter_references
from bambi.priors.prior import Prior
from bambi.priors.r2d2 import R2D2
from bambi.utils import interaction_axes

_NORMAL_STD = 2.5


def scale_priors(model, parameters=None):
    if parameters is None:
        parameters = model.parameters
    main_parameter = parameters[model.family.likelihood.parent]

    # R2D2 controls predictor scaling independently of the model's automatic priors.
    for block in main_parameter.blocks.values():
        prior = block.prior
        if isinstance(prior, R2D2):
            for name in block.names:
                term = main_parameter.terms[name]
                if prior.scale and term.kind != "intercept":
                    prior.scale_factors[name] = _safe_inverse_std(
                        term.predictor, axis=0, context=f"term '{name}'"
                    )
                else:
                    prior.scale_factors[name] = np.ones(term.predictor.shape[1:])

    if not model.auto_scale:
        return

    if isinstance(model.family, (Gaussian, StudentT)):
        response = model.response_term
        observed = response.data
        if (
            response.is_censored
            or response.is_truncated
            or response.is_constrained
            or response.is_weighted
        ):
            # The remaining columns contain censoring statuses, bounds, or weights,
            # not observations.
            observed = observed[:, 0]
        response_mean = np.mean(observed)
        response_std = np.std(observed)
    else:
        response_mean = 0
        response_std = 1

    # Scale marginal parameters
    _scale_marginal_parameters(model, parameters, response_std)

    if main_parameter.is_nonlinear:
        return

    common_terms = main_parameter.common_terms
    common_sigmas = {}

    # Scale common terms.
    for name, term in common_terms.items():
        if _can_scale_common_prior(term.prior):
            _scale_common_normal(model, term, response_std)
            common_sigmas[name] = term.prior.args["sigma"]

    # Statistics common to both intercept and group-specific terms
    intercept_stats = _get_normal_intercept_stats(
        common_terms, common_sigmas, response_mean, response_std
    )

    # Scale intercept.
    intercept = main_parameter.intercept_term
    if intercept is not None and _can_scale_common_prior(intercept.prior):
        _scale_intercept_normal(model, intercept, intercept_stats)

    # Scale group-specific terms.
    for term in main_parameter.group_specific_terms.values():
        if not _can_auto_scale(term.prior):
            continue

        if getattr(term.prior.args.get("sigma"), "name", None) == "HalfNormal":
            _scale_group_specific_half_normal(term, intercept_stats, response_std)

    # Smooth terms share their prior dictionaries until all scales are known.
    smooth_updates = [
        (term, _scale_smooth_priors(term, response_std, intercept_stats))
        for term in main_parameter.smooth_terms.values()
    ]
    for term, scaled in smooth_updates:
        term.prior.update(scaled)


def _scale_marginal_parameters(model, parameters, response_std):
    """Scale priors for response parameters when the family requires it."""
    if isinstance(model.family, (Gaussian, StudentT)):
        sigma = parameters["sigma"]
        if isinstance(sigma, MarginalParameter) and _can_auto_scale(sigma.prior):
            sigma.prior = Prior("HalfStudentT", nu=4, sigma=response_std)
    elif isinstance(model.family, VonMises):
        kappa = parameters["kappa"]
        if isinstance(kappa, MarginalParameter) and _can_auto_scale(kappa.prior):
            kappa.prior = Prior("HalfStudentT", nu=4, sigma=response_std)
    elif isinstance(model.family, Cumulative):
        threshold = parameters["threshold"]
        if (
            isinstance(threshold, MarginalParameter)
            and _can_auto_scale(threshold.prior)
            and threshold.prior.name == "Normal"
        ):
            response_level_n = len(model.response_term.levels)
            mu = np.round(np.linspace(-2, 2, num=response_level_n - 1), 2)
            threshold.prior = _scale_prior(threshold.prior, mu=mu, sigma=1, transform="ordered")


def _scale_common_normal(model, term, response_std):
    mu, sigma = _get_common_term_stats(term, model, response_std)

    if term.kind == "interaction" and np.size(sigma) > 1:
        # Two-way interaction: (C1 * C2, ) -> (C1, C2).
        shape = _interaction_shape(term.term)
        mu = mu.reshape(shape)
        sigma = sigma.reshape(shape)
    term.prior = _scale_prior(term.prior, mu=mu, sigma=sigma)


def _scale_intercept_normal(model, term, intercept_stats):
    if _is_bernoulli_and_sigmoid_like(model):
        mu, sigma = 0, 1.5
    else:
        mu, sigma = intercept_stats

    term.prior = _scale_prior(term.prior, mu=mu, sigma=sigma)


def _scale_group_specific_half_normal(term, intercept_stats, response_std):
    if term.kind == "intercept":
        _, sigma = intercept_stats
    else:
        # Recreate the corresponding common effect data.
        if len(term.predictor.shape) == 2:
            data_as_common = term.predictor
        else:
            data_as_common = term.predictor[:, None]
        sigma = np.zeros(data_as_common.shape[1])
        for i, value in enumerate(data_as_common.T):
            sigma[i] = _get_normal_slope_sigma(value, response_std)

    sigma = np.squeeze(np.atleast_1d(sigma))
    if term.expr.kind == "interaction" and sigma.size > 1:
        # (C1 * C2, ) -> (C1, C2) for a two-way interaction shared across G groups.
        sigma = sigma.reshape(_interaction_shape(term.expr))
    hyperprior = _scale_prior(term.prior.args["sigma"], sigma=sigma)
    term.prior = _scale_prior(term.prior, sigma=hyperprior)


def _scale_smooth_priors(term, response_std, intercept_stats):
    """Scale priors for a smooth term's constant, linear and curvature components."""
    prior = term.prior
    scaled = {}

    constant = prior.get("constant")
    if _can_auto_scale(constant) and constant.name == "Normal":
        mu, sigma = intercept_stats
        scaled["constant"] = _scale_prior(constant, mu=mu, sigma=sigma)

    # Not all smooth terms have a linear component.
    linear = prior.get("linear")
    if _can_auto_scale(linear) and linear.name == "Normal":
        linear_index = term.null_space_dimension - 1
        if term.by_levels is None:
            linear_sigma = _get_normal_slope_sigma(term.data[:, linear_index], response_std)
        else:
            linear_sigma = [
                _get_normal_slope_sigma(
                    term.data[
                        term.transform.by_indexes == i, i * term.basis_dimension + linear_index
                    ],
                    response_std,
                )
                for i in range(len(term.by_levels))
            ]
        scaled["linear"] = _scale_prior(linear, mu=0, sigma=linear_sigma)

    curvature = prior["curvature"]
    if _can_auto_scale(curvature) and curvature.name == "Normal":
        sigma = curvature.args.get("sigma")
        if _can_auto_scale(sigma) and sigma.name == "HalfNormal":
            hyperprior = _scale_prior(sigma, sigma=response_std)
            scaled["curvature"] = _scale_prior(curvature, sigma=hyperprior)
    return scaled


def _get_common_term_stats(term, model, response_std):
    is_sigmoid_like = _is_bernoulli_and_sigmoid_like(model)
    is_interaction = term.kind == "interaction"
    is_categorical = term.categorical
    all_categoric_interaction = is_interaction and all(
        component.kind == "categoric" for component in term.term.components
    )

    if term.data.ndim == 1:
        mu = 0
        if not is_sigmoid_like:
            sigma = _get_normal_slope_sigma(term.data, response_std)
        elif all_categoric_interaction or is_categorical:
            sigma = 1
        else:
            sigma = _safe_inverse_std(term.data, axis=0, context=f"common term '{term.name}'")

        return mu, sigma

    # 2D term
    n_cols = term.data.shape[1]
    mu = np.zeros(n_cols)

    if not is_sigmoid_like:
        sigma = np.array([_get_normal_slope_sigma(col, response_std) for col in term.data.T])
        return mu, sigma

    if all_categoric_interaction or is_categorical:
        sigma = np.ones(n_cols)
    elif is_interaction:
        # Use std of the marginal numerical variable
        shared_sigma = _safe_inverse_std(
            np.sum(term.data, axis=1),
            context=f"interaction term '{term.name}' (marginal numerical variable)",
        )
        sigma = np.full(n_cols, shared_sigma)
    else:
        sigma = _safe_inverse_std(term.data, axis=0, context=f"common term '{term.name}'")

    return mu, sigma


def _get_normal_intercept_stats(common_terms, common_sigmas, response_mean, response_std):
    """Compute the mean and scale for a Normal intercept prior."""
    mu = response_mean
    sigma = _NORMAL_STD * response_std

    if common_sigmas:
        # Flatten interaction scales to match the column order of the design matrix.
        sigmas = np.concatenate([np.ravel(scale) for scale in common_sigmas.values()])
        x_mean = np.hstack([common_terms[name].data.mean(axis=0) for name in common_sigmas])
        sigma = (sigma**2 + np.dot(sigmas**2, x_mean**2)) ** 0.5
    return mu, sigma


def _get_normal_slope_sigma(x, response_std):
    """Compute the scale for a Normal slope prior."""
    inv_x_std = _safe_inverse_std(x, context="a slope term")
    return _NORMAL_STD * response_std * inv_x_std


def _can_auto_scale(prior):
    # Replacing a parameter reference with a number would disconnect it from the graph.
    return isinstance(prior, Prior) and prior.auto_scale and not parameter_references(prior)


def _can_scale_common_prior(prior):
    return (
        _can_auto_scale(prior)
        and prior.name == "Normal"
        and not any(isinstance(arg, Prior) for arg in prior.args.values())
    )


def _scale_prior(prior, **kwargs):
    scaled = copy(prior)
    scaled.args = prior.args.copy()
    scaled.update(**kwargs)
    return scaled


def _is_bernoulli_and_sigmoid_like(model):
    is_bernoulli_like = isinstance(model.family, (Bernoulli, Binomial))
    if not is_bernoulli_like:
        return False

    is_sigmoid_like = getattr(model.family.link.get("p"), "name", None) in ("logit", "probit")
    return is_sigmoid_like


def _interaction_shape(expr):
    return tuple(len(labels) for _, labels in interaction_axes(expr.components))


def _safe_inverse_std(x, context, axis=None):
    x_std = np.std(x, axis=axis)
    zero_std = np.isclose(x_std, 0)

    if np.any(zero_std):
        if np.ndim(x_std) == 0:
            details = "std=0"
            x_std = 1.0
        else:
            zero_count = int(np.sum(zero_std))
            details = f"{zero_count} column(s) with std=0"
            x_std = np.where(zero_std, 1.0, x_std)

        warnings.warn(
            f"Detected {details} while scaling priors for {context}. "
            "Using std=1 for zero-variance data to avoid division by zero.",
            RuntimeWarning,
            stacklevel=2,
        )

    return 1 / x_std

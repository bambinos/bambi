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
from bambi.parameters import ConditionalParameter, MarginalParameter
from bambi.priors.prior import Prior

_NORMAL_STD = 2.5
_PROBABILITY_LINKS = ("logit", "probit")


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


def _is_bernoulli_and_sigmoid_like(model):
    is_bernoulli_like = isinstance(model.family, (Bernoulli, Binomial))
    if not is_bernoulli_like:
        return False

    is_sigmoid_like = getattr(model.family.link.get("p"), "name", None) in _PROBABILITY_LINKS
    return is_sigmoid_like


def _get_normal_intercept_stats(common_terms, common_priors, response_mean, response_std):
    """Compute the mean and scale for a Normal intercept prior."""
    mu = response_mean
    sigma = _NORMAL_STD * response_std

    # Only adjust sigma if there is at least one Normal prior for a common term.
    if common_priors:
        sigmas = np.hstack([prior["sigma"] for prior in common_priors.values()])
        x_mean = np.hstack([common_terms[term].data.mean(axis=0) for term in common_priors])
        sigma = (sigma**2 + np.dot(sigmas**2, x_mean**2)) ** 0.5
    return mu, sigma


def _get_normal_slope_sigma(x, response_std):
    """Compute the scale for a Normal slope prior."""
    inv_x_std = _safe_inverse_std(x, context="a slope term")
    return _NORMAL_STD * response_std * inv_x_std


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


def _scale_marginal_parameters(model, response_std):
    """Scale priors for response parameters when the family requires it."""
    if isinstance(model.family, (Gaussian, StudentT)):
        sigma = model.parameters["sigma"]
        if isinstance(sigma, MarginalParameter) and getattr(sigma.prior, "auto_scale", False):
            sigma.prior = Prior("HalfStudentT", nu=4, sigma=response_std)
    elif isinstance(model.family, VonMises):
        kappa = model.parameters["kappa"]
        if isinstance(kappa, MarginalParameter) and getattr(kappa.prior, "auto_scale", False):
            kappa.prior = Prior("HalfStudentT", nu=4, sigma=response_std)
    elif isinstance(model.family, Cumulative):
        threshold = model.parameters["threshold"]
        if (
            isinstance(threshold, MarginalParameter)
            and threshold.prior.name == "Normal"
            and getattr(threshold.prior, "auto_scale", False)
        ):
            response_level_n = len(model.response_term.levels)
            mu = np.round(np.linspace(-2, 2, num=response_level_n - 1), 2)
            threshold.prior = threshold.prior.update(
                mu=mu, sigma=1, transform="ordered", inplace=False
            )


def _moderate_common_scales(common_terms, common_priors):
    if not common_priors:
        return

    slope_scales_at_mean = np.hstack(
        [
            common_terms[name].data.mean(axis=0) * args["sigma"]
            for name, args in common_priors.items()
        ]
    )
    # With tau=1, the slope contribution at the training means has prior variance below one.
    variance_at_mean = np.sum(slope_scales_at_mean**2)
    factor = 1 / np.sqrt(1 + variance_at_mean)
    for args in common_priors.values():
        args["sigma"] = args["sigma"] * factor


def _scale_auxiliary_probability_priors(model):
    for name, parameter in model.parameters.items():
        if (
            not isinstance(parameter, ConditionalParameter)
            or parameter.is_parent
            or parameter.is_nonlinear
            or parameter.intercept_term is None
            or model.family.link[name].name not in _PROBABILITY_LINKS
        ):
            continue

        common_terms = parameter.common_terms
        common_priors = {}
        for term_name, term in common_terms.items():
            if term.prior.auto_scale and term.prior.name == "Normal":
                if all(component.kind == "categoric" for component in term.components):
                    sigma = 1.0
                else:
                    sigma = _safe_inverse_std(
                        term.data, context=f"common term '{term.name}'", axis=0
                    )
                common_priors[term_name] = {"mu": 0, "sigma": sigma}

        _moderate_common_scales(common_terms, common_priors)
        for term_name, args in common_priors.items():
            term = common_terms[term_name]
            term.prior = term.prior.update(**args, inplace=False)


def _scale_intercept_normal(model, term, intercept_stats):
    if _is_bernoulli_and_sigmoid_like(model):
        mu, sigma = 0, 1.5
    else:
        mu, sigma = intercept_stats

    term.prior = term.prior.update(mu=mu, sigma=sigma, inplace=False)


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
    prior = term.prior.update(inplace=False)
    prior.args["sigma"].update(sigma=np.squeeze(np.atleast_1d(sigma)))
    term.prior = prior


def _scale_smooth_term_normal(term, response_std, intercept_stats):
    """Scale priors for a smooth term's constant, linear and curvature components."""
    prior = term.prior
    updates = {}

    constant = prior.get("constant")
    if isinstance(constant, Prior) and constant.auto_scale and constant.name == "Normal":
        mu, sigma = intercept_stats
        updates["constant"] = constant.update(mu=mu, sigma=sigma, inplace=False)

    # Not all smooth terms have a linear component.
    linear = prior.get("linear")
    if isinstance(linear, Prior) and linear.auto_scale and linear.name == "Normal":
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
        updates["linear"] = linear.update(mu=0, sigma=linear_sigma, inplace=False)

    curvature = prior["curvature"]
    if isinstance(curvature, Prior) and curvature.auto_scale and curvature.name == "Normal":
        sigma = curvature.args.get("sigma")
        if isinstance(sigma, Prior) and sigma.name == "HalfNormal" and sigma.auto_scale:
            curvature = curvature.update(inplace=False)
            curvature.args["sigma"].update(sigma=response_std)
            updates["curvature"] = curvature

    if updates:
        term.prior = prior | updates


def scale_priors(model):
    if isinstance(model.family, (Gaussian, StudentT)):
        response = model.response_term
        observed = response.data
        if response.is_censored or response.is_truncated or response.is_constrained:
            # The remaining columns contain censoring statuses or bounds, not observations.
            observed = observed[:, 0]
        response_mean = np.mean(observed)
        response_std = np.std(observed)
    else:
        response_mean = 0
        response_std = 1

    # Scale marginal parameters
    _scale_marginal_parameters(model, response_std)
    _scale_auxiliary_probability_priors(model)

    parent = model.family.likelihood.parent
    main_parameter = model.parameters[parent]
    if main_parameter.is_nonlinear:
        return

    has_intercept = main_parameter.intercept_term is not None
    common_terms = main_parameter.common_terms
    common_priors = {}

    # Scale common terms.
    for name, term in common_terms.items():
        auto_scale = getattr(term.prior, "auto_scale", False)
        is_normal = getattr(term.prior, "name", None) == "Normal"
        if auto_scale and is_normal:
            mu, sigma = _get_common_term_stats(term, model, response_std)
            common_priors[name] = {"mu": mu, "sigma": sigma}

    if has_intercept and model.family.link[parent].name in _PROBABILITY_LINKS:
        _moderate_common_scales(common_terms, common_priors)

    for name, args in common_priors.items():
        term = common_terms[name]
        term.prior = term.prior.update(**args, inplace=False)

    # Statistics common to both intercept and group-specific terms
    intercept_stats = _get_normal_intercept_stats(
        common_terms, common_priors, response_mean, response_std
    )

    # Scale intercept.
    if has_intercept:
        term = main_parameter.intercept_term
        auto_scale = getattr(term.prior, "auto_scale", False)
        is_normal = getattr(term.prior, "name", None) == "Normal"
        if auto_scale and is_normal:
            _scale_intercept_normal(model, term, intercept_stats)

    # Scale group-specific terms.
    for term in main_parameter.group_specific_terms.values():
        auto_scale = getattr(term.prior, "auto_scale", False)
        is_half_normal = getattr(term.prior.args.get("sigma"), "name", None) == "HalfNormal"
        if auto_scale and is_half_normal:
            _scale_group_specific_half_normal(term, intercept_stats, response_std)

    # Scale smooth terms.
    for term in main_parameter.smooth_terms.values():
        _scale_smooth_term_normal(term, response_std, intercept_stats)

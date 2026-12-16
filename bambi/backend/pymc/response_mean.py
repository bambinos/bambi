"""Response expectations from the parameters computed by prediction."""

import numpy as np

from bambi.backend.pymc.terms.response import _argument_data_name
from bambi.families import builtin
from bambi.families.family import Family, _conditional_moments


def validate_response_mean(spec, model):
    """Reject unsupported predictions before replacing any inference data."""
    term = spec.response_term
    family = spec.family
    if term.is_censored or term.is_truncated or term.is_constrained or term.is_competing_risks:
        raise NotImplementedError(
            "'kind=response_mean' is not available for censored, truncated, constrained, "
            "or competing-risks responses."
        )
    if isinstance(family, (builtin.StudentT, builtin.LogLogistic)):
        raise NotImplementedError(
            "'kind=response_mean' requires a finite mean for all parameter values. "
            "Student-t requires nu > 1 and log-logistic requires alpha < 1."
        )
    if isinstance(
        family,
        (
            builtin.CureExponential,
            builtin.CureGamma,
            builtin.CureLogNormal,
            builtin.CureLogLogistic,
            builtin.CureWeibull,
            builtin.CureWeibullPH,
        ),
    ):
        raise NotImplementedError(
            "'kind=response_mean' is undefined for cure models because cured subjects "
            "never experience the event."
        )
    if type(family).moments is Family.moments or family.CIRCULAR or family.RESPONSE_NDIM:
        raise NotImplementedError(
            f"'kind=response_mean' is not available for the '{family.name}' family."
        )
    name = f"{term.label}_mean"
    if name in model.named_vars:
        raise ValueError(f"'{name}' is already a model variable. Choose another alias.")


def update_response_mean(spec, kind, posterior, predictions=None, new_data=None):
    """Use new observation parameters and trial counts with the fitted marginal draws."""
    term = spec.response_term
    target = posterior if predictions is None else predictions
    name = f"{term.label}_mean"
    # Parameter predictions can change when group effects are excluded. Only discard
    # means we created, never a coefficient or a user variable with the same name.
    generated = name in target and target[name].attrs.get("bambi_kind") == "response_mean"
    if kind != "response_mean":
        return target.drop_vars(name) if generated else target
    if name in target and not generated:
        raise ValueError(f"'{name}' already exists. Choose another response alias.")

    trials = None
    if new_data is not None and term.is_binomial:
        if "trials" in term.scalar_mapping:
            trials = np.full(target.sizes["__obs__"], term.data[0, 1])
        else:
            trials = new_data[_argument_data_name(term, "trials")]

    mean, _ = _conditional_moments(spec.family, spec, posterior, predictions, trials)
    mean = mean.transpose("chain", "draw", "__obs__").assign_attrs(bambi_kind="response_mean")
    return target.assign({name: mean})

import inspect
import warnings
from typing import Literal

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt

from formulae.terms.call_utils import CallVarsExtractor
from formulae.terms.call_resolver import LazyVariable, get_function_from_module
from pymc.distributions.continuous import TruncatedNormalRV
from pymc.distributions.truncated import TruncatedRV
from pymc.model.fgraph import fgraph_from_model, model_from_fgraph
from pymc.pytensorf import toposort_replace

from bambi.backend.pymc.utils import (
    get_distribution_from_likelihood,
    make_competing_risks_distribution,
    make_weighted_distribution,
)
from bambi.backend.pymc.transform import transforms_registry
from bambi.families.family import Family
from bambi.families.types import ResponseType
from bambi.terms.response import ResponseTerm


# pylint: disable=too-many-return-statements
def build_response_term(
    term: ResponseTerm, parameters: dict, family: Family, model: pm.Model
) -> None:
    distribution = get_distribution_from_likelihood(family.likelihood)

    # All families get coordinates for observation indexes.
    # Multidimensional models also get additional coords, if available.
    dims = tuple(model.__bambi_attrs__["response_coords_data"])
    if family.RESPONSE_NDIM > 0:
        dims = dims + tuple(model.__bambi_attrs__["response_coords"])

    transform_parameters = transforms_registry.get_parameter_transform(family)
    if transform_parameters is not None:
        parameters = transform_parameters(parameters)

    if term.is_censored:
        data_mapping = _build_censored_data(term, dims, model)
        dist = distribution.dist(**parameters)
        with model:
            pm.Censored(term.label, dist, **data_mapping, dims=dims)
        return None

    if term.is_competing_risks:
        data_mapping = _build_cr_data(term, dims, model)
        competing_risks_dist = make_competing_risks_distribution(distribution)
        with model:
            competing_risks_dist(term.label, **parameters, **data_mapping, dims=dims)
        return None

    if term.is_truncated or term.is_constrained:
        data_mapping = _build_truncated_data(term, dims, model)
        dist = distribution.dist(**parameters)
        with model:
            pm.Truncated(term.label, dist, **data_mapping, dims=dims)
        return None

    if term.is_weighted:
        data_mapping = _build_weighted_data(term, dims, model)
        weighted_dist = make_weighted_distribution(distribution)
        with model:
            weighted_dist(term.label, **data_mapping, **parameters, dims=dims)
        return None

    if term.is_counts:
        data_mapping = _build_counts_data(term, dims, model)
        with model:
            distribution(term.label, **parameters, **data_mapping, dims=dims)
        return None

    if term.is_binomial:
        data_mapping = _build_binomial_data(term, dims, model)
        with model:
            distribution(term.label, **parameters, **data_mapping, dims=dims)

        return None

    data = term.data
    if family.DATA_TYPE == ResponseType.BINARY and data.ndim > 1:
        # In a binary response model, when the user uses a categoric response without setting the
        # reference level, the data will be a 2D one-hot encoded matrix.
        # In that case, we select the corresponding column for the reference level.
        # Otherwise, the data is already a 1D binary array and no further action is needed.
        index = term.levels.index(term.reference)
        data = data[:, index]
    elif family.DATA_TYPE in (ResponseType.CATEGORICAL, ResponseType.ORDINAL):
        # In categorical and ordinal response models, the data is a 2D one-hot encoded matrix,
        # but PyMC needs a vector of observed category indices.
        data = np.nonzero(data)[1]

    transform_data = transforms_registry.get_data_transform(family)
    if transform_data is not None:
        data_mapping = transform_data(data)
    else:
        data_mapping = {"observed": data}

    data_vars = {}
    for name, value in data_mapping.items():
        if name == "observed":
            label = term.label + "_data"
        else:
            label = name + "_data"

        data_vars[name] = pm.Data(label, value, dims=dims, model=model)

    with model:
        distribution(term.label, **parameters, **data_vars, dims=dims)

    return None


Purpose = Literal["prediction", "log_likelihood"]


def _untruncate_response(response_name: str, model: pm.Model) -> pm.Model:
    """Return a copy of `model` with one truncated response made latent.

    The transformation preserves the response as an observed RV and removes the now-disconnected
    bound data containers.
    """
    fgraph, memo = fgraph_from_model(model)
    response = memo[model[response_name]]
    truncated_rv = response.owner.inputs[0]
    untruncated_rv = _get_untruncated_rv(truncated_rv)
    toposort_replace(fgraph, [(truncated_rv, untruncated_rv)], reverse=True)

    response = model[response_name]
    lower, upper = response.owner.inputs[-2:]
    bound_data_names = {
        bound.name
        for bound in (lower, upper)
        if bound.name is not None and bound.name.endswith("_data")
    }

    for index in reversed(range(len(fgraph.outputs))):
        if fgraph.outputs[index].name in bound_data_names:
            fgraph.remove_output(index)

    return model_from_fgraph(fgraph)


def replace_response_variables(
    term: ResponseTerm, model: pm.Model, kind: str | None = None
) -> pm.Model:
    """Apply response-variable replacements required by the current cloned data."""
    if term.is_truncated and kind in ("response", "response_params"):
        return _untruncate_response(term.label, model)

    return model


def build_response_interventions(
    term: ResponseTerm,
    model: pm.Model,
    family: Family,
    kind: str,
    parameters: dict,
) -> dict[pt.TensorVariable, pt.TensorVariable]:
    """Build `pm.do` response interventions for posterior prediction.

    `model` must be an out-of-sample clone whose mutable data has already been
    updated.  This is important because the intervention uses the response data
    containers from that clone, rather than the data in the fitted model.
    """
    if term.is_censored and kind == "response":
        return _build_intervention_uncensored(term, model)

    if term.is_censored and kind == "response_conditional":
        return _build_intervention_censored(term, model)

    if term.is_competing_risks and kind == "response_conditional":
        return _build_intervention_competing_risks(term, model, family, parameters)

    return {}


def get_response_prediction_names(term: ResponseTerm, kind: str) -> list[str]:
    """Return the posterior-predictive variables associated with a response."""
    if term.is_competing_risks and kind == "time_and_cause":
        return [f"{term.label}_time", f"{term.label}_cause"]
    return [term.label]


def build_response_prediction_variables(
    term: ResponseTerm,
    model: pm.Model,
    family: Family,
    kind: str,
    parameters: dict,
) -> None:
    """Add posterior-predictive variables that differ from the observed response."""
    if not term.is_competing_risks or kind != "time_and_cause":
        return

    latent_times = _get_competing_risks_base_dist(model, family, parameters)

    obs_dims = tuple(model.named_vars_to_dims[term.label])
    with model:
        pm.Deterministic(f"{term.label}_time", pt.min(latent_times, axis=-1), dims=obs_dims)
        pm.Deterministic(f"{term.label}_cause", pt.argmin(latent_times, axis=-1) + 1, dims=obs_dims)


def build_new_response_data(
    term: ResponseTerm,
    data: pd.DataFrame,
    family: Family,
    purpose: Purpose,
    kind: str | None = None,
):  # pylint: disable=too-many-return-statements
    if purpose not in ("prediction", "log_likelihood"):
        raise ValueError(f"Unsupported purpose: {purpose}")

    if term.is_censored:
        return _build_new_censored_data(term, data, purpose, kind)

    if term.is_competing_risks:
        return _build_new_cr_data(term, data, purpose, kind)

    if term.is_truncated:
        return _build_new_truncated_data(term, data, purpose, kind)

    if term.is_constrained:
        return _build_new_constrained_data(term, data, purpose)

    if term.is_weighted:
        return _build_new_weighted_data(term, data, purpose)

    if term.is_counts:
        return _build_new_counts_data(term, data, purpose)

    if term.is_binomial:
        return _build_new_binomial_data(term, data, purpose, kind)

    return _build_new_generic_data(term, data, family, purpose)


def _get_untruncated_rv(truncated_rv: pt.TensorVariable) -> pt.TensorVariable:
    """Rebuild the base RV of a PyMC truncated random variable."""
    if truncated_rv.owner is None:
        raise ValueError("The response must be a PyMC random variable.")

    op = truncated_rv.owner.op
    inputs = truncated_rv.owner.inputs
    if isinstance(op, TruncatedRV):
        # Generic pm.Truncated stores the base RandomVariable Op and its RNG,
        # size, and distribution parameters before the final lower and upper
        # bound inputs.
        return op.base_rv_op.make_node(*inputs[:-2]).default_output()

    if isinstance(op, TruncatedNormalRV):
        rng, size, mu, sigma, _, _ = inputs
        return pm.Normal.dist(mu=mu, sigma=sigma, size=size, rng=rng)

    raise ValueError(f"Cannot reconstruct the base distribution for {op}.")


def _build_intervention_censored(
    term: ResponseTerm, model: pm.Model
) -> dict[pt.TensorVariable, pt.TensorVariable]:
    """Condition a censored response on its observed censoring restriction."""
    response = model[term.label]
    base_dist = response.owner.inputs[0]
    call_args = _get_call_bound_arguments(term)
    observed = model[call_args["x"] + "_data"]
    status = model[call_args["status"] + "_data"]

    # A lower censoring limit means that the latent response is below that
    # limit, and an upper censoring limit means it is above that limit.  The
    # bounds are consequently reversed when building the truncated latent
    # distribution.  Construct them from the clone's response data: the
    # Censored bounds use opposite infinities for observations of the other
    # censoring type, which cannot be exchanged directly.
    lower = pt.switch(pt.eq(status, 1), observed, -np.inf)
    upper = pt.switch(pt.eq(status, -1), observed, np.inf)
    intervention = pm.Truncated.dist(base_dist, lower=lower, upper=upper, size=observed.shape)

    return {response: intervention}


def _build_intervention_uncensored(
    term: ResponseTerm, model: pm.Model
) -> dict[pt.TensorVariable, pt.TensorVariable]:
    """Replace a censored response with its underlying distribution."""
    response = model[term.label]
    return {response: response.owner.inputs[0]}


def _get_competing_risks_base_dist(
    model: pm.Model, family: Family, parameters: dict
) -> pt.TensorVariable:
    """Build the cause-specific latent event-time distribution."""
    distribution = get_distribution_from_likelihood(family.likelihood)
    parameter_values = {name: model[parameters[name].label] for name in family.likelihood.params}
    transform_parameters = transforms_registry.get_parameter_transform(family)
    if transform_parameters is not None:
        parameter_values = transform_parameters(parameter_values)
    return distribution.dist(**parameter_values)


def _build_intervention_competing_risks(
    term: ResponseTerm,
    model: pm.Model,
    family: Family,
    parameters: dict,
) -> dict[pt.TensorVariable, pt.TensorVariable]:
    """Condition a competing-risks response on its observed censoring status."""
    response = model[term.label]
    call_args = _get_call_bound_arguments(term)
    observed = model[call_args["y"] + "_data"]
    status = model[call_args["status"] + "_data"]
    lower = pt.shape_padright(pt.switch(pt.eq(status, 1), observed, -np.inf))
    latent_times = pm.Truncated.dist(
        _get_competing_risks_base_dist(model, family, parameters), lower=lower
    )
    return {response: pt.min(latent_times, axis=-1)}


def _build_censored_data(
    term: ResponseTerm, dims: tuple[str], model: pm.Model
) -> dict[str, pt.TensorVariable]:
    # NOTE: Statuses could be more efficient (in some cases) if we allowed for scalars.
    #       For now, statuses are vectors of the same length as observed data.
    call_args = _get_call_bound_arguments(term)
    value_name = call_args["x"]
    status_name = call_args["status"]
    observed, status = term.data[:, 0], term.data[:, 1]
    observed_data = pm.Data(value_name + "_data", observed, dims=dims, model=model)
    status_data = pm.Data(status_name + "_data", status, dims=dims, model=model)

    lower = pt.switch(pt.eq(status_data, -1), observed_data, -np.inf)
    upper = pt.switch(pt.eq(status_data, 1), observed_data, np.inf)

    return {"lower": lower, "upper": upper, "observed": observed_data}


def _build_cr_data(term: ResponseTerm, dims: tuple[str], model: pm.Model) -> dict:
    """Build time, status, and cause data for a competing-risks likelihood."""
    call_args = _get_call_bound_arguments(term)
    value_name = call_args["y"]
    status_name = call_args["status"]
    cause_name = call_args["cause"]
    observed = term.data[:, 0]
    status = term.data[:, 1].astype(int)
    cause = term.data[:, 2].astype(int)
    observed_data = pm.Data(value_name + "_data", observed, dims=dims, model=model)
    status_data = pm.Data(status_name + "_data", status, dims=dims, model=model)
    cause_data = pm.Data(cause_name + "_data", cause, dims=dims, model=model)
    return {"observed": observed_data, "status": status_data, "cause": cause_data}


def _argument_data_name(term: ResponseTerm, name: str) -> str:
    """Name of the data of an argument: its column if it is just a column, else a derived name."""
    argument = term.call_arguments()[name]
    if isinstance(argument, LazyVariable):
        return f"{argument.name}_data"
    return f"{term.label}_{name}_data"


def _build_argument_data(
    term: ResponseTerm, name: str, column: int, dims: tuple[str], model: pm.Model
):
    """Build a scalar argument of the response call, or data when it is an expression."""
    if name in term.scalar_mapping:
        if term.scalar_mapping[name] is None:
            return None
        # The response data has the dtype produced by the response transformation.
        return term.data[0, column].item()
    return pm.Data(_argument_data_name(term, name), term.data[:, column], dims=dims, model=model)


def _build_truncated_data(term: ResponseTerm, dims: tuple[str], model: pm.Model) -> dict:
    value_name = _get_call_bound_arguments(term)["x"]
    observed_data = pm.Data(value_name + "_data", term.data[:, 0], dims=dims, model=model)
    lower = _build_argument_data(term, "lb", 1, dims, model)
    upper = _build_argument_data(term, "ub", 2, dims, model)
    return {"lower": lower, "upper": upper, "observed": observed_data}


def _build_weighted_data(term: ResponseTerm, dims: tuple[str], model: pm.Model) -> dict:
    value_name = _get_call_bound_arguments(term)["x"]
    observed_data = pm.Data(value_name + "_data", term.data[:, 0], dims=dims, model=model)
    weights_data = _build_argument_data(term, "weights", 1, dims, model)
    return {"weights": weights_data, "observed": observed_data}


def _build_counts_data(term: ResponseTerm, dims: tuple[str], model: pm.Model) -> dict:
    observed_data = pm.Data(term.label + "_data", term.data, dims=dims, model=model)

    if "n" not in term.scalar_mapping:
        obs_dims = tuple(model.__bambi_attrs__["response_coords_data"])
        n_data = pm.Data(
            _argument_data_name(term, "n"), term.data.sum(axis=1), dims=obs_dims, model=model
        )
    elif term.scalar_mapping["n"] is None:
        n_data = pt.sum(observed_data, axis=1)
    else:
        n_data = term.data.sum(axis=1)[0].item()

    return {"observed": observed_data, "n": n_data}


def _build_binomial_data(term: ResponseTerm, dims: tuple[str], model: pm.Model) -> dict:
    successes_name = _get_call_bound_arguments(term)["successes"]
    successes_data = pm.Data(successes_name + "_data", term.data[:, 0], dims=dims, model=model)
    trials_data = _build_argument_data(term, "trials", 1, dims, model)
    return {"observed": successes_data, "n": trials_data}


def _build_new_censored_data(
    term: ResponseTerm, data: pd.DataFrame, purpose: Purpose, kind: str | None
):
    call_args = _get_call_bound_arguments(term)
    value_name = call_args["x"]
    status_name = call_args["status"]
    n = data.shape[0]
    data_dict = {}

    if purpose == "prediction":
        if kind == "response_conditional" and (
            value_name not in data.columns or status_name not in data.columns
        ):
            raise ValueError(
                "Conditional censored-response predictions require both "
                f"'{value_name}' and '{status_name}' in the data. "
                "Use kind='response' for unconditional predictions."
            )
        should_evaluate = kind == "response_conditional"
        if should_evaluate:
            data_dict[value_name] = data[value_name].to_numpy()
            data_dict[status_name] = data[status_name].to_numpy()
    else:
        missing_variables = [name for name in (value_name, status_name) if name not in data.columns]
        if missing_variables:
            names = ", ".join(repr(name) for name in missing_variables)
            raise ValueError(
                f"Censored response log-likelihood requires variables {names} in the data."
            )

        should_evaluate = True
        data_dict[value_name] = data[value_name].to_numpy()
        data_dict[status_name] = data[status_name].to_numpy()

    if should_evaluate:
        response_data = term.eval_new_data(pd.DataFrame(data_dict))
        value, status = response_data[:, 0], response_data[:, 1]
    else:
        value = np.full(n, term.data[0, 0])
        status = np.zeros(n, dtype=int)

    return {value_name + "_data": value, status_name + "_data": status}


def _build_new_cr_data(
    term: ResponseTerm, data: pd.DataFrame, purpose: Purpose, kind: str | None
) -> dict:
    """Update the response containers used by a competing-risks likelihood."""
    call_args = _get_call_bound_arguments(term)
    value_name = call_args["y"]
    status_name = call_args["status"]
    cause_name = call_args["cause"]
    n = data.shape[0]

    if purpose == "prediction" and kind != "response_conditional":
        return {
            value_name + "_data": np.full(n, term.data[0, 0]),
            status_name + "_data": np.ones(n, dtype=int),
            cause_name + "_data": np.zeros(n, dtype=int),
        }

    missing_variables = [
        name for name in (value_name, status_name, cause_name) if name not in data.columns
    ]
    if missing_variables:
        names = ", ".join(repr(name) for name in missing_variables)
        if purpose == "log_likelihood":
            raise ValueError(
                f"Competing-risks log likelihood requires variables {names} in the data."
            )
        raise ValueError(
            f"Conditional competing-risks predictions require variables {names} in the data. "
            "Use kind='response' for unconditional predictions."
        )
    value = data[value_name].to_numpy()
    status = data[status_name].to_numpy()
    cause = data[cause_name].to_numpy()

    response_data = term.eval_new_data(
        pd.DataFrame({value_name: value, status_name: status, cause_name: cause})
    )
    value, status, cause = (
        response_data[:, 0],
        response_data[:, 1].astype(int),
        response_data[:, 2].astype(int),
    )
    return {
        value_name + "_data": value,
        status_name + "_data": status,
        cause_name + "_data": cause,
    }


def _build_new_truncated_data(
    term: ResponseTerm,
    data: pd.DataFrame,
    purpose: Purpose,
    kind: str | None,
):
    call_args = _get_call_bound_arguments(term)
    value_name = call_args["x"]
    n = data.shape[0]
    variables = term.argument_variables()

    requires_bounds = purpose == "log_likelihood" or kind == "response_conditional"
    if requires_bounds:
        missing_bounds = [
            name for names in variables.values() for name in names if name not in data
        ]
        if missing_bounds:
            names = ", ".join(repr(name) for name in missing_bounds)
            if purpose == "log_likelihood":
                raise ValueError(
                    f"Truncated response log-likelihood requires bound variables {names} in data."
                )
            raise ValueError(
                f"Truncated response predictions require bound variables {names} in data. "
                "Use kind='response' for unconditional predictions."
            )

    if purpose == "prediction" and kind in ("response", "response_params"):
        return {value_name + "_data": np.full(n, term.data[0, 0])}

    data_dict = data.copy()

    if purpose == "prediction":
        value_data = np.full(n, term.data[0, 0])
    else:
        if value_name not in data.columns:
            raise ValueError(f"Response term variable '{value_name}' must be present in the data.")
        value_data = data[value_name].to_numpy()

    data_dict[value_name] = value_data
    response_data = term.eval_new_data(data_dict)
    value, lower, upper = response_data[:, 0], response_data[:, 1], response_data[:, 2]

    output = {value_name + "_data": value}
    for name, value in (("lb", lower), ("ub", upper)):
        if name in variables:
            output[_argument_data_name(term, name)] = value

    return output


def _build_new_constrained_data(term: ResponseTerm, data: pd.DataFrame, purpose: Purpose):
    value_name = _get_call_bound_arguments(term)["x"]
    variables = term.argument_variables()
    n = data.shape[0]

    bound_names = list(dict.fromkeys(name for names in variables.values() for name in names))
    data_dict = {}

    # Scalar bound expressions can depend on columns, such as np.max(upper).
    # Only the response value gets a default from the original data when predicting.
    if purpose == "prediction":
        var_names = bound_names
        data_dict[value_name] = np.full(n, term.data[0, 0])
    else:
        var_names = [value_name] + bound_names
        if value_name in data.columns:
            data_dict[value_name] = data[value_name].to_numpy()

    missing_var_names = [name for name in var_names if name not in data.columns]
    if missing_var_names:
        present_var_names = [name for name in var_names if name in data.columns]
        raise ValueError(
            "Response term variables must be present in the data.\n"
            f"Required variables: {var_names}.\n"
            f"Present variables: {present_var_names}."
        )

    for name in bound_names:
        data_dict[name] = data[name].to_numpy()

    response_data = term.eval_new_data(pd.DataFrame(data_dict))
    value, lower, upper = response_data[:, 0], response_data[:, 1], response_data[:, 2]
    output = {value_name + "_data": value}

    for name, bound in (("lb", lower), ("ub", upper)):
        if name in variables:
            output[_argument_data_name(term, name)] = bound

    return output


def _build_new_weighted_data(term: ResponseTerm, data: pd.DataFrame, purpose: Purpose):
    call_args = _get_call_bound_arguments(term)
    value_name = call_args["x"]
    n = data.shape[0]
    variables = term.argument_variables()

    # The response value is required for log-likelihood.
    # Missing weights default to one.
    if purpose == "prediction":
        value_data = np.full(n, term.data[0, 0])
    else:
        if value_name not in data.columns:
            raise ValueError(f"Response term variable '{value_name}' must be present in the data.")
        value_data = data[value_name].to_numpy()

    data_dict = data.copy()
    data_dict[value_name] = value_data
    if any(name not in data for name in variables.get("weights", ())):
        component = term.components[0]
        value = term.call_arguments()["x"].eval(data_dict, component.env)
        weights = np.ones(n)
    else:
        response_data = term.eval_new_data(data_dict)
        value, weights = response_data[:, 0], response_data[:, 1]
    output = {value_name + "_data": value}

    if "weights" in variables:
        output[_argument_data_name(term, "weights")] = weights

    return output


def _build_new_counts_data(term: ResponseTerm, data: pd.DataFrame, purpose: Purpose):
    component = term.components[0]
    count_names = [argument.name for argument in component.call.args]
    n_variables = term.argument_variables().get("n")
    n = data.shape[0]

    if purpose == "prediction":
        observed = np.zeros((n, term.data.shape[1]), dtype=term.data.dtype)
        if term.scalar_mapping.get("n", 0) is None:
            fixed_n = term.data[0].sum()
            observed[:, 0] = fixed_n
            warnings.warn(
                "Using the first training total for predictions from 'counts' without 'n'. "
                "Pass 'n' as a variable to update it with new data.",
                UserWarning,
            )

        output = {term.label + "_data": observed}
        if n_variables is not None:
            _check_variables_in_data(n_variables, data)
            totals = term.call_arguments()["n"].eval(data, component.env)
            output[_argument_data_name(term, "n")] = np.broadcast_to(totals, (n,))
        return output

    var_names = count_names + list(n_variables or ())
    _check_variables_in_data(var_names, data)

    response_data = term.eval_new_data(data[var_names])
    output = {term.label + "_data": response_data}
    if n_variables is not None:
        output[_argument_data_name(term, "n")] = response_data.sum(axis=1)
    return output


def _build_new_binomial_data(
    term: ResponseTerm, data: pd.DataFrame, purpose: Purpose, kind: str | None
):
    successes_name = _get_call_bound_arguments(term)["successes"]
    trials_names = term.argument_variables().get("trials")
    n = data.shape[0]
    var_names = list(trials_names or ())

    # Successes are required only for log-likelihood.
    # Trials must be provided if they were not provided as scalars.
    if purpose == "log_likelihood":
        var_names = [successes_name] + var_names

    use_default_trials = (
        purpose == "prediction"
        and kind == "response_params"
        and trials_names
        and any(name not in data.columns for name in trials_names)
    )
    if not use_default_trials:
        _check_variables_in_data(var_names, data)

    if purpose == "prediction":
        data_dict = {successes_name: np.zeros(n, dtype=term.data.dtype)}
    else:
        data_dict = {successes_name: data[successes_name].to_numpy()}

    for name in trials_names or ():
        data_dict[name] = np.ones(n, dtype=int) if use_default_trials else data[name].to_numpy()

    response_data = term.eval_new_data(pd.DataFrame(data_dict))
    successes, trials = response_data[:, 0], response_data[:, 1]
    output = {successes_name + "_data": successes}

    if trials_names is not None:
        if use_default_trials:
            trials = np.ones(n, dtype=int)
            warnings.warn(
                "Using n=1 for Binomial response-parameter predictions because the variables "
                f"{list(trials_names)} used for the trials were not provided. Pass them "
                "explicitly to predict for a different number of trials.",
                UserWarning,
            )
        output[_argument_data_name(term, "trials")] = trials

    return output


def _check_variables_in_data(var_names: list[str], data: pd.DataFrame) -> None:
    missing_var_names = [name for name in var_names if name not in data.columns]
    if missing_var_names:
        present_var_names = [name for name in var_names if name in data.columns]
        raise ValueError(
            "Response term variables must be present in the data.\n"
            f"Required variables: {var_names}.\n"
            f"Present variables: {present_var_names}."
        )


def _build_new_generic_data(
    term: ResponseTerm, data: pd.DataFrame, family: Family, purpose: Purpose
):
    var_names = list(term.term.var_names)
    n = data.shape[0]

    # Formulae validates raw category labels, but `term.levels` holds their string form.
    reference = term.reference
    if term.categorical and term.levels is not None:
        reference = term.components[0].levels[term.levels.index(reference)]

    if purpose == "prediction":
        data_dict = {
            name: (
                data[name].to_numpy()
                if name in data.columns
                # Formulae validates raw category labels before Bambi derives PyMC category indexes.
                # Use a fitted level, in its raw form, to evaluate a missing categorical response.
                else (
                    np.full(n, reference)
                    if term.categorical
                    else np.zeros(n, dtype=term.data.dtype)
                )
            )
            for name in var_names
        }
    else:
        missing_var_names = [name for name in var_names if name not in data.columns]
        if missing_var_names:
            present_var_names = [name for name in var_names if name in data.columns]
            raise ValueError(
                "Response term variables must be present in the data.\n"
                f"Required variables: {var_names}.\n"
                f"Present variables: {present_var_names}."
            )
        data_dict = {name: data[name].to_numpy() for name in var_names}

    if purpose == "prediction" and term.categorical and term.levels is None:
        response_data = np.ones(n, dtype=term.data.dtype)
    else:
        response_data = term.eval_new_data(pd.DataFrame(data_dict))

    if family.DATA_TYPE == ResponseType.BINARY and response_data.ndim > 1:
        index = term.levels.index(term.reference)
        response_data = response_data[:, index]
    elif family.DATA_TYPE in (ResponseType.CATEGORICAL, ResponseType.ORDINAL):
        response_data = np.nonzero(response_data)[1]

    transform_data = transforms_registry.get_data_transform(family)
    if transform_data is not None:
        data_mapping = transform_data(response_data)
    else:
        data_mapping = {"observed": response_data}

    output = {}

    for name, value in data_mapping.items():
        if name == "observed":
            output[term.label + "_data"] = (
                np.zeros_like(value) if purpose == "prediction" else value
            )
        elif name in data.columns and purpose == "prediction":
            output[name + "_data"] = data[name]
        else:
            output[name + "_data"] = value

    return output


def _get_call_bound_arguments(term: ResponseTerm) -> dict:
    component = term.components[0]
    args = component.call.args
    kwargs = component.call.kwargs
    transform = get_function_from_module(component.call.callee, component.env)
    if getattr(transform, "__stateful_transform__", False):
        # Stateful transforms expose their input signature through `__call__`.
        bound = inspect.signature(transform.__call__).bind(None, *args, **kwargs)
        parameters = list(dict(bound.arguments))[1:]
    else:
        bound = inspect.signature(transform).bind(*args, **kwargs)
        parameters = list(dict(bound.arguments))
    arguments = CallVarsExtractor(component.call).get()
    return dict(zip(parameters, arguments))

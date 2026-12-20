from types import SimpleNamespace

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import pytest
from formulae import design_matrices
from scipy import special, stats

from bambi.backend.pymc.terms.response import (
    build_new_response_data,
    build_response_interventions,
    build_response_prediction_variables,
    build_response_term,
    get_response_prediction_names,
    replace_response_variables,
)
from bambi.backend.pymc.transform import transforms_registry
from bambi.defaults import get_builtin_family
from bambi.families.builtin import Binomial
from bambi.terms import ResponseTerm
from bambi.transformations import transformations_namespace


@pytest.fixture
def response_data():
    return pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0],
            "status": ["none", "right", "left"],
            "weight": [0.5, 1.0, 2.0],
            "lower": [0.0, 0.0, 1.0],
            "upper": [4.0, 5.0, 6.0],
            "successes": [1, 2, 3],
            "trials": [4, 5, 6],
            "event": ["event", "right", "event"],
            "cause": ["a", "none", "b"],
            "y1": [1, 2, 3],
            "y2": [3, 3, 3],
        }
    )


@pytest.fixture
def make_response(response_data):
    def make(formula):
        design = design_matrices(
            f"{formula} ~ 1", response_data, extra_namespace=transformations_namespace
        )
        return ResponseTerm(design.response)

    return make


@pytest.mark.parametrize(
    ("formula", "expected"),
    [
        (
            "censored(y, status)",
            stats.norm.logpdf(1) + stats.norm.logsf(2) + stats.norm.logcdf(3),
        ),
        ("weighted(y, weight)", (stats.norm.logpdf([1, 2, 3]) * [0.5, 1, 2]).sum()),
    ],
)
def test_build_response_term_logp(make_response, formula, expected):
    """Gaussian response modifiers contribute the expected observed log density."""
    term = make_response(formula)
    with pm.Model(coords={"__obs__": range(3)}) as model:
        model.__bambi_attrs__ = {"response_coords_data": {"__obs__": range(3)}}
        build_response_term(term, {"mu": 0, "sigma": 1}, get_builtin_family("gaussian"), model)
    np.testing.assert_allclose(model.compile_logp()({}), expected)


@pytest.mark.parametrize(
    ("family_name", "labels", "probabilities", "expected"),
    [
        ("bernoulli", ["no", "yes", "no"], 0.3, [1, 0, 1]),
        ("categorical", [0, 2, 1], [0.2, 0.3, 0.5], [0, 2, 1]),
        ("categorical", ["a", "c", "b"], [0.2, 0.3, 0.5], [0, 2, 1]),
    ],
)
def test_build_and_update_categorical_response(family_name, labels, probabilities, expected):
    """Categorical responses retain their encoding when evaluating new observations."""
    data = pd.DataFrame({"y": pd.Categorical(labels)})
    term = ResponseTerm(design_matrices("y ~ 1", data).response)
    family = get_builtin_family(family_name)
    with pm.Model(coords={"__obs__": range(3)}) as model:
        model.__bambi_attrs__ = {"response_coords_data": {"__obs__": range(3)}}
        build_response_term(term, {"p": probabilities}, family, model)
    np.testing.assert_array_equal(model["y_data"].get_value(), expected)
    result = build_new_response_data(term, data, family, "log_likelihood")
    np.testing.assert_array_equal(result["y_data"], expected)
    result = build_new_response_data(term, pd.DataFrame(index=range(2)), family, "prediction")
    np.testing.assert_array_equal(result["y_data"], [0, 0])


def test_build_competing_risks_response(make_response):
    """An observed cause contributes its density and the other causes contribute survival."""
    term = make_response("risks(y, event, cause)")
    family = get_builtin_family("weibull")
    alpha = np.broadcast_to([1.5, 2.0], (3, 2))
    mu = np.broadcast_to([2.0, 3.0], (3, 2)) * special.gamma(1 + 1 / alpha)
    with pm.Model(coords={"__obs__": range(3)}) as model:
        model.__bambi_attrs__ = {"response_coords_data": {"__obs__": range(3)}}
        build_response_term(term, {"alpha": alpha, "mu": mu}, family, model)
    survival_a = stats.weibull_min(1.5, scale=2)
    survival_b = stats.weibull_min(2.0, scale=3)
    expected = (
        survival_a.logpdf(1)
        + survival_b.logsf(1)
        + survival_a.logsf(2)
        + survival_b.logsf(2)
        + survival_a.logsf(3)
        + survival_b.logpdf(3)
    )
    np.testing.assert_allclose(model.compile_logp()({}), expected)
    np.testing.assert_array_equal(model["y__status_data"].get_value(), [0, 1, 0])
    np.testing.assert_array_equal(model["y__cause_data"].get_value(), [1, 0, 2])


def test_competing_risks_prediction_variables_and_conditional_intervention(make_response):
    """Joint predictions return a time and cause, and conditional times respect follow-up."""
    term = make_response("risks(y, event, cause)")
    family = get_builtin_family("weibull")
    parameters = {name: SimpleNamespace(label=name) for name in ("alpha", "mu")}
    alpha = np.broadcast_to([1.5, 2.0], (3, 2))
    mu = np.broadcast_to([2.0, 3.0], (3, 2)) * special.gamma(1 + 1 / alpha)
    with pm.Model(coords={"__obs__": range(3), "cause": ["a", "b"]}) as model:
        model.__bambi_attrs__ = {"response_coords_data": {"__obs__": range(3)}}
        pm.Deterministic("alpha", pt.as_tensor_variable(alpha), dims=("__obs__", "cause"))
        pm.Deterministic("mu", pt.as_tensor_variable(mu), dims=("__obs__", "cause"))
        build_response_term(term, {"alpha": model["alpha"], "mu": model["mu"]}, family, model)
        build_response_prediction_variables(term, model, family, "time_and_cause", parameters)
    times, causes = pm.draw([model["y_time"], model["y_cause"]], draws=50, random_seed=42)
    assert times.shape == causes.shape == (50, 3)
    assert np.all(times > 0)
    assert np.all(np.isin(causes, [1, 2]))
    intervention = build_response_interventions(
        term, model, family, "response_conditional", parameters
    )
    conditional = pm.draw(intervention[model["y"]], draws=50, random_seed=42)
    assert np.all(conditional[:, 1] >= 2)


def test_censored_response_interventions(make_response):
    """Conditional draws respect censoring limits on each side."""
    term = make_response("censored(y, status)")
    family = get_builtin_family("gaussian")
    with pm.Model(coords={"__obs__": range(3)}) as model:
        model.__bambi_attrs__ = {"response_coords_data": {"__obs__": range(3)}}
        build_response_term(term, {"mu": 0, "sigma": 1}, family, model)
    unconditional = build_response_interventions(term, model, family, "response", {})
    assert unconditional[model["y"]] is model["y"].owner.inputs[0]
    conditional = build_response_interventions(term, model, family, "response_conditional", {})
    draws = pm.draw(conditional[model["y"]], draws=100, random_seed=42)
    assert np.all(draws[:, 1] >= 2)
    assert np.all(draws[:, 2] <= 3)


@pytest.mark.parametrize(
    ("family", "parameters", "reference"),
    [
        ("gaussian", {"mu": 0, "sigma": 1}, stats.norm()),
        ("gamma", {"mu": 2, "alpha": 2}, stats.gamma(a=2)),
    ],
)
def test_untruncate_response_for_prediction(make_response, family, parameters, reference):
    """Unconditional predictions restore the underlying distribution on a cloned model."""
    term = make_response("truncated(y, lb=lower, ub=upper)")
    with pm.Model(coords={"__obs__": range(3)}) as model:
        model.__bambi_attrs__ = {"response_coords_data": {"__obs__": range(3)}}
        build_response_term(term, parameters, get_builtin_family(family), model)
    untruncated = replace_response_variables(term, model, "response")
    np.testing.assert_allclose(untruncated.compile_logp()({}), reference.logpdf([1, 2, 3]).sum())
    assert "y__lb_data" not in untruncated.named_vars
    assert "y__ub_data" not in untruncated.named_vars
    assert "y__lb_data" in model.named_vars
    assert replace_response_variables(term, model, "response_conditional") is model


def test_censored_new_data(make_response, response_data):
    """Censored likelihoods need observed statuses and unconditional predictions can omit them."""
    term = make_response("censored(y, status)")
    family = get_builtin_family("gaussian")
    new = response_data.iloc[[1, 2]]
    actual = build_new_response_data(term, new, family, "log_likelihood")
    np.testing.assert_array_equal(actual["y_data"], [2, 3])
    np.testing.assert_array_equal(actual["y__status_data"], [1, -1])

    prediction = build_new_response_data(term, new[["weight"]], family, "prediction", "response")
    np.testing.assert_array_equal(prediction["y_data"], [1, 1])
    np.testing.assert_array_equal(prediction["y__status_data"], [0, 0])
    with pytest.raises(ValueError, match="require both"):
        build_new_response_data(term, new[["y"]], family, "prediction", "response_conditional")


def test_truncated_new_data(make_response, response_data):
    """Truncated likelihoods require bounds supplied through data columns."""
    term = make_response("truncated(y, lb=lower, ub=upper)")
    family = get_builtin_family("gaussian")
    new = response_data.iloc[[1, 2]]
    actual = build_new_response_data(term, new, family, "log_likelihood")
    np.testing.assert_array_equal(actual["y_data"], [2, 3])
    np.testing.assert_array_equal(actual["y__lb_data"], [0, 1])
    np.testing.assert_array_equal(actual["y__ub_data"], [5, 6])
    with pytest.raises(ValueError, match="requires bound variables"):
        build_new_response_data(term, new[["y"]], family, "log_likelihood")
    actual = build_new_response_data(term, new[["y"]], family, "prediction", "response")
    np.testing.assert_array_equal(actual["y_data"], [1, 1])
    assert set(actual) == {"y_data"}


def test_weighted_new_data(make_response, response_data):
    """New weights scale observed responses and missing weights default to one."""
    term = make_response("weighted(y, weight)")
    family = get_builtin_family("gaussian")
    new = response_data.iloc[[1, 2]]
    actual = build_new_response_data(term, new, family, "log_likelihood")
    np.testing.assert_array_equal(actual["y_data"], [2, 3])
    np.testing.assert_array_equal(actual["y__weights_data"], [1, 2])
    actual = build_new_response_data(term, new[["y"]], family, "log_likelihood")
    np.testing.assert_array_equal(actual["y__weights_data"], [1, 1])
    with pytest.raises(ValueError, match="'y' must be present"):
        build_new_response_data(term, new[["weight"]], family, "log_likelihood")


@pytest.mark.parametrize("purpose", ["prediction", "log_likelihood"])
@pytest.mark.parametrize("missing", ["weight", "upper"])
def test_weight_expression_rejects_partial_columns(make_response, response_data, purpose, missing):
    """Partially supplied weight expressions report the missing columns."""
    term = make_response("weighted(y, weight * upper)")
    family = get_builtin_family("gaussian")
    new = response_data.iloc[[1, 2]].drop(columns=missing)

    with pytest.raises(
        ValueError, match=f"Missing variables required for response weights: .*'{missing}'"
    ):
        build_new_response_data(term, new, family, purpose)


@pytest.mark.parametrize("purpose", ["prediction", "log_likelihood"])
@pytest.mark.parametrize("omit_weights", [False, True])
def test_weight_expression_new_data(make_response, response_data, purpose, omit_weights):
    """Complete expressions are evaluated and wholly absent weights default to one."""
    term = make_response("weighted(y, weight * upper)")
    family = get_builtin_family("gaussian")
    new = response_data.iloc[[1, 2]].assign(weight=[2.0, 3.0], upper=[7.0, 8.0])
    if omit_weights:
        new = new.drop(columns=["weight", "upper"])

    actual = build_new_response_data(term, new, family, purpose)

    np.testing.assert_array_equal(actual["y__weights_data"], [1, 1] if omit_weights else [14, 24])


def test_binomial_new_data(make_response, response_data):
    """Parameter predictions can default to one trial while response sampling requires trials."""
    term = make_response("prop(successes, trials)")
    family = get_builtin_family("binomial")
    new = response_data.iloc[[1, 2]]
    actual = build_new_response_data(term, new, family, "log_likelihood")
    np.testing.assert_array_equal(actual["successes_data"], [2, 3])
    np.testing.assert_array_equal(actual["successes__trials_data"], [5, 6])
    with pytest.warns(UserWarning, match="Using n=1"):
        actual = build_new_response_data(term, new[["y"]], family, "prediction", "response_params")
    np.testing.assert_array_equal(actual["successes_data"], [0, 0])
    np.testing.assert_array_equal(actual["successes__trials_data"], [1, 1])
    with pytest.raises(ValueError, match="trials"):
        build_new_response_data(term, new[["y"]], family, "prediction", "response")


@pytest.mark.parametrize(
    "formula, expected",
    [
        ("prop(successes, trials=trials + 2)", [9, 11]),
        ("p(successes, trials + y1)", [10, 13]),
        ("proportion(successes, 5 + 5)", [10, 10]),
    ],
)
def test_binomial_prediction_evaluates_only_trials(make_response, formula, expected):
    """Evaluate trial expressions without requiring observed successes."""
    term = make_response(formula)
    new = pd.DataFrame({"trials": [7, 9], "y1": [3, 4]})

    result = build_new_response_data(term, new, get_builtin_family("binomial"), "prediction")

    np.testing.assert_array_equal(result["successes__trials_data"], expected)


def test_binomial_prediction_skips_missing_trial_expression(make_response):
    """Default to one trial without evaluating an expression on fabricated inputs."""
    term = make_response("prop(successes, trials - 1)")
    new = pd.DataFrame({"x": [1, 2]})

    with pytest.warns(UserWarning, match="Using n=1"):
        result = build_new_response_data(
            term, new, get_builtin_family("binomial"), "prediction", "response_params"
        )

    np.testing.assert_array_equal(result["successes__trials_data"], [1, 1])


def test_competing_risks_new_data(make_response, response_data):
    """New event and cause codes distinguish observed failures from censoring."""
    term = make_response("risks(y, event, cause)")
    family = get_builtin_family("weibull")
    new = response_data.iloc[[1, 2]]
    for purpose, kind in [("log_likelihood", None), ("prediction", "response_conditional")]:
        actual = build_new_response_data(term, new, family, purpose, kind)
        np.testing.assert_array_equal(actual["y_data"], [2, 3])
        np.testing.assert_array_equal(actual["y__status_data"], [1, 0])
        np.testing.assert_array_equal(actual["y__cause_data"], [0, 2])
        with pytest.raises(ValueError, match="cause"):
            build_new_response_data(term, new.drop(columns="cause"), family, purpose, kind)
    actual = build_new_response_data(term, new[["weight"]], family, "prediction", "response")
    np.testing.assert_array_equal(actual["y__status_data"], [1, 1])
    np.testing.assert_array_equal(actual["y__cause_data"], [0, 0])
    assert get_response_prediction_names(term, "time_and_cause") == ["y_time", "y_cause"]


def test_counts_new_data(make_response, response_data):
    """New multinomial responses use the supplied trial totals."""
    term = make_response("counts(y1, y2, n=trials)")
    family = get_builtin_family("multinomial")
    new = response_data.iloc[[1, 2]]
    actual = build_new_response_data(term, new, family, "log_likelihood")
    np.testing.assert_array_equal(actual[term.label + "_data"], [[2, 3], [3, 3]])
    np.testing.assert_array_equal(actual["y1_y2__n_data"], [5, 6])
    actual = build_new_response_data(term, new[["trials"]], family, "prediction")
    np.testing.assert_array_equal(actual[term.label + "_data"], [[0, 0], [0, 0]])
    np.testing.assert_array_equal(actual["y1_y2__n_data"], [5, 6])
    with pytest.raises(ValueError, match="trials"):
        build_new_response_data(term, new[["y1", "y2"]], family, "prediction")


def test_constrained_new_data(make_response, response_data):
    """Constrained prediction accepts rows without an observed response."""
    term = make_response("constrained(y, lb=0, ub=7)")
    family = get_builtin_family("gaussian")
    new = response_data.iloc[[1, 2]]
    actual = build_new_response_data(term, new, family, "log_likelihood")
    np.testing.assert_array_equal(actual["y_data"], [2, 3])
    assert set(actual) == {"y_data"}
    actual = build_new_response_data(term, new[["lower"]], family, "prediction")
    np.testing.assert_array_equal(actual["y_data"], [1, 1])
    with pytest.raises(ValueError, match="'y'"):
        build_new_response_data(term, new[["lower"]], family, "log_likelihood")


def test_generic_new_data(make_response, response_data):
    """Ordinary predictions can omit the response and likelihood evaluation requires it."""
    term = make_response("y")
    family = get_builtin_family("gaussian")
    new = response_data.iloc[[1, 2]]
    actual = build_new_response_data(term, new, family, "log_likelihood")
    np.testing.assert_array_equal(actual["y_data"], [2, 3])
    actual = build_new_response_data(term, new[["weight"]], family, "prediction")
    np.testing.assert_array_equal(actual["y_data"], [0, 0])
    with pytest.raises(ValueError, match="'y'"):
        build_new_response_data(term, new[["weight"]], family, "log_likelihood")


def test_weighted_prediction_defaults_missing_response_and_weights(make_response, response_data):
    """Weighted prediction supplies placeholders for absent outcomes and weights."""
    term = make_response("weighted(y, weight)")
    family = get_builtin_family("gaussian")
    new_data = response_data[["lower"]].iloc[:2]

    actual = build_new_response_data(term, new_data, family, "prediction")

    np.testing.assert_array_equal(actual["y_data"], [1, 1])
    np.testing.assert_array_equal(actual["y__weights_data"], [1, 1])


def test_counts_prediction_without_n_uses_first_training_total(make_response, response_data):
    """Predictions without trial counts warn and reuse the first training total."""
    term = make_response("counts(y1, y2)")
    family = get_builtin_family("multinomial")
    new_data = response_data[["lower"]].iloc[:2]

    with pytest.warns(UserWarning, match="Using the first training total"):
        actual = build_new_response_data(term, new_data, family, "prediction")

    np.testing.assert_array_equal(actual[term.label + "_data"].sum(axis=1), [4, 4])


def test_counts_log_likelihood_without_n_uses_observed_counts(make_response, response_data):
    """Observed counts supply multinomial totals when the formula omits them."""
    term = make_response("counts(y1, y2)")
    family = get_builtin_family("multinomial")
    new_data = response_data.iloc[1:]

    actual = build_new_response_data(term, new_data, family, "log_likelihood")

    np.testing.assert_array_equal(actual[term.label + "_data"], [[2, 3], [3, 3]])
    assert set(actual) == {term.label + "_data"}


def test_counts_log_likelihood_requires_all_observed_columns(make_response, response_data):
    """Report missing response columns when evaluating a multinomial likelihood."""
    term = make_response("counts(y1, y2, n=trials)")
    family = get_builtin_family("multinomial")

    with pytest.raises(ValueError, match="Required variables: .*'y1', 'y2', 'trials'"):
        build_new_response_data(term, response_data.drop(columns="y2"), family, "log_likelihood")


def test_binary_prediction_with_explicit_success_level():
    """A named Bernoulli success level accepts prediction data without responses."""
    data = pd.DataFrame({"y": ["no", "yes", "yes"], "x": [0, 1, 2]})
    term = ResponseTerm(design_matrices("y[yes] ~ x", data).response)
    family = get_builtin_family("bernoulli")

    actual = build_new_response_data(term, data[["x"]], family, "prediction")

    np.testing.assert_array_equal(actual["y_data"], [0, 0, 0])


def test_custom_response_transform_supplies_default_and_new_trial_counts(
    make_response, response_data, monkeypatch
):
    """A custom family can supply default trials and update them for prediction."""

    class BinomialWithDefaultTrials(Binomial):
        pass

    builtin = get_builtin_family("binomial")
    family = BinomialWithDefaultTrials(builtin.name, builtin.likelihood, builtin.link)

    def transform(observed):
        return {"observed": observed, "n": np.full(observed.shape, 4)}

    monkeypatch.setitem(transforms_registry.data, BinomialWithDefaultTrials, transform)
    term = make_response("successes")
    new_data = response_data.iloc[1:]

    with pm.Model(coords={"__obs__": range(3)}) as model:
        model.__bambi_attrs__ = {"response_coords_data": {"__obs__": range(3)}}
        build_response_term(term, {"p": 0.3}, family, model)

    np.testing.assert_array_equal(model["successes__n_data"].get_value(), [4, 4, 4])
    np.testing.assert_allclose(
        model.compile_logp()({}), stats.binom.logpmf([1, 2, 3], 4, 0.3).sum()
    )
    prediction = build_new_response_data(term, new_data.assign(n=[5, 6]), family, "prediction")
    likelihood = build_new_response_data(term, new_data, family, "log_likelihood")

    np.testing.assert_array_equal(prediction["successes__n_data"], [5, 6])
    np.testing.assert_array_equal(likelihood["successes__n_data"], [4, 4])
    np.testing.assert_array_equal(likelihood["successes_data"], [2, 3])


def test_weighted_response_can_use_scalar_weight(make_response, response_data):
    """A scalar weight scales the likelihood without adding a data variable."""
    term = make_response("weighted(y, 2.0)")
    family = get_builtin_family("gaussian")
    with pm.Model(coords={"__obs__": range(3)}) as model:
        model.__bambi_attrs__ = {"response_coords_data": {"__obs__": range(3)}}
        build_response_term(term, {"mu": 0, "sigma": 1}, family, model)

    np.testing.assert_allclose(model.compile_logp()({}), 2 * stats.norm.logpdf([1, 2, 3]).sum())
    prediction = build_new_response_data(term, response_data[["lower"]], family, "prediction")
    likelihood = build_new_response_data(term, response_data, family, "log_likelihood")
    np.testing.assert_array_equal(prediction["y_data"], [1, 1, 1])
    np.testing.assert_array_equal(likelihood["y_data"], [1, 2, 3])
    assert set(prediction) == set(likelihood) == {"y_data"}


def test_constrained_response_recomputes_scalar_bound_expressions(make_response, response_data):
    """Scalar bound expressions are reevaluated on the supplied observations."""
    term = make_response("constrained(y, lb=np.min(lower), ub=np.max(upper))")
    family = get_builtin_family("gaussian")
    new_data = response_data.iloc[1:].assign(lower=[0.5, 1.0], upper=[5.0, 5.5])

    result = build_new_response_data(term, new_data, family, "log_likelihood")

    np.testing.assert_array_equal(result["y_data"], [2.0, 3.0])
    np.testing.assert_array_equal(result["y__lb_data"], [0.5, 0.5])
    np.testing.assert_array_equal(result["y__ub_data"], [5.5, 5.5])


def test_new_response_data_rejects_unknown_purpose(make_response, response_data):
    """Response data preparation accepts only prediction and log-likelihood purposes."""
    term = make_response("y")
    with pytest.raises(ValueError, match="Unsupported purpose"):
        build_new_response_data(term, response_data, get_builtin_family("gaussian"), "unknown")


@pytest.mark.parametrize("kind", ["response", "response_params"])
def test_regular_response_prediction_names_are_unchanged(make_response, kind):
    """Ordinary responses always use their original variable name in predictions."""
    term = make_response("y")
    assert get_response_prediction_names(term, kind) == ["y"]


def test_non_special_response_interventions_are_empty(make_response):
    """Ordinary responses need no special posterior-predictive interventions."""
    term = make_response("y")
    family = get_builtin_family("gaussian")
    with pm.Model() as model:
        assert build_response_interventions(term, model, family, "response", {}) == {}
        assert build_response_interventions(term, model, family, "response_conditional", {}) == {}
        assert replace_response_variables(term, model, kind="response") is model

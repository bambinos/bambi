import numpy as np
import pandas as pd
import pytest
import bambi as bmb
from bambi.backend.pymc.terms.response import _untruncate_response
from tests.helpers import assert_ip_dlogp


@pytest.mark.parametrize("categories", [1, 2])
@pytest.mark.parametrize(
    "additionals", [(), ("delta ~ x",), ("alpha ~ x", "delta ~ x"), ("delta ~ nl(x)",)]
)
def test_ordered_stereotype_requires_three_response_categories(categories, additionals):
    data = pd.DataFrame(
        {"y": pd.Categorical(np.arange(6) % categories, ordered=True), "x": np.linspace(-1, 1, 6)}
    )
    with pytest.raises(
        ValueError, match="'osm' family requires at least three response categories"
    ):
        bmb.Model(bmb.Formula("y ~ 0 + x", *additionals), data, family="osm")


def test_model_no_response():
    with pytest.raises(ValueError, match="No outcome variable is set"):
        bmb.Model("x", pd.DataFrame({"x": [1]}))


def test_response_is_censored():
    df = pd.DataFrame(
        {
            "x": [1, 2, 3, 4, 5],
            "status": ["none", "right", "none", "left", "none"],
        }
    )
    dm = bmb.Model("censored(x, status) ~ 1", df)
    assert dm.response_term.is_censored is True


@pytest.mark.parametrize(
    ("formula", "family", "response_name"),
    [
        ("censored(y, censoring) ~ 1", None, "y"),
        ("truncated(y, lower, upper) ~ 1", None, "y"),
        ("constrained(y, -1, 5) ~ 1", None, "y"),
        ("weighted(y, weights) ~ 1", None, "y"),
        ("counts(y1, y2, n=n) ~ 1", "multinomial", "y1_y2"),
        ("prop(y, n) ~ 1", "binomial", "y"),
        ("risks(time, event_status, cause) ~ 1", "weibull", "time"),
    ],
)
def test_transformed_response_uses_observed_variable_name(formula, family, response_name):
    data = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0],
            "censoring": ["none", "right", "left"],
            "lower": [0.0, 0.0, 0.0],
            "upper": [4.0, 4.0, 4.0],
            "weights": [1.0, 1.0, 1.0],
            "y1": [1, 2, 1],
            "y2": [3, 2, 3],
            "n": [4, 4, 4],
            "time": [1.0, 2.0, 3.0],
            "event_status": ["event", "right", "event"],
            "cause": ["cause_a", "none", "cause_b"],
        }
    )
    kwargs = {} if family is None else {"family": family}
    model = bmb.Model(formula, data, **kwargs)

    assert model.response_term.name == response_name
    model.build()
    assert response_name in model.backend.model.named_vars


@pytest.mark.parametrize("family", ["ordered_beta", "zero_one_inflated_beta"])
def test_bounded_beta_weighted_response(zero_one_data, family):
    model = bmb.Model("weighted(y, w) ~ x", zero_one_data, family=family)
    model.build()
    assert_ip_dlogp(model)


@pytest.mark.parametrize(
    "family", ["exponential", "weibull", "weibull_ph", "lognormal", "loglogistic", "gamma", "wald"]
)
def test_competing_risks_response_data(family):
    data = pd.DataFrame(
        {
            "time": [1.0, 2.0, 3.0, 4.0],
            "status": ["right", "event", "event", "right"],
            "cause": ["none", "cause_b", "cause_a", "none"],
            "x": [0.0, 1.0, 2.0, 3.0],
        }
    )
    kwargs = {"link": "log"} if family == "gamma" else {}
    model = bmb.Model("risks(time, status, cause) ~ x", data, family=family, **kwargs)

    assert model.response_term.is_competing_risks is True
    assert model.response_term.levels == ["cause_a", "cause_b"]
    model.build()
    assert "time_data" in model.backend.model.named_vars
    assert "status_data" in model.backend.model.named_vars
    assert "cause_data" in model.backend.model.named_vars
    np.testing.assert_array_equal(model.backend.model["status_data"].get_value(), [1, 0, 0, 1])
    np.testing.assert_array_equal(model.backend.model["cause_data"].get_value(), [0, 2, 1, 0])
    parent = model.family.likelihood.parent
    assert tuple(model.backend.model[parent].shape.eval()) == (len(data), 2)
    assert model.backend.model.named_vars_to_dims[parent] == ("__obs__", "cause_dim")
    assert list(model.backend.model.coords["cause_dim"]) == ["cause_a", "cause_b"]
    prediction_data, _, _ = model.backend._build_new_data(
        pd.DataFrame({"x": [4.0, 5.0]}), "prediction", "response_params"
    )
    np.testing.assert_array_equal(prediction_data["status_data"], [1, 1])
    np.testing.assert_array_equal(prediction_data["cause_data"], [0, 0])

    conditional_data, _, _ = model.backend._build_new_data(
        data.iloc[[1, 2]], "prediction", "response_conditional"
    )
    np.testing.assert_array_equal(conditional_data["time_data"], [2.0, 3.0])
    np.testing.assert_array_equal(conditional_data["status_data"], [0, 0])
    np.testing.assert_array_equal(conditional_data["cause_data"], [2, 1])

    log_likelihood_data, _, _ = model.backend._build_new_data(data.iloc[[1]], "log_likelihood")
    # `cause_b` remains code 2 even though `cause_a` is absent from this data frame.
    np.testing.assert_array_equal(log_likelihood_data["cause_data"], [2])
    assert np.isfinite(model.backend.model.compile_logp()(model.backend.model.initial_point()))


def test_competing_risks_uses_cause_variable_for_coordinate_name():
    data = pd.DataFrame(
        {
            "time": [1.0, 2.0],
            "event_status": ["right", "event"],
            "event_type": ["none", "cause_a"],
        }
    )
    model = bmb.Model("risks(time, event_status, event_type) ~ 1", data, family="weibull")
    model.build()

    assert model.backend.model.named_vars_to_dims["mu"] == ("__obs__", "event_type_dim")
    assert list(model.backend.model.coords["event_type_dim"]) == ["cause_a"]


def test_response_is_truncated():
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5]})
    dm = bmb.Model("truncated(x, 5.5) ~ 1", df)
    assert dm.response_term.is_truncated is True


def test_counts_response_data():
    data = pd.DataFrame(
        {
            "y1": [1, 2, 3],
            "y2": [3, 4, 3],
            "n": [4, 6, 6],
            "x": [0.0, 1.0, 2.0],
        }
    )

    fixed_model = bmb.Model("counts(y1, y2) ~ x", data, family="multinomial")
    assert fixed_model.response_term.is_counts is True
    fixed_model.build()
    assert "n_data" not in fixed_model.backend.model.named_vars

    with pytest.warns(UserWarning, match="first training total"):
        prediction_data, _, _ = fixed_model.backend._build_new_data(data[["x"]], "prediction")
    assert np.array_equal(prediction_data["y1_y2_data"].sum(axis=1), np.full(len(data), 4))

    log_likelihood_data, _, _ = fixed_model.backend._build_new_data(data, "log_likelihood")
    assert np.array_equal(log_likelihood_data["y1_y2_data"], data[["y1", "y2"]])

    variable_model = bmb.Model("counts(y1, y2, n=n) ~ x", data, family="multinomial")
    variable_model.build()
    assert "n_data" in variable_model.backend.model.named_vars

    prediction_data, _, _ = variable_model.backend._build_new_data(data[["x", "n"]], "prediction")
    assert np.array_equal(prediction_data["n_data"], data["n"])

    log_likelihood_data, _, _ = variable_model.backend._build_new_data(data, "log_likelihood")
    assert np.array_equal(log_likelihood_data["n_data"], data["n"])


@pytest.mark.parametrize(
    ("family", "response"),
    [(None, [0.1, 0.2, 0.3]), ("gamma", [0.1, 0.2, 0.3]), ("poisson", [1, 2, 3])],
)
def test_untruncate_response_rebuilds_base_distribution(family, response):
    data = pd.DataFrame(
        {
            "predictor": [0.0, 1.0, 2.0],
            "y": response,
            "lower": [0.0, 0.0, 0.0],
            "upper": [3.0, 3.0, 3.0],
        }
    )
    kwargs = {} if family is None else {"family": family}
    model = bmb.Model("truncated(y, lower, upper) ~ predictor", data, **kwargs)
    model.build()

    response_name = model.response_term.label
    original = model.backend.model
    latent = _untruncate_response(response_name, original)

    assert latent is not original
    assert latent[response_name] in latent.observed_RVs
    assert "truncated" in str(original[response_name].owner.op).lower()
    assert "truncated" not in str(latent[response_name].owner.op).lower()

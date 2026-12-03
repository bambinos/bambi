from tests.bambi.integration.helpers import ordinal_nonlinear_data
from tests.bambi.integration.helpers import nonlinear_auxiliary_formula
from tests.bambi.integration.helpers import nonlinear_auxiliary_data
import numpy as np
import pandas as pd
import pytest
import bambi as bmb
from bambi.parameters import (
    ConditionalCoefficient,
    MarginalCoefficient,
)
from tests.helpers import (
    censored_nonlinear_data,
    censored_nonlinear_model,
    exponential_formula,
    join_vector_response,
    linear_data,
    normal_prior,
    vector_normal_data,
    vector_student_t_family,
    weighted_nonlinear_data,
    weighted_nonlinear_model,
)

from tests.bambi.integration.helpers import vector_parent_data
from tests.bambi.integration.helpers import golf_parameter_values
import pymc as pm
import xarray as xr
from tests.helpers import (
    assert_ip_dlogp,
    competing_risks_nonlinear_data,
    exponential_priors,
    vector_normal_family,
)
import pytensor.tensor as pt
from bambi.families.types import DimType, ParamSpec

from tests.bambi.integration.helpers import nonlinear_alias_model
from scipy import stats
from scipy.special import expit, ndtr
from scipy.stats import norm
from bambi.backend.pymc.transform import transforms_registry
from tests.helpers import VECTOR_NORMAL_COV


@pytest.mark.parametrize("parameter", ["a", "sigma"])
@pytest.mark.parametrize("covariate", ["z", "`time value`"])
def test_nonlinear_model_preserves_additive_interactions(
    nonlinear_ownership_data, parameter, covariate
):
    data = nonlinear_ownership_data.assign(**{"time value": nonlinear_ownership_data.z})
    model = bmb.Model(
        bmb.Formula("y ~ a * x", f"{parameter} ~ x:{covariate}", nlpars=("a",)),
        data,
        center_predictors=False,
    )
    model.build()
    term_name = "x:z" if covariate == "z" else "x:time value"
    draws = xr.Dataset(
        {
            "a_Intercept" if parameter == "a" else "a": (("chain", "draw"), [[0.5]]),
            f"{parameter}_{term_name}": (("chain", "draw"), [[0.2]]),
        }
    )
    if parameter == "sigma":
        draws["sigma_Intercept"] = (("chain", "draw"), [[0.5]])
    else:
        draws["sigma"] = (("chain", "draw"), [[1.0]])
    new_data = data.iloc[:2].drop(columns="y")
    result = model.predict(
        xr.DataTree.from_dict({"posterior": draws}), data=new_data, inplace=False
    )
    predictor = 0.5 + 0.2 * new_data.x * new_data.z
    name = "mu" if parameter == "a" else "sigma"
    expected = predictor * new_data.x if parameter == "a" else np.exp(predictor)
    np.testing.assert_allclose(result.predictions[name], expected.to_numpy()[None, None, :])


@pytest.mark.parametrize("parameter", ["sigma", "b"])
@pytest.mark.parametrize(
    "expression, coefficient, expected",
    [("1 / a", 2.0, 0.5), ("-a", -2.0, 2.0), ("a / 2", 2.0, 1.0), ("a ** 0.5", 4.0, 2.0)],
)
def test_additional_nonlinear_arithmetic(
    nonlinear_ownership_data, parameter, expression, coefficient, expected
):
    data = nonlinear_ownership_data
    formula = bmb.Formula(
        "y ~ a * x" if parameter == "sigma" else "y ~ b * x",
        f"{parameter} ~ {expression}",
        nlpars=("a",) if parameter == "sigma" else ("a", "b"),
    )
    model = bmb.Model(formula, data)
    model.build()
    draws = xr.Dataset({"a": (("chain", "draw"), [[coefficient]])})
    if parameter == "b":
        draws["sigma"] = (("chain", "draw"), [[1.0]])
    result = model.predict(xr.DataTree.from_dict({"posterior": draws}), inplace=False)
    if parameter == "sigma":
        np.testing.assert_allclose(result.posterior.sigma, np.exp(expected))
    else:
        np.testing.assert_allclose(result.posterior.mu, expected * data.x.to_numpy()[None, None, :])


@pytest.mark.parametrize("predictor", ["x", "x:z"])
@pytest.mark.parametrize("dependent_scale", [False, True])
def test_additive_parent_with_nonlinear_auxiliary(
    nonlinear_ownership_data, predictor, dependent_scale
):
    data = nonlinear_ownership_data
    sigma_formula = "sigma ~ 0.5 * log(mu ** 2 + a ** 2)" if dependent_scale else "sigma ~ a"
    model = bmb.Model(
        bmb.Formula(f"y ~ {predictor}", sigma_formula, nlpars=("a",)),
        data,
        center_predictors=False,
    )
    model.build()
    assert not model.parameters["mu"].is_nonlinear
    assert model.parameters["sigma"].is_nonlinear
    draws = xr.Dataset(
        {
            "Intercept": (("chain", "draw"), [[1.0]]),
            predictor: (("chain", "draw"), [[0.2]]),
            "a": (("chain", "draw"), [[0.3]]),
        }
    )
    idata = xr.DataTree.from_dict({"posterior": draws})
    for new_data in (None, data.iloc[:2].assign(x=[0.5, 1.5])):
        observations = data if new_data is None else new_data
        covariate = observations.x if predictor == "x" else observations.x * observations.z
        mu = 1.0 + 0.2 * covariate.to_numpy()
        sigma = np.sqrt(mu**2 + 0.3**2) if dependent_scale else np.exp(0.3)
        result = model.predict(
            idata, data=None if new_data is None else new_data.drop(columns="y"), inplace=False
        )
        group = result.posterior if new_data is None else result.predictions
        np.testing.assert_allclose(group.mu, mu[None, None, :])
        np.testing.assert_allclose(group.sigma, np.broadcast_to(sigma, group.sigma.shape))
        likelihood = model.compute_log_likelihood(idata, data=new_data, inplace=False)
        expected = stats.norm.logpdf(observations.y, loc=mu, scale=sigma)
        np.testing.assert_allclose(likelihood.log_likelihood.y, expected[None, None, :])


def test_nonlinear_auxiliary_prediction_rejects_missing_parent_data():
    data = pd.DataFrame(
        {"y": [0.2, 0.4, 0.6, 0.8], "x": [np.nan, 1.0, 2.0, 3.0], "z": [0.0, np.nan, 0.5, 1.0]}
    )
    formula = bmb.Formula("y ~ x", "sigma ~ exp(a * z)", nlpars=("a",))
    model = bmb.Model(formula, data, dropna=True)
    model.build()
    draws = xr.Dataset({name: (("chain", "draw"), [[0.2]]) for name in ["Intercept", "x", "a"]})
    with pytest.raises(ValueError, match="incomplete rows"):
        model.predict(
            xr.DataTree.from_dict({"posterior": draws}),
            data=pd.DataFrame({"x": [np.nan, 1.0], "z": [0.0, 0.5]}),
            inplace=False,
        )


@pytest.mark.usefixtures("mock_pymc_sample")
def test_intermediate_parameter_is_filtered_from_prior_and_posterior():
    data = pd.DataFrame({"y": [0.2, 0.3, 0.4], "x": [1.0, 2.0, 3.0]})
    formula = bmb.Formula("y ~ a * x", "a ~ b + 1", nlpars=("a", "b"))
    model = bmb.Model(formula, data, center_predictors=False)
    model.build()

    prior = model.backend.prior_predictive(draws=2, prior_only=True, random_seed=123)
    idata = model.fit(draws=2, chains=1, include_response_params=True, random_seed=123)

    assert "a" not in prior.prior
    assert "a" not in idata.posterior
    assert {"b", "mu"} <= set(idata.posterior.data_vars)


@pytest.mark.parametrize("out_of_sample", [False, True])
def test_nonlinear_parameter_dag_prediction(
    nonlinear_parameter_dag_model, nonlinear_parameter_dag_draws, out_of_sample
):
    model = nonlinear_parameter_dag_model
    idata = xr.DataTree.from_dict({"posterior": nonlinear_parameter_dag_draws})
    data = (
        pd.DataFrame({"distance": [0.25, 1.25], "attempts": [30, 120]})
        if out_of_sample
        else model.data
    )

    result = model.predict(idata, data=data if out_of_sample else None, inplace=False)
    group = result.predictions if out_of_sample else result.posterior
    expected_mu, expected_sigma = golf_parameter_values(nonlinear_parameter_dag_draws, data)

    np.testing.assert_allclose(group.mu, expected_mu)
    np.testing.assert_allclose(group.sigma, expected_sigma)


@pytest.mark.parametrize("out_of_sample", [False, True])
def test_nonlinear_parameter_dag_log_likelihood(
    nonlinear_parameter_dag_model, nonlinear_parameter_dag_draws, out_of_sample
):
    model = nonlinear_parameter_dag_model
    idata = xr.DataTree.from_dict({"posterior": nonlinear_parameter_dag_draws})
    data = (
        pd.DataFrame(
            {
                "distance": [0.25, 1.25],
                "attempts": [30, 120],
                "success_rate": [0.39, 0.30],
            }
        )
        if out_of_sample
        else model.data
    )

    result = model.compute_log_likelihood(
        idata, data=data if out_of_sample else None, inplace=False
    )
    mu, sigma = golf_parameter_values(nonlinear_parameter_dag_draws, data)
    expected = norm.logpdf(data.success_rate.to_numpy(), loc=mu, scale=sigma)

    np.testing.assert_allclose(result.log_likelihood.success_rate, expected)


@pytest.mark.parametrize("out_of_sample", [False, True])
def test_exponential_log_likelihood_matches_normal(nonlinear_exponential_model, out_of_sample):
    posterior = xr.Dataset(
        {
            "a_Intercept": (("chain", "draw"), [[0.4, -0.2]]),
            "a_z": (("chain", "draw"), [[0.2, 0.5]]),
            "b": (("chain", "draw"), [[1.5, 2.0]]),
            "k": (("chain", "draw"), [[0.8, 1.2]]),
            "sigma": (("chain", "draw"), [[0.3, 0.7]]),
        }
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})
    data = (
        pd.DataFrame({"x": [0.2, 2.5], "z": [1.5, -0.5], "y": [2.2, 0.3]})
        if out_of_sample
        else nonlinear_exponential_model.data
    )
    result = nonlinear_exponential_model.compute_log_likelihood(
        idata, data=data if out_of_sample else None, inplace=False
    )
    x = xr.DataArray(data["x"].to_numpy(), dims="__obs__")
    z = xr.DataArray(data["z"].to_numpy(), dims="__obs__")
    mu = posterior["a_Intercept"] + posterior["a_z"] * z
    mu += posterior["b"] * np.exp(-posterior["k"] * x)
    expected = norm.logpdf(data["y"].to_numpy(), loc=mu, scale=posterior["sigma"].values[..., None])

    np.testing.assert_allclose(result.log_likelihood["y"], expected)
    assert "log_likelihood" not in idata


def test_zero_predictor_broadcasts_for_new_observations():
    data = pd.DataFrame({"x": [0.0, 1.0, 2.0], "y": [0.1, 1.2, 2.1]})
    model = bmb.Model(bmb.Formula("y ~ 0 + nl(a + x)", "a ~ 0", nlpars=("a",)), data)
    model.build()
    idata = xr.DataTree.from_dict(
        {"posterior": xr.Dataset({"sigma": (("chain", "draw"), [[0.2]])})}
    )

    fitted = model.predict(idata, inplace=False)
    predicted = model.predict(idata, data=pd.DataFrame({"x": [3.0, 4.0]}), inplace=False)

    np.testing.assert_allclose(fitted.posterior["mu"], [[[0.0, 1.0, 2.0]]])
    np.testing.assert_allclose(predicted.predictions["mu"], [[[3.0, 4.0]]])


@pytest.mark.parametrize("out_of_sample", [False, True])
def test_multiple_nonlinear_summands_share_parameter(out_of_sample):
    data = pd.DataFrame({"x": [0.0, 0.5, 1.5, 3.0], "y": [2.0, 1.5, 1.0, 0.8]})
    formula = bmb.Formula(
        "y ~ a * exp(-k * x) + b * exp(-2 * k * x)",
        nlpars=("a", "b", "k"),
    )
    model = bmb.Model(formula, data)
    model.build()
    posterior = xr.Dataset(
        {
            "a": (("chain", "draw"), [[0.4, 1.2]]),
            "b": (("chain", "draw"), [[1.5, 2.0]]),
            "k": (("chain", "draw"), [[0.8, 1.2]]),
            "sigma": (("chain", "draw"), [[0.3, 0.7]]),
        }
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})
    prediction_data = pd.DataFrame({"x": [0.2, 2.5]}) if out_of_sample else data
    result = model.predict(idata, data=prediction_data if out_of_sample else None, inplace=False)
    x = xr.DataArray(prediction_data["x"].to_numpy(), dims="__obs__")
    a = posterior["a"]
    b = posterior["b"]
    k = posterior["k"]
    expected = a * np.exp(-k * x) + b * np.exp(-2 * k * x)
    actual = result.predictions["mu"] if out_of_sample else result.posterior["mu"]

    assert actual.dims == ("chain", "draw", "__obs__")
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("out_of_sample", [False, True])
def test_nonlinear_parameter_offset_prediction(out_of_sample):
    data = pd.DataFrame(
        {
            "x": [0.0, 0.5, 1.5, 3.0],
            "z": [-1.0, 0.0, 0.5, 2.0],
            "exposure": [0.2, 0.5, 1.0, 1.5],
            "y": [0.1, 1.5, 3.0, 5.8],
        }
    )
    formula = bmb.Formula("y ~ exp(a) * x", "a ~ 1 + z + offset(exposure)", nlpars=("a",))
    model = bmb.Model(formula, data, center_predictors=False)
    model.build()
    posterior = xr.Dataset(
        {
            "a_Intercept": (("chain", "draw"), [[0.4, -0.2]]),
            "a_z": (("chain", "draw"), [[0.2, 0.5]]),
            "sigma": (("chain", "draw"), [[0.3, 0.7]]),
        }
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})
    prediction_data = (
        pd.DataFrame({"x": [0.2, 2.5], "z": [1.5, -0.5], "exposure": [0.7, 2.0]})
        if out_of_sample
        else data
    )
    result = model.predict(idata, data=prediction_data if out_of_sample else None, inplace=False)
    x = xr.DataArray(prediction_data["x"].to_numpy(), dims="__obs__")
    z = xr.DataArray(prediction_data["z"].to_numpy(), dims="__obs__")
    exposure = xr.DataArray(prediction_data["exposure"].to_numpy(), dims="__obs__")
    a = posterior["a_Intercept"] + posterior["a_z"] * z + exposure
    expected = np.exp(a) * x
    actual = result.predictions["mu"] if out_of_sample else result.posterior["mu"]

    assert actual.dims == ("chain", "draw", "__obs__")
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("out_of_sample", [False, True])
def test_golf_probability_and_log_likelihood(golf_model, out_of_sample):
    posterior = xr.Dataset({"sigma_angle": (("chain", "draw"), [[0.02, 0.03]])})
    idata = xr.DataTree.from_dict({"posterior": posterior})
    data = golf_model.data
    if out_of_sample:
        data = pd.DataFrame(
            {
                "distance": [6.0, 10.0],
                "attempts": [272, 200],
                "successes": [149, 67],
                "ball_radius": np.repeat((1.68 / 2) / 12, 2),
                "hole_radius": np.repeat((4.25 / 2) / 12, 2),
            }
        )

    result = golf_model.predict(idata, data=data if out_of_sample else None, inplace=False)
    group = result.predictions if out_of_sample else result.posterior
    threshold = np.arcsin((data["hole_radius"] - data["ball_radius"]) / data["distance"])
    probability = (
        2 * norm.cdf(threshold.to_numpy()[None, :] / posterior["sigma_angle"].to_numpy()[..., None])
        - 1
    )

    np.testing.assert_allclose(group["p"], probability)
    result = golf_model.compute_log_likelihood(
        idata, data=data if out_of_sample else None, inplace=False
    )
    expected = pm.logp(
        pm.Binomial.dist(n=data["attempts"].to_numpy(), p=probability),
        data["successes"].to_numpy(),
    ).eval()
    np.testing.assert_allclose(result.log_likelihood["successes"], expected, rtol=1e-6)


def test_nonlinear_binomial_literal_trials():
    data = pd.DataFrame({"successes": [6, 13, 18], "x": [0.1, 0.2, 0.3]})
    model = bmb.Model(
        bmb.Formula("p(successes, 62) ~ normal_cdf(a + b * x)", nlpars=("a", "b")),
        data,
        family="binomial",
        link="identity",
    )
    model.build()

    posterior = xr.Dataset(
        {
            "a": (("chain", "draw"), [[-0.4, 0.3]]),
            "b": (("chain", "draw"), [[0.8, -0.2]]),
        }
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})

    prediction = model.predict(idata, inplace=False)
    x = xr.DataArray(data.x.to_numpy(), dims="__obs__")
    expected_probability = ndtr(posterior.a + posterior.b * x)
    np.testing.assert_allclose(prediction.posterior.p, expected_probability)

    likelihood = model.compute_log_likelihood(idata, inplace=False)
    expected_likelihood = pm.logp(
        pm.Binomial.dist(n=62, p=expected_probability.values), data.successes.to_numpy()
    ).eval()
    np.testing.assert_allclose(likelihood.log_likelihood.successes, expected_likelihood)


def test_nonlinear_beta_binomial_proportion_prediction_and_likelihood():
    data = pd.DataFrame({"successes": [6, 13, 18], "attempts": [59, 60, 62], "x": [0.1, 0.2, 0.3]})
    model = bmb.Model(
        bmb.Formula("prop(successes, attempts) ~ a + b * x", nlpars=("a", "b")),
        data,
        family="beta_binomial",
        priors={"kappa": 10.0},
    )
    model.build()
    posterior = xr.Dataset(
        {
            "a": (("chain", "draw"), [[-0.4, 0.3]]),
            "b": (("chain", "draw"), [[0.8, -0.2]]),
        }
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})

    prediction = model.predict(idata, inplace=False)
    x = xr.DataArray(data.x.to_numpy(), dims="__obs__")
    expected_mu = expit(posterior.a + posterior.b * x)
    np.testing.assert_allclose(prediction.posterior.mu, expected_mu)

    likelihood = model.compute_log_likelihood(idata, inplace=False)
    expected_likelihood = pm.logp(
        pm.BetaBinomial.dist(
            n=data.attempts.to_numpy(),
            alpha=expected_mu.values * 10,
            beta=(1 - expected_mu.values) * 10,
        ),
        data.successes.to_numpy(),
    ).eval()
    np.testing.assert_allclose(likelihood.log_likelihood.successes, expected_likelihood)


@pytest.mark.parametrize(
    "family, link, inverse_link, distribution, parent, auxiliary",
    [
        ("poisson", "log", np.exp, pm.Poisson, "mu", {}),
        ("bernoulli", "logit", expit, pm.Bernoulli, "p", {}),
        ("bernoulli", "probit", ndtr, pm.Bernoulli, "p", {}),
        ("bernoulli", "cloglog", lambda x: -np.expm1(-np.exp(x)), pm.Bernoulli, "p", {}),
        ("gaussian", "identity", lambda x: x, pm.Normal, "mu", {"sigma": 1.0}),
        (
            "poisson",
            bmb.Link("scaled_log", inverse_link=lambda x: pm.math.exp(x / 2)),
            lambda x: np.exp(x / 2),
            pm.Poisson,
            "mu",
            {},
        ),
    ],
)
def test_parent_link_matches_pymc_and_prediction(
    family, link, inverse_link, distribution, parent, auxiliary
):
    data = pd.DataFrame({"y": [0, 1, 0, 1], "x": [-1.0, -0.3, 0.2, 0.7]})
    model = bmb.Model(
        bmb.Formula("y ~ a + b * x ** 2", nlpars=("a", "b")),
        data,
        family=family,
        link={parent: link},
        priors=auxiliary,
    )
    model.build()
    draws = xr.Dataset(
        {
            "a": (("chain", "draw"), [[-0.4, 0.3]]),
            "b": (("chain", "draw"), [[0.8, -0.2]]),
        }
    )
    idata = xr.DataTree.from_dict({"posterior": draws})
    with model.backend.model:
        actual = pm.compute_deterministics(draws, progressbar=False)
    assert "a" not in actual
    assert model.backend.model.named_vars_to_dims["a"] == ()
    for new_data in (None, pd.DataFrame({"x": [0.1, 1.4], "y": [1, 0]})):
        prediction_data = data if new_data is None else new_data
        eta = np.array([-0.4, 0.3])[:, None] + np.array([0.8, -0.2])[:, None] * (
            prediction_data.x.to_numpy() ** 2
        )
        expected = inverse_link(eta)
        result = model.predict(idata, data=new_data, inplace=False)
        group = result.posterior if new_data is None else result.predictions
        np.testing.assert_allclose(group[parent].values, expected[None])
        likelihood = model.compute_log_likelihood(idata, data=new_data, inplace=False)
        direct = pm.logp(
            distribution.dist(**{parent: expected}, **auxiliary), prediction_data.y.to_numpy()
        ).eval()
        np.testing.assert_allclose(likelihood.log_likelihood.y.values, direct[None])


def test_link_preserves_likelihood_parameter_transform():
    data = pd.DataFrame({"y": [0.2, 0.7], "x": [-0.5, 0.5]})
    model = bmb.Model(
        bmb.Formula("y ~ a * x", nlpars=("a",)),
        data,
        family="beta",
        priors={"kappa": 4.0},
    )
    model.build()
    draws = xr.Dataset({"a": (("chain", "draw"), [[1.2]])})
    result = model.compute_log_likelihood(
        xr.DataTree.from_dict({"posterior": draws}), inplace=False
    )
    mu = expit(1.2 * data.x.to_numpy())
    expected = pm.logp(pm.Beta.dist(alpha=mu * 4, beta=(1 - mu) * 4), data.y).eval()
    np.testing.assert_allclose(result.log_likelihood.y.values, [[expected]])


def test_scalar_predictor_transform_receives_auxiliary_parameters(monkeypatch):
    data = pd.DataFrame({"y": [0.0, 1.0], "x": [-0.5, 0.5]})
    model = bmb.Model(bmb.Formula("y ~ a * x", nlpars=("a",)), data, priors={"sigma": 2.0})
    monkeypatch.setitem(
        transforms_registry.additive_predictors,
        (type(model.family), "mu"),
        lambda value, parameters, inverse_link: inverse_link(value + parameters["sigma"]),
    )
    model.build()
    draws = xr.Dataset({"a": (("chain", "draw"), [[1.2]])})
    result = model.predict(xr.DataTree.from_dict({"posterior": draws}), inplace=False)
    np.testing.assert_allclose(result.posterior.mu.values, [[[1.4, 2.6]]])


@pytest.mark.parametrize("transform", ["inverse_link", "predictor"])
def test_scalar_transform_result_broadcasts_for_prediction(monkeypatch, transform):
    data = pd.DataFrame({"y": [0.0, 1.0], "x": [-0.5, 0.5]})
    link = {"mu": bmb.Link("constant", inverse_link=lambda value: 1.0)}
    model = bmb.Model(
        bmb.Formula("y ~ a * x", nlpars=("a",)),
        data,
        priors={"sigma": 1.0},
        link=link if transform == "inverse_link" else None,
    )
    if transform == "predictor":
        monkeypatch.setitem(
            transforms_registry.additive_predictors,
            (type(model.family), "mu"),
            lambda value, parameters, inverse_link: 1.0,
        )
    model.build()
    draws = xr.Dataset({"a": (("chain", "draw"), [[1.2]])})
    idata = xr.DataTree.from_dict({"posterior": draws})
    for new_data in (None, pd.DataFrame({"x": [-1.0, 0.0, 1.0]})):
        result = model.predict(idata, data=new_data, inplace=False)
        group = result.posterior if new_data is None else result.predictions
        size = len(data) if new_data is None else len(new_data)
        np.testing.assert_array_equal(group.mu.values, np.ones((1, 1, size)))


@pytest.mark.parametrize("family, inverse_link", [("gaussian", lambda x: x), ("poisson", np.exp)])
@pytest.mark.parametrize("predictor", ["a ~ 0", "a ~ 1"])
def test_intercept_only_prediction_accepts_row_only_data(family, inverse_link, predictor):
    model = bmb.Model(
        bmb.Formula("y ~ a + b", predictor, nlpars=("a", "b")),
        pd.DataFrame({"y": [0, 1]}),
        family=family,
        priors={"sigma": 1.0} if family == "gaussian" else None,
    )
    model.build()
    value = 0.5 if predictor == "a ~ 1" else 0.0
    draws = xr.Dataset({"b": (("chain", "draw"), [[0.2]])})
    if predictor == "a ~ 1":
        draws["a_Intercept"] = (("chain", "draw"), [[value]])
    idata = xr.DataTree.from_dict({"posterior": draws})
    result = model.predict(idata, data=pd.DataFrame(index=range(3)), inplace=False)
    np.testing.assert_allclose(
        result.predictions.mu.values, np.full((1, 1, 3), inverse_link(value + 0.2))
    )
    with pytest.raises(ValueError, match="does not contain any complete observation"):
        model.predict(idata, data=pd.DataFrame(), inplace=False)


def test_bare_nonlinear_coefficient_broadcasts_without_data_columns():
    model = bmb.Model(
        bmb.Formula("y ~ a", nlpars=("a",)),
        pd.DataFrame({"y": [0, 1]}),
        priors={"sigma": 1.0},
    )
    model.build()
    draws = xr.Dataset({"a": (("chain", "draw"), [[0.5]])})
    idata = xr.DataTree.from_dict({"posterior": draws})
    for new_data in (None, pd.DataFrame(index=range(3))):
        result = model.predict(idata, data=new_data, inplace=False)
        group = result.posterior if new_data is None else result.predictions
        size = 2 if new_data is None else 3
        np.testing.assert_allclose(group.mu.values, np.full((1, 1, size), 0.5))
        assert ("a" in group) is (new_data is None)


def test_predict_with_shared_dependency(nonlinear_ownership_data):
    model = bmb.Model(
        bmb.Formula("y ~ a + c * x", "a ~ b + c * z + sigma", "c ~ 1 + z", nlpars=("a", "b", "c")),
        nonlinear_ownership_data,
        center_predictors=False,
    )
    model.build()
    draws = xr.Dataset(
        {
            name: (("chain", "draw"), [[value]])
            for name, value in {"b": 0.4, "c_Intercept": 0.2, "c_z": 0.3, "sigma": 0.5}.items()
        }
    )
    idata = xr.DataTree.from_dict({"posterior": draws})
    for data in (None, nonlinear_ownership_data.iloc[:2].assign(x=0.7, z=0.2)):
        result = model.predict(idata, data=data, inplace=False)
        observations = model.data if data is None else data
        posterior = result.posterior if data is None else result.predictions
        c = 0.2 + 0.3 * observations.z
        expected = 0.4 + c * observations.z + 0.5 + c * observations.x
        np.testing.assert_allclose(posterior.mu, expected.to_numpy()[None, None, :])


def nonlinear_aliases(auxiliary=True, groups=False):
    return {
        "mu": {"mu": "mean"},
        "a": {"a": "baseline", "Intercept": "a0"} if groups else "a0",
        "sigma": {"sigma": "noise", "Intercept": "s0", "z": "noise_z"} if auxiliary else "noise",
        "y": "response",
    }


@pytest.fixture
def linked_auxiliary_model():
    data = pd.DataFrame(
        {"x": [0.0, 0.5, 1.5, 2.0], "z": [-1.0, 0.0, 0.5, 1.0], "y": [0.2, 0.4, 0.7, 0.6]}
    )
    formula = bmb.Formula("y ~ a + b * exp(-x)", "kappa ~ 1 + z", nlpars=("a", "b"))
    model = bmb.Model(
        formula,
        data,
        family="beta",
        center_predictors=False,
        priors={
            "a": bmb.Prior("Normal", mu=0, sigma=1),
            "b": bmb.Prior("Normal", mu=0, sigma=1),
            "kappa": {term: bmb.Prior("Normal", mu=0, sigma=1) for term in ("Intercept", "z")},
        },
    )
    model.set_alias(
        {
            "y": "outcome",
            "mu": {"mu": "probability"},
            "a": "a0",
            "b": "b0",
            "kappa": {"kappa": "precision", "Intercept": "p0", "z": "pz"},
        }
    )
    model.build()
    return model


def ordinal_probabilities(family, eta, threshold, alpha=None, delta=None, link="logit"):
    from scipy.special import softmax

    inverse_link = ndtr if link == "probit" else expit
    eta = np.asarray(eta)[..., None]
    if family == "cumulative":
        cumulative = inverse_link(threshold - eta)
        return np.concatenate(
            [cumulative[..., :1], np.diff(cumulative, axis=-1), 1 - cumulative[..., -1:]],
            axis=-1,
        )
    if family in ("sratio", "cratio"):
        if family == "sratio":
            stop = inverse_link(threshold - eta)
            survive = 1 - stop
        else:
            survive = inverse_link(eta - threshold)
            stop = 1 - survive
        survival = np.cumprod(survive, axis=-1)
        return np.concatenate(
            [stop[..., :1], stop[..., 1:] * survival[..., :-1], survival[..., -1:]],
            axis=-1,
        )
    if family == "acat":
        log_odds = eta - threshold
        log_weights = np.concatenate(
            [np.zeros_like(log_odds[..., :1]), np.cumsum(log_odds, axis=-1)], axis=-1
        )
        return softmax(log_weights, axis=-1)
    phi = np.r_[0, np.cumsum(delta[:-1]), 1]
    intercepts = np.r_[0, alpha]
    return softmax(intercepts + eta * phi, axis=-1)


def truncated_nonlinear_data():
    return pd.DataFrame(
        {
            "x": [-0.8, 0.0, 0.5, 0.9],
            "z": [0.0, 1.0, 0.5, -0.5],
            "y": [0.0, 0.4, 1.1, 0.4],
            "lower": [-1.0, -0.5, 0.0, -0.25],
            "upper": [0.5, 1.2, 1.8, 1.0],
        }
    )


def truncated_nonlinear_model(data, response="truncated(y, lower, upper)"):
    formula = bmb.Formula(f"{response} ~ a + rate * x", "a ~ 1 + z", nlpars=("a", "rate"))
    priors = {
        "a": {"Intercept": normal_prior(), "z": normal_prior()},
        "rate": normal_prior(),
        "sigma": bmb.Prior("HalfNormal", sigma=1),
    }
    return bmb.Model(formula, data, priors=priors, center_predictors=False)


def exponential_competing_risks_loglik(mu, data):
    times = data.time.to_numpy()
    status = (data.status.to_numpy() == "right").astype(int)
    causes = np.array(
        [0 if cause == "none" else ["cause_a", "cause_b"].index(cause) + 1 for cause in data.cause]
    )
    log_survival = -times * (1 / mu).sum(axis=-1)
    rows = np.arange(len(data))
    cause_index = np.maximum(causes - 1, 0)
    event_loglik = log_survival - np.log(mu[rows, cause_index])
    return np.where(status == 1, log_survival, event_loglik)


def test_auxiliary_graph_matches_direct_pymc():
    data = nonlinear_auxiliary_data()
    model = bmb.Model(nonlinear_auxiliary_formula(), data, center_predictors=False)
    model.build()
    draws = xr.Dataset(
        {
            "a": (("chain", "draw"), [[2.0]]),
            "sigma_Intercept": (("chain", "draw"), [[-0.5]]),
            "sigma_z": (("chain", "draw"), [[0.3]]),
        }
    )
    with model.backend.model:
        actual = pm.compute_deterministics(draws, progressbar=False)
    np.testing.assert_allclose(actual.mu.values, [[2 * data.x]])
    np.testing.assert_allclose(actual.sigma.values, [[np.exp(-0.5 + 0.3 * data.z)]])
    likelihood = model.compute_log_likelihood(
        xr.DataTree.from_dict({"posterior": draws}), inplace=False
    )
    direct = pm.logp(
        pm.Normal.dist(mu=2 * data.x, sigma=np.exp(-0.5 + 0.3 * data.z)), data.y
    ).eval()
    np.testing.assert_allclose(likelihood.log_likelihood.y.values, [[direct]])


@pytest.mark.usefixtures("mock_pymc_sample")
@pytest.mark.parametrize("sparse_dot", [False, True])
def test_auxiliary_group_prediction_and_likelihood(monkeypatch, sparse_dot):
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)
    model = bmb.Model(
        nonlinear_auxiliary_formula(groups=True),
        nonlinear_auxiliary_data(),
        noncentered={"a": False, "sigma": True},
    )
    idata = model.fit(draws=3, chains=1, include_response_params=True, random_seed=123)
    assert {"mu", "sigma"} <= set(idata.posterior)
    assert "a" not in idata.posterior
    new_data = nonlinear_auxiliary_data().iloc[:3].copy()
    new_data["z"] += 1
    result = model.predict(idata, data=new_data, kind="response", inplace=False)
    assert result.predictions.sigma.shape == (1, 3, 3)
    assert result.predictions.y.shape == (1, 3, 3)
    x = xr.DataArray(new_data.x.to_numpy(), dims="__obs__")
    z = xr.DataArray(new_data.z.to_numpy(), dims="__obs__")
    group = idata.posterior["a_1|group"].sel(group_dim="a")
    expected_mu = (idata.posterior.a_Intercept + group) * x
    expected_sigma = np.exp(
        idata.posterior.sigma_Intercept
        + idata.posterior.sigma_z * z
        + idata.posterior["sigma_1|group"].sel(group_dim="a")
    )
    np.testing.assert_allclose(result.predictions.mu, expected_mu)
    np.testing.assert_allclose(result.predictions.sigma, expected_sigma)
    likelihood = model.compute_log_likelihood(idata, data=new_data, inplace=False)
    assert likelihood.log_likelihood.y.shape == (1, 3, 3)
    y = xr.DataArray(new_data.y.to_numpy(), dims="__obs__")
    expected_log_likelihood = (
        -0.5 * np.log(2 * np.pi)
        - np.log(expected_sigma)
        - 0.5 * ((y - expected_mu) / expected_sigma) ** 2
    )
    np.testing.assert_allclose(likelihood.log_likelihood.y, expected_log_likelihood)
    new_data.loc[new_data.index[0], "z"] = np.nan
    with pytest.raises(ValueError, match="incomplete rows"):
        model.predict(idata, data=new_data, inplace=False)


@pytest.mark.parametrize("auxiliary", [False, True])
@pytest.mark.parametrize("bare", [False, True])
def test_alias_predictions_likelihood_and_rebuild(auxiliary, bare):
    model = nonlinear_alias_model(auxiliary=auxiliary, bare=bare)
    model.build()
    values = {"a": 2.0}
    values.update({"sigma_Intercept": -0.5, "sigma_z": 0.3} if auxiliary else {"sigma": 0.8})
    draws = xr.Dataset({name: (("chain", "draw"), [[value]]) for name, value in values.items()})
    original = model.predict(xr.DataTree.from_dict({"posterior": draws}), inplace=False)
    model.set_alias(nonlinear_aliases(auxiliary))
    model.build()
    renamed = {"a": "a0"}
    renamed.update(
        {"sigma_Intercept": "s0", "sigma_z": "noise_z"} if auxiliary else {"sigma": "noise"}
    )
    idata = xr.DataTree.from_dict({"posterior": draws.rename(renamed)})
    result = model.predict(idata, inplace=False)
    np.testing.assert_allclose(result.posterior["mean"], original.posterior["mu"])
    for data in (model.data, model.data.iloc[:3].assign(x=0.7, z=0.4)):
        result = model.predict(idata, data=data, inplace=False)
        expected = np.full(len(data), 2.0) if bare else 2 * data.x.to_numpy()
        scale = np.exp(-0.5 + 0.3 * data.z) if auxiliary else 0.8
        np.testing.assert_allclose(result.predictions["mean"], [[expected]])
        likelihood = model.compute_log_likelihood(idata, data=data, inplace=False)
        direct = pm.logp(pm.Normal.dist(mu=expected, sigma=scale), data.y).eval()
        np.testing.assert_allclose(likelihood.log_likelihood.response, [[direct]])


@pytest.mark.parametrize("auxiliary", [False, True])
def test_alias_prior_filtering(auxiliary):
    model = nonlinear_alias_model(groups=True, auxiliary=auxiliary)
    mapping = nonlinear_aliases(auxiliary, groups=True)
    mapping["a"].update({"1|g": "by_group", "sigma": "group_sd"})
    model.set_alias(mapping)
    model.build()
    prior = model.backend.prior_predictive(
        draws=3, prior_only=True, omit_group_specific=True, random_seed=123
    )
    assert "a0" in prior.prior
    assert "by_group_group_sd" in prior.prior
    assert not {"mean", "baseline", "by_group", "sigma_1|g"} & set(prior.prior)
    assert ("noise" in prior.prior) is not auxiliary


@pytest.mark.usefixtures("mock_pymc_sample")
@pytest.mark.parametrize("sparse_dot", [False, True])
@pytest.mark.parametrize("include_response_params", [False, True])
def test_alias_group_sampling_and_unknown_prediction(
    monkeypatch, sparse_dot, include_response_params
):
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)
    model = nonlinear_alias_model(groups=True)
    mapping = nonlinear_aliases(groups=True)
    mapping["a"].update({"1|g": "by_group", "sigma": "group_sd"})
    mapping["sigma"].update({"1|g": "noise_group", "sigma": "noise"})
    model.set_alias(mapping)
    idata = model.fit(draws=3, chains=1, include_response_params=include_response_params)
    assert "baseline" not in idata.posterior
    assert ("mean" in idata.posterior) is include_response_params
    assert ("noise" in idata.posterior) is include_response_params
    assert "by_group_group_sd" in idata.posterior
    for group in ("u", "unseen"):
        data = model.data.iloc[:3].assign(g=group)
        prediction = model.predict(
            idata, data=data, kind="response", inplace=False, random_seed=123
        )
        assert prediction.predictions.response.shape == (1, 3, 3)
        assert prediction.predictions["mean"].shape == (1, 3, 3)
        if group == "unseen":
            with pytest.raises(ValueError, match="Cannot compute log likelihood for new groups"):
                model.compute_log_likelihood(idata, data=data, inplace=False)
        else:
            likelihood = model.compute_log_likelihood(idata, data=data, inplace=False)
            assert likelihood.log_likelihood.response.shape == (1, 3, 3)


@pytest.mark.usefixtures("mock_pymc_sample")
@pytest.mark.parametrize("nonlinear", [False, True])
@pytest.mark.parametrize("omit_offsets", [False, True])
def test_offset_suffix_aliases_remain_in_prior_and_posterior(nonlinear, omit_offsets):
    model = nonlinear_alias_model(groups=True, auxiliary=False)
    if nonlinear:
        model.set_alias(
            {"a": {"Intercept": "baseline_offset", "1|g": "group_offset"}, "sigma": "noise_offset"}
        )
    else:
        model = bmb.Model("y ~ x + (1|g)", model.data)
        model.set_alias(
            {"Intercept": "baseline_offset", "1|g": "group_offset", "sigma": "noise_offset"}
        )
    model.build()
    for prior_only in (False, True):
        prior = model.backend.prior_predictive(
            draws=3, prior_only=prior_only, omit_offsets=omit_offsets, random_seed=123
        )
        assert {"baseline_offset", "noise_offset", "group_offset"} <= set(prior.prior)
        assert ("group_offset_offset" in prior.prior) is not omit_offsets
    posterior = model.fit(draws=3, chains=1, omit_offsets=omit_offsets).posterior
    assert {"baseline_offset", "noise_offset", "group_offset"} <= set(posterior)
    assert ("group_offset_offset" in posterior) is not omit_offsets


@pytest.mark.usefixtures("mock_pymc_sample")
@pytest.mark.parametrize("override", [False, True])
def test_offset_inventory_respects_prior_override(override):
    model = nonlinear_alias_model(groups=True, auxiliary=False, noncentered=not override)
    model.set_priors(
        {
            "a": {
                "1|g": bmb.Prior(
                    "Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1), noncentered=override
                )
            }
        }
    )
    model.build()
    assert ("a_1|g_offset" in model.backend.model.__bambi_attrs__["offset_names"]) is override
    prior = model.backend.prior_predictive(draws=3, omit_offsets=True, random_seed=123)
    assert "a_1|g_offset" not in prior.prior
    assert "a_1|g" in prior.prior
    idata = model.fit(draws=3, chains=1)
    prediction = model.predict(idata, data=model.data.iloc[:3], inplace=False)
    assert prediction.predictions.mu.shape == (1, 3, 3)
    likelihood = model.compute_log_likelihood(idata, inplace=False)
    assert likelihood.log_likelihood.y.shape == (1, 3, 12)


def test_offset_inventory_includes_recursive_hyperpriors():
    model = nonlinear_alias_model(groups=True, auxiliary=False)
    model.set_priors(
        {
            "a": {
                "1|g": bmb.Prior(
                    "Normal",
                    mu=0,
                    sigma=bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1)),
                )
            }
        }
    )
    model.build()
    assert model.backend.model.__bambi_attrs__["offset_names"] == {
        "a_1|g_offset",
        "a_1|g_sigma_offset",
    }
    prior = model.backend.prior_predictive(draws=3, omit_offsets=True, random_seed=123)
    assert {"a_1|g", "a_1|g_sigma", "a_1|g_sigma_sigma"} <= set(prior.prior)
    assert not model.backend.model.__bambi_attrs__["offset_names"] & set(prior.prior)


@pytest.mark.parametrize("out_of_sample", [False, True])
def test_link_auxiliary_and_aliases_match_direct_pymc(linked_auxiliary_model, out_of_sample):
    model = linked_auxiliary_model
    data = model.data
    posterior = xr.Dataset(
        {
            name: (("chain", "draw"), [values])
            for name, values in {
                "a0": [-0.4, 0.2],
                "b0": [0.8, -0.3],
                "p0": [1.0, 1.5],
                "pz": [0.2, -0.1],
            }.items()
        }
    )
    with pm.Model(coords={"__obs__": range(len(data))}) as reference:
        x = pm.Data("x", data.x, dims="__obs__")
        z = pm.Data("z", data.z, dims="__obs__")
        y = pm.Data("y", data.y, dims="__obs__")
        a0 = pm.Normal("a0", mu=0, sigma=1)
        b0 = pm.Normal("b0", mu=0, sigma=1)
        p0 = pm.Normal("p0", mu=0, sigma=1)
        pz = pm.Normal("pz", mu=0, sigma=1)
        probability = pm.Deterministic(
            "probability", pm.math.sigmoid(a0 + b0 * pm.math.exp(-x)), dims="__obs__"
        )
        precision = pm.Deterministic("precision", pm.math.exp(p0 + pz * z), dims="__obs__")
        pm.Beta(
            "outcome",
            alpha=probability * precision,
            beta=(1 - probability) * precision,
            observed=y,
            dims="__obs__",
        )

    actual_logp = model.backend.model.compile_logp()
    expected_logp = reference.compile_logp()
    for draw in range(2):
        point = {name: value.values[0, draw] for name, value in posterior.items()}
        np.testing.assert_allclose(actual_logp(point), expected_logp(point))

    if out_of_sample:
        data = pd.DataFrame({"x": [0.2, 2.5], "z": [0.3, -0.7], "y": [0.4, 0.8]})
        pm.set_data(
            {"x": data.x, "z": data.z, "y": data.y},
            coords={"__obs__": range(len(data))},
            model=reference,
        )
    with reference:
        expected = pm.compute_deterministics(
            posterior, var_names=["probability", "precision"], progressbar=False
        )
        expected_likelihood = pm.compute_log_likelihood(
            xr.DataTree.from_dict({"posterior": posterior}), progressbar=False
        )

    idata = xr.DataTree.from_dict({"posterior": posterior})
    prediction_data = data.drop(columns="y") if out_of_sample else None
    predicted = model.predict(idata, data=prediction_data, inplace=False)
    actual = predicted.predictions if out_of_sample else predicted.posterior
    for name in ["probability", "precision"]:
        xr.testing.assert_allclose(actual[name], expected[name])
    likelihood = model.compute_log_likelihood(
        idata, data=data if out_of_sample else None, inplace=False
    )
    xr.testing.assert_allclose(
        likelihood.log_likelihood["outcome"], expected_likelihood.log_likelihood["outcome"]
    )
    assert {"baseline", "amplitude", "mu", "kappa"}.isdisjoint(actual.data_vars)


@pytest.mark.usefixtures("mock_pymc_sample")
@pytest.mark.parametrize("sparse", [False, True])
def test_linked_auxiliary_aliases_with_groups(monkeypatch, sparse):
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse)
    data = pd.DataFrame(
        {
            "x": [0.0, 0.5, 1.5, 2.0],
            "z": [-1.0, 0.0, 0.5, 1.0],
            "y": [0.2, 0.4, 0.7, 0.6],
            "g": ["a", "a", "b", "b"],
        }
    )
    formula = bmb.Formula("y ~ a * exp(-x)", "a ~ 1 + (1 | g)", "kappa ~ 1 + z", nlpars=("a",))
    model = bmb.Model(formula, data, family="beta")
    model.set_alias(
        {
            "y": "outcome",
            "mu": {"mu": "probability"},
            "a": {"a": "baseline", "1|g": "group_effect"},
            "kappa": {"kappa": "precision"},
        }
    )
    idata = model.fit(draws=3, chains=1, random_seed=123)
    new_data = pd.DataFrame({"x": [0.2, 1.0], "z": [-0.5, 0.5], "g": ["a", "new"]})
    for include_groups in [False, True]:
        predicted = model.predict(
            idata,
            data=new_data,
            kind="response",
            include_group_specific=include_groups,
            random_seed=123,
            inplace=False,
        )
        assert predicted.predictions["outcome"].shape == (1, 3, 2)
        assert np.isfinite(predicted.predictions["probability"]).all()
        assert (
            (predicted.predictions["probability"] > 0) & (predicted.predictions["probability"] < 1)
        ).all()
        assert (predicted.predictions["precision"] > 0).all()
        z = xr.DataArray(new_data.z.to_numpy(), dims="__obs__")
        expected_precision = np.exp(idata.posterior.kappa_Intercept + idata.posterior.kappa_z * z)
        np.testing.assert_allclose(predicted.predictions["precision"], expected_precision)
        baseline = idata.posterior["a_Intercept"]
        if include_groups:
            baseline = baseline + idata.posterior["group_effect"].sel(g_dim="a")
        expected = 1 / (1 + np.exp(-baseline * np.exp(-0.2)))
        np.testing.assert_allclose(predicted.predictions["probability"].isel(__obs__=0), expected)


@pytest.mark.parametrize("link", ["identity", "log"])
def test_mixed_predictor_prediction_and_prior_updates(link):
    data = pd.DataFrame(
        {"y": [1.0, 2.0, 3.0, 4.0], "x": [0.0, 1.0, 2.0, 3.0], "z": [1.0, 0.0, 3.0, 2.0]}
    )
    model = bmb.Model(
        bmb.Formula("y ~ nl(b * x + x) + z + offset(z)", nlpars=("b",)),
        data,
        link=link,
        center_predictors=False,
        priors={"Intercept": bmb.Prior("Normal", mu=0, sigma=2)},
    )
    model.set_priors(
        {"z": bmb.Prior("Normal", mu=0, sigma=3), "b": bmb.Prior("Normal", mu=0, sigma=4)}
    )
    assert model.parameters["mu"].terms["z"].prior.args["sigma"] == 3
    assert model.parameter_graph.nonlinear_coefficients["b"].prior.args["sigma"] == 4
    model.set_alias({"mu": {"mu": "mean", "z": "slope"}, "b": "rate"})
    model.build()
    draws = xr.Dataset(
        {
            name: (("chain", "draw"), [[value]])
            for name, value in {"Intercept": 0.5, "slope": 0.3, "rate": 0.2, "sigma": 1.0}.items()
        }
    )
    idata = xr.DataTree.from_dict({"posterior": draws})
    for new_data in [None, data.iloc[:2].assign(x=[0.3, 0.7], z=[0.5, 0.2])]:
        result = model.predict(idata, data=new_data, inplace=False)
        inputs = data if new_data is None else new_data
        expected = 0.5 + 0.3 * inputs.z + 0.2 * inputs.x + inputs.x + inputs.z
        if link == "log":
            expected = np.exp(expected)
        group = result.posterior if new_data is None else result.predictions
        np.testing.assert_allclose(group["mean"], expected.to_numpy()[None, None, :])
        likelihood = model.compute_log_likelihood(idata, data=new_data, inplace=False)
        expected_logp = -0.5 * np.log(2 * np.pi) - 0.5 * (inputs.y - expected) ** 2
        np.testing.assert_allclose(
            likelihood.log_likelihood.y, expected_logp.to_numpy()[None, None, :]
        )
    with pytest.raises(ValueError, match="incomplete rows"):
        model.predict(idata, data=data.assign(z=np.nan), inplace=False)


def test_data_only_nl_contribution():
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [0.1, 0.2, 0.3]})
    model = bmb.Model("y ~ 0 + nl(exp(x) + 1)", data)
    model.build()
    draws = xr.Dataset({"sigma": (("chain", "draw"), [[1.0]])})
    result = model.predict(xr.DataTree.from_dict({"posterior": draws}), inplace=False)
    np.testing.assert_allclose(result.posterior.mu, (np.exp(data.x) + 1).to_numpy()[None, None, :])


@pytest.mark.parametrize("sparse_dot", [False, True])
def test_mixed_predictor_group_contributions(monkeypatch, sparse_dot):
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)
    data = pd.DataFrame(
        {"y": [1.0, 2.0, 3.0, 4.0], "x": [0.0, 1.0, 2.0, 3.0], "group": ["a", "a", "b", "b"]}
    )
    model = bmb.Model(
        bmb.Formula("y ~ 0 + nl(b * x) + (1 | group)", nlpars=("b",)),
        data,
        noncentered=False,
    )
    model.build()
    draws = xr.Dataset(
        {
            "b": (("chain", "draw"), [[0.2]]),
            "sigma": (("chain", "draw"), [[1.0]]),
            "1|group_sigma": (("chain", "draw"), [[0.5]]),
            "1|group": (("chain", "draw", "group_dim"), [[[0.3, -0.4]]]),
        },
        coords={"group_dim": ["a", "b"]},
    )
    idata = xr.DataTree.from_dict({"posterior": draws})
    new_data = pd.DataFrame({"x": [0.5, 1.5], "group": ["b", "a"]})
    for include_groups in [False, True]:
        result = model.predict(
            idata, data=new_data, inplace=False, include_group_specific=include_groups
        )
        expected = 0.2 * new_data.x.to_numpy()
        if include_groups:
            expected += [-0.4, 0.3]
        np.testing.assert_allclose(result.predictions.mu, expected[None, None, :])


@pytest.mark.parametrize("dependent_auxiliary", [False, True])
@pytest.mark.parametrize("aliased", [False, True])
def test_parameter_dependencies_without_nonlinear_declarations(dependent_auxiliary, aliased):
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [1.0, 2.0, 3.0]})
    if dependent_auxiliary:
        formula = bmb.Formula("y ~ x", "sigma ~ mu * x")
        values = {"Intercept": 0.0, "x": 0.2}
    else:
        formula = bmb.Formula("y ~ sigma * x")
        values = {"sigma": 2.0}
    model = bmb.Model(formula, data, center_predictors=False)
    mean_name = "mean" if aliased else "mu"
    if aliased:
        model.set_alias({"mu": {"mu": mean_name}})
    model.build()
    posterior = xr.Dataset({name: (("chain", "draw"), [[value]]) for name, value in values.items()})
    idata = xr.DataTree.from_dict({"posterior": posterior})
    for count in (3, 2, 1):
        new_data = data.iloc[:count].assign(x=np.linspace(0.3, 1.0, count))
        result = model.predict(idata, data=new_data, inplace=False)
        mu = (0.2 if dependent_auxiliary else 2.0) * new_data.x.to_numpy()
        sigma = np.exp(mu * new_data.x.to_numpy()) if dependent_auxiliary else 2.0
        np.testing.assert_allclose(result.predictions[mean_name], mu[None, None, :])
        if dependent_auxiliary:
            np.testing.assert_allclose(result.predictions.sigma, sigma[None, None, :])
        likelihood = model.compute_log_likelihood(idata, data=new_data, inplace=False)
        expected = stats.norm.logpdf(new_data.y, loc=mu, scale=sigma)
        np.testing.assert_allclose(likelihood.log_likelihood.y, expected[None, None, :])
    np.testing.assert_array_equal(model.data.x, data.x)


def test_null_nonlinear_contribution_preserves_auxiliary_link():
    data = linear_data(4)
    posterior = xr.Dataset(
        {
            name: (("chain", "draw"), [[value]])
            for name, value in {
                "Intercept": 0.5,
                "x": 0.2,
                "sigma_Intercept": 0.7,
                "sigma_z": 0.3,
            }.items()
        }
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})
    for rhs in ("z", "z + nl(0)"):
        model = bmb.Model(
            bmb.Formula("y ~ x", f"sigma ~ {rhs}"),
            data,
            center_predictors=False,
        )
        model.build()
        for new_data in (None, data.iloc[:2].assign(z=[0.4, 0.8])):
            inputs = data if new_data is None else new_data
            result = model.predict(idata, data=new_data, inplace=False)
            group = result.posterior if new_data is None else result.predictions
            sigma = np.exp(0.7 + 0.3 * inputs.z.to_numpy())
            np.testing.assert_allclose(group.sigma, sigma[None, None, :])
            likelihood = model.compute_log_likelihood(idata, data=new_data, inplace=False)
            expected = stats.norm.logpdf(inputs.y, loc=0.5 + 0.2 * inputs.x, scale=sigma)
            np.testing.assert_allclose(likelihood.log_likelihood.y, expected[None, None, :])


def test_mixed_coefficient_and_auxiliary_predictors():
    data = pd.DataFrame(
        {"y": [1.0, 2.0, 3.0, 4.0], "x": [0.0, 1.0, 2.0, 3.0], "z": [1.0, 0.0, 3.0, 2.0]}
    )
    formula = bmb.Formula(
        "y ~ a * x",
        "sigma ~ 0 + nl(exp(b)) + z",
        "a ~ nl(b * x) + z",
        nlpars=("a", "b"),
    )
    model = bmb.Model(formula, data, center_predictors=False)
    model.build()
    draws = xr.Dataset(
        {
            name: (("chain", "draw"), [[value]])
            for name, value in {"a_Intercept": 0.5, "a_z": 0.3, "b": 0.2, "sigma_z": 0.1}.items()
        }
    )
    idata = xr.DataTree.from_dict({"posterior": draws})
    new_data = data.iloc[:2].drop(columns="y")
    result = model.predict(idata, data=new_data, inplace=False)
    expected_mu = (0.5 + 0.3 * new_data.z + 0.2 * new_data.x) * new_data.x
    expected_sigma = np.exp(np.exp(0.2) + 0.1 * new_data.z)
    np.testing.assert_allclose(result.predictions.mu, expected_mu.to_numpy()[None, None, :])
    np.testing.assert_allclose(result.predictions.sigma, expected_sigma.to_numpy()[None, None, :])


@pytest.mark.real_sampling
def test_predictor_dependent_parameter_recovers_simulated_values():
    rng = np.random.default_rng(8)
    size = 120
    x = rng.uniform(0, 3, size)
    z = rng.normal(size=size)
    a = 0.7 + 0.4 * z
    y = a + 1.5 * np.exp(-0.8 * x) + rng.normal(0, 0.15, size)
    data = pd.DataFrame({"x": x, "z": z, "y": y})
    priors = exponential_priors()
    priors["b"] = bmb.Prior("Normal", mu=1.5, sigma=0.5)
    priors["k"] = bmb.Prior("LogNormal", mu=np.log(0.8), sigma=0.35)
    priors["sigma"] = bmb.Prior("HalfNormal", sigma=0.5)
    model = bmb.Model(exponential_formula(), data, priors=priors)

    idata = model.fit(
        draws=200,
        tune=200,
        chains=2,
        cores=1,
        random_seed=11,
        inference_method="pymc",
        target_accept=0.9,
    )

    expected = {
        "a_Intercept": 0.7,
        "a_z": 0.4,
        "b": 1.5,
        "k": 0.8,
    }
    for name, value in expected.items():
        assert float(idata.posterior[name].mean()) == pytest.approx(value, abs=0.15)

    predicted = model.predict(idata, kind="response", random_seed=4, inplace=False)
    assert predicted.posterior_predictive["y"].shape == (2, 200, size)


@pytest.mark.usefixtures("mock_pymc_sample")
def test_posterior_predictive_and_new_data():
    data = linear_data()
    model = bmb.Model(exponential_formula(), data, priors=exponential_priors())
    idata = model.fit(draws=5, chains=2)
    assert {"b", "k"} <= set(idata.posterior.data_vars)
    assert {"a", "mu"}.isdisjoint(idata.posterior.data_vars)

    predicted = model.predict(idata, kind="response", inplace=False)
    assert predicted.posterior["mu"].shape == (2, 5, len(data))
    assert predicted.posterior_predictive["y"].shape == (2, 5, len(data))

    new_data = pd.DataFrame({"x": np.linspace(1, 2, 7), "z": np.linspace(-0.5, 0.5, 7)})
    predicted = model.predict(idata, kind="response", data=new_data, inplace=False)
    assert predicted.predictions["mu"].shape == (2, 5, len(new_data))
    assert predicted.predictions["y"].shape == (2, 5, len(new_data))

    with pytest.raises(ValueError, match="missing nonlinear expression column"):
        model.predict(idata, data=new_data.drop(columns="x"), inplace=False)


@pytest.mark.usefixtures("mock_pymc_sample")
def test_include_response_params_only_keeps_likelihood_parameter():
    model = bmb.Model(exponential_formula(), linear_data(), priors=exponential_priors())

    idata = model.fit(draws=5, chains=2, include_response_params=True)

    assert "mu" in idata.posterior
    assert {"b", "k"} <= set(idata.posterior.data_vars)
    assert {"a"}.isdisjoint(idata.posterior.data_vars)


@pytest.mark.usefixtures("mock_pymc_sample")
@pytest.mark.parametrize("sparse_dot", [False, True])
def test_group_specific_parameter_predicts_new_data(monkeypatch, sparse_dot):
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)
    data = linear_data(24)
    data["group"] = np.repeat(["a", "b", "c"], 8)
    formula = exponential_formula(group_specific=True)
    model = bmb.Model(formula, data, priors=exponential_priors(group_specific=True))
    idata = model.fit(draws=5, chains=2)

    assert model.backend.model.named_vars_to_dims["a_1|group"] == ("group_dim",)
    assert idata.posterior["a_1|group"].shape == (2, 5, 3)
    new_data = pd.DataFrame(
        {
            "x": [0.1, 0.2, 0.3],
            "group": ["a", "new", "new"],
        }
    )
    predicted = model.predict(idata, data=new_data, random_seed=123, inplace=False)
    assert predicted.predictions["mu"].shape == (2, 5, 3)


@pytest.mark.usefixtures("mock_pymc_sample")
@pytest.mark.parametrize("sparse_dot", [False, True])
@pytest.mark.parametrize(
    "family, binary", [("cumulative", False), ("cumulative", True), ("osm", False)]
)
def test_ordinal_auxiliary_predictions(monkeypatch, sparse_dot, family, binary):
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)
    data = ordinal_nonlinear_data()
    if binary:
        data = data[data.y != "high"].copy()
        data["y"] = data.y.cat.remove_unused_categories()
    data["group"] = np.resize(["a", "b"], len(data))
    data["category"] = data["group"]
    auxiliaries = ("alpha", "delta") if family == "osm" else ("threshold",)
    formula = bmb.Formula(
        "y ~ x",
        *(f"{name} ~ 1 + category + z + (1|group)" for name in auxiliaries),
    )
    model = bmb.Model(formula, data, family=family)
    model.set_alias({name: {name: f"{name}_value"} for name in auxiliaries})
    idata = model.fit(draws=2, chains=1, random_seed=120)
    for count in (2, 1):
        new_data = data.iloc[:count].copy()
        for groups in (["a"] * count, ["new"] * count):
            new_data["group"] = groups
            result = model.predict(
                idata, data=new_data, kind="response", inplace=False, random_seed=121
            )
            probability = result.predictions["p"]
            assert probability.shape == (1, 2, count, len(data.y.cat.categories))
            assert (probability >= 0).all()
            np.testing.assert_allclose(probability.sum(axis=-1), 1)
            assert np.isfinite(result.predictions["y"]).all()
        log_likelihood = model.compute_log_likelihood(idata, data=data.iloc[:count], inplace=False)
        assert np.isfinite(log_likelihood.log_likelihood["y"]).all()
        population = model.predict(
            idata, data=data.iloc[:count], include_group_specific=False, inplace=False
        )
        np.testing.assert_allclose(population.predictions["p"].sum(axis=-1), 1)


@pytest.mark.usefixtures("mock_pymc_sample")
@pytest.mark.parametrize(
    ("family", "link"),
    [
        ("cumulative", "logit"),
        ("cumulative", "probit"),
        ("sratio", "logit"),
        ("cratio", "logit"),
        ("acat", "logit"),
        ("osm", "logit"),
    ],
)
def test_nonlinear_ordinal_probabilities_and_predictions(family, link):
    data = ordinal_nonlinear_data()
    model = bmb.Model(
        bmb.Formula("y ~ nl(rate*x)", "rate ~ 1", nlpars=("rate",)),
        data,
        family=family,
        link=link,
    )
    rate_value = 0.4
    threshold_value = np.array([-0.8, 0.7])
    alpha_value = np.array([0.2, -0.35])
    delta_value = np.array([0.3, 0.7])
    values = (
        {"rate_Intercept": rate_value, "alpha": alpha_value, "delta": delta_value}
        if family == "osm"
        else {"rate_Intercept": rate_value, "threshold": threshold_value}
    )
    eta = rate_value * data.x.to_numpy()
    expected = ordinal_probabilities(
        family,
        eta,
        threshold_value,
        alpha=alpha_value,
        delta=delta_value,
        link=link,
    )
    idata = model.fit(draws=3, chains=2)
    posterior = idata.posterior.to_dataset().copy(deep=True)
    for name, value in values.items():
        posterior[name] = posterior[name].copy(data=np.broadcast_to(value, posterior[name].shape))
    idata["posterior"] = posterior
    parameter_prediction = model.predict(idata, kind="response_params", inplace=False)
    expected_draws = np.broadcast_to(expected, (2, 3, len(data), 3))
    np.testing.assert_allclose(parameter_prediction.posterior["p"], expected_draws)
    assert list(model.backend.model.coords["y_dim"]) == ["low", "mid", "high"]
    log_likelihood = model.compute_log_likelihood(idata, inplace=False)
    expected_log_likelihood = np.log(expected_draws[:, :, np.arange(len(data)), data.y.cat.codes])
    np.testing.assert_allclose(log_likelihood.log_likelihood["y"], expected_log_likelihood)
    in_sample = model.predict(idata, kind="response", inplace=False, random_seed=114)
    assert in_sample.posterior_predictive["y"].shape == (2, 3, len(data))
    for count in (2, 1):
        new_data = data.iloc[:count]
        params = model.predict(idata, data=new_data[["x"]], kind="response_params", inplace=False)
        prediction = model.predict(
            idata, data=new_data[["x"]], kind="response", inplace=False, random_seed=114
        )
        np.testing.assert_allclose(params.predictions["p"], expected_draws[:, :, :count])
        samples = prediction.predictions["y"]
        assert samples.shape == (2, 3, count)
        assert set(np.unique(samples)).issubset({0, 1, 2})
        out_of_sample_log_likelihood = model.compute_log_likelihood(
            idata, data=new_data, inplace=False
        )
        np.testing.assert_allclose(
            out_of_sample_log_likelihood.log_likelihood["y"], expected_log_likelihood[:, :, :count]
        )

    if family == "cumulative" and link == "logit":
        from bambi.interpret.effects import predictions, slopes

        summary = predictions(model, idata, conditional={"x": [-0.2, 0.3]}).summary
        assert set(summary.y_dim) == {"low", "mid", "high"}
        np.testing.assert_allclose(summary.groupby("x").estimate.sum(), 1)
        slope_summary = slopes(model, idata, wrt={"x": 0.2}).summary
        assert np.isfinite(slope_summary.estimate).all()
        np.testing.assert_allclose(slope_summary.estimate.sum(), 0, atol=1e-8)


@pytest.mark.usefixtures("mock_pymc_sample")
@pytest.mark.parametrize("family", ["cumulative", "sratio", "cratio", "acat"])
def test_nonlinear_ordinal_binary_constant_expression(family):
    data = ordinal_nonlinear_data()
    data = data[data.y != "high"].copy()
    data["y"] = data.y.cat.remove_unused_categories()
    model = bmb.Model(bmb.Formula("y ~ 0 + nl(0.4)"), data, family=family)
    model.build()
    backend = model.backend.model
    values = {"threshold": np.array([0.3])}
    actual = backend.compile_fn(backend["p"], inputs=backend.free_RVs)(values)
    expected = ordinal_probabilities(family, np.full(len(data), 0.4), np.array([0.3]))
    np.testing.assert_allclose(actual, expected)
    idata = model.fit(draws=2, chains=1, random_seed=115)
    for count in (2, 1):
        result = model.predict(
            idata,
            data=pd.DataFrame(index=range(count)),
            kind="response",
            inplace=False,
            random_seed=116,
        )
        assert result.predictions.p.shape == (1, 2, count, 2)
        np.testing.assert_allclose(result.predictions.p.sum(axis=-1), 1)
        assert np.isfinite(result.predictions.p).all()
        assert set(np.unique(result.predictions.y)).issubset({0, 1})


@pytest.mark.usefixtures("mock_pymc_sample")
@pytest.mark.parametrize("sparse_dot", [False, True])
@pytest.mark.parametrize("family", ["cumulative", "osm"])
def test_nonlinear_ordinal_mixed_group_prediction(monkeypatch, sparse_dot, family):
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)
    data = ordinal_nonlinear_data().assign(
        category=pd.Categorical(["a", "b"] * 3), group=["g", "h"] * 3
    )
    formula = bmb.Formula(
        "y ~ 1 + category + nl(rate*x)", "rate ~ 1 + z + (1 | group)", nlpars=("rate",)
    )
    with pytest.warns(UserWarning, match="intercept is omitted"):
        model = bmb.Model(formula, data, family=family, center_predictors=False)
    assert "Intercept" not in model.parameters["p"].terms
    model.set_alias(
        {
            "p": {"p": "probability", "category": "category_effect"},
            "rate": {"Intercept": "rate0", "z": "slope", "1|group": "group_effect"},
        }
    )
    idata = model.fit(draws=3, chains=1, random_seed=117)
    posterior = idata.posterior.to_dataset().copy(deep=True)
    auxiliary = (
        {"alpha": np.array([0.2, -0.35]), "delta": np.array([0.3, 0.7])}
        if family == "osm"
        else {"threshold": np.array([-0.8, 0.7])}
    )
    for name, value in auxiliary.items():
        posterior[name] = posterior[name].copy(data=np.broadcast_to(value, posterior[name].shape))
    idata["posterior"] = posterior
    assert posterior.rate0.dims == ("chain", "draw")
    assert posterior.category_effect.shape == (1, 3, 1)
    assert posterior.group_effect.dims == ("chain", "draw", "group_dim")
    fixed_eta = posterior.rate0.values + 0.2 * posterior.slope.values
    additive_eta = posterior.category_effect.values[..., 0]
    for groups in (["g", "h"], ["g"], ["new", "new"]):
        new_data = pd.DataFrame({"x": 0.3, "z": 0.2, "category": "b", "group": groups})
        result = model.predict(idata, data=new_data, inplace=False, random_seed=118)
        values = result.predictions.probability.values
        assert values.shape == (1, 3, len(groups), 3)
        np.testing.assert_allclose(values.sum(axis=-1), 1)
        assert (values >= 0).all()
        if groups[0] == "new":
            np.testing.assert_allclose(values[:, :, 0], values[:, :, 1])
        else:
            effects = posterior.group_effect.sel(group_dim=groups).values
            eta = additive_eta[..., None] + (fixed_eta[..., None] + effects) * 0.3
            expected = ordinal_probabilities(
                family,
                eta,
                np.array([-0.8, 0.7]),
                alpha=np.array([0.2, -0.35]),
                delta=np.array([0.3, 0.7]),
            )
            np.testing.assert_allclose(values, expected)
        population = model.predict(
            idata, data=new_data, include_group_specific=False, inplace=False
        )
        expected = ordinal_probabilities(
            family,
            additive_eta[..., None] + fixed_eta[..., None] * 0.3,
            np.array([-0.8, 0.7]),
            alpha=np.array([0.2, -0.35]),
            delta=np.array([0.3, 0.7]),
        )
        np.testing.assert_allclose(
            population.predictions.probability, np.broadcast_to(expected, values.shape)
        )


@pytest.mark.usefixtures("mock_pymc_sample")
@pytest.mark.parametrize("column", ["x", "z"])
def test_prediction_rejects_incomplete_inputs(column):
    model = bmb.Model(
        exponential_formula(), linear_data(), priors=exponential_priors(), dropna=True
    )
    idata = model.fit(draws=2, chains=1)
    data = linear_data(3).drop(columns="y")
    data.loc[1, column] = np.nan
    with pytest.raises(ValueError, match="incomplete rows"):
        model.predict(idata, data=data, inplace=False)


@pytest.mark.parametrize("prior", [normal_prior(), 0.5])
def test_marginal_coefficient_prior_and_posterior_output(prior, mock_pymc_sample):
    model = bmb.Model(bmb.Formula("y ~ a * x", nlpars=("a",)), linear_data(), priors={"a": prior})
    model.set_alias({"a": "slope"})
    model.build()
    prior_draws = model.backend.prior_predictive(draws=3, prior_only=True, random_seed=123)
    estimated = isinstance(prior, bmb.Prior)
    assert ("slope" in prior_draws.prior) == estimated
    posterior = model.fit(draws=3, chains=1, random_seed=123)
    assert ("slope" in posterior.posterior) == estimated
    if not estimated:
        np.testing.assert_allclose(prior_draws.constant_data["slope"], prior)
        np.testing.assert_allclose(posterior.constant_data["slope"], prior)


@pytest.mark.usefixtures("mock_pymc_sample")
def test_nonlinear_weighted_prediction_and_log_likelihood():
    model = weighted_nonlinear_model()
    idata = model.fit(draws=3, chains=1, random_seed=106)
    new_data = pd.DataFrame({"x": [0.2, -0.4], "z": [0.5, -1.0]})

    predictions = model.predict(
        idata, data=new_data, kind="response", inplace=False, random_seed=107
    )
    weighted_predictions = model.predict(
        idata, data=new_data.assign(w=[0.25, 4.0]), kind="response", inplace=False, random_seed=107
    )
    np.testing.assert_array_equal(
        predictions.predictions[model.response_term.label],
        weighted_predictions.predictions[model.response_term.label],
    )
    assert predictions.predictions["mu"].shape == (1, 3, 2)
    assert predictions.predictions[model.response_term.label].shape == (1, 3, 2)
    single = model.predict(idata, data=new_data.iloc[:1], kind="response", inplace=False)
    assert single.predictions["mu"].shape == (1, 3, 1)

    observed = new_data.assign(y=[0.1, -0.3], w=[0.25, 4.0])
    likelihood = model.compute_log_likelihood(idata, data=observed, inplace=False)
    assert likelihood.log_likelihood[model.response_term.label].shape == (1, 3, 2)
    pointwise = likelihood.log_likelihood[model.response_term.label].values.copy()
    assert np.isfinite(pointwise).all()

    unit_weights = model.compute_log_likelihood(
        idata, data=observed.drop(columns="w"), inplace=False
    )
    np.testing.assert_allclose(
        pointwise / unit_weights.log_likelihood[model.response_term.label].values,
        np.broadcast_to(observed.w.to_numpy(), pointwise.shape),
    )
    np.testing.assert_array_equal(
        model.backend.model["w_data"].get_value(), weighted_nonlinear_data().w.to_numpy()
    )


@pytest.mark.usefixtures("mock_pymc_sample")
@pytest.mark.parametrize("training_status", ["left", "right"])
def test_nonlinear_censored_prediction_and_new_status_log_likelihood(training_status):
    data = censored_nonlinear_data(("none", training_status, "none", training_status))
    model = censored_nonlinear_model(data)
    model.set_alias({"y": "outcome"})
    idata = model.fit(draws=3, chains=1, random_seed=107)
    in_sample = model.predict(idata, kind="response", inplace=False)
    assert in_sample.posterior_predictive[model.response_term.label].shape == (1, 3, 4)
    assert in_sample.posterior["mu"].shape == (1, 3, 4)

    new_data = pd.DataFrame({"x": [0.2, -0.4], "z": [0.5, -1.0]})
    predictions = model.predict(idata, data=new_data, kind="response", inplace=False)
    assert predictions.predictions["mu"].shape == (1, 3, 2)
    assert predictions.predictions[model.response_term.label].shape == (1, 3, 2)
    single = model.predict(idata, data=new_data.iloc[:1], kind="response", inplace=False)
    assert single.predictions[model.response_term.label].shape == (1, 3, 1)
    assert single.predictions["mu"].shape == (1, 3, 1)

    conditional_data = new_data.assign(y=[0.2, -0.3], status=["left", "right"])
    with pytest.raises(ValueError, match="Conditional censored-response predictions require"):
        model.predict(idata, data=new_data, kind="response_conditional", inplace=False)
    conditional = model.predict(
        idata, data=conditional_data, kind="response_conditional", inplace=False
    )
    draws = conditional.predictions[model.response_term.label].to_numpy()
    assert (draws[..., 0] <= conditional_data.y.iloc[0]).all()
    assert (draws[..., 1] >= conditional_data.y.iloc[1]).all()
    conditional_single = model.predict(
        idata, data=conditional_data.iloc[:1], kind="response_conditional", inplace=False
    )
    conditional_single_draws = conditional_single.predictions[model.response_term.label].to_numpy()
    assert conditional_single_draws.shape == (1, 3, 1)
    assert (conditional_single_draws[..., 0] <= conditional_data.y.iloc[0]).all()
    np.testing.assert_array_equal(
        model.backend.model["status_data"].get_value(), model.response_term.data[:, 1]
    )

    from scipy.stats import norm

    observed = pd.DataFrame(
        {
            "x": [0.2, -0.4, 0.7],
            "z": [0.5, -1.0, 0.2],
            "y": [0.2, -0.3, 0.8],
            "status": ["left", "right", "none"],
        }
    )
    likelihood = model.compute_log_likelihood(idata, data=observed, inplace=False)
    actual = likelihood.log_likelihood[model.response_term.label].to_numpy()
    likelihood_prediction = model.predict(
        idata, data=observed.drop(columns=["y", "status"]), kind="response", inplace=False
    )
    posterior = idata.posterior
    mu = (
        posterior["a_Intercept"].to_numpy()[..., None]
        + posterior["a_z"].to_numpy()[..., None] * observed.z.to_numpy()
        + posterior["rate"].to_numpy()[..., None] * observed.x.to_numpy()
    )
    np.testing.assert_allclose(likelihood_prediction.predictions["mu"], mu)
    sigma = idata.posterior["sigma"].to_numpy()[..., None]
    expected = np.where(
        observed.status.to_numpy() == "left",
        norm.logcdf(observed.y.to_numpy(), loc=mu, scale=sigma),
        np.where(
            observed.status.to_numpy() == "right",
            norm.logsf(observed.y.to_numpy(), loc=mu, scale=sigma),
            norm.logpdf(observed.y.to_numpy(), loc=mu, scale=sigma),
        ),
    )
    np.testing.assert_allclose(actual, expected)
    for variable in ("y", "status"):
        with pytest.raises(ValueError, match="Censored response log-likelihood requires variables"):
            model.compute_log_likelihood(idata, data=observed.drop(columns=variable), inplace=False)


@pytest.mark.usefixtures("mock_pymc_sample")
@pytest.mark.parametrize(
    ("response", "constrained", "bounds_from_data"),
    [
        ("truncated(y, lower, upper)", False, True),
        ("truncated(y, -1, 2)", False, False),
        ("constrained(y, -1, 2)", True, False),
    ],
)
def test_nonlinear_truncated_prediction_and_new_data_log_likelihood(
    response, constrained, bounds_from_data
):
    model = truncated_nonlinear_model(truncated_nonlinear_data(), response)
    model.set_alias({"y": "outcome"})
    idata = model.fit(draws=3, chains=1, random_seed=108)
    original_model = model.backend.model
    original_data = {
        name: model.backend.model[name].get_value().copy()
        for name in ("y_data", "lower_data", "upper_data")
        if name in model.backend.model.named_vars
    }
    new_data = pd.DataFrame({"x": [0.2, -0.4], "z": [0.5, -1.0]})
    in_sample = model.predict(idata, kind="response", inplace=False)
    assert in_sample.posterior["mu"].shape == (1, 3, 4)
    assert in_sample.posterior_predictive[model.response_term.label].shape == (1, 3, 4)
    params = model.predict(idata, data=new_data, kind="response_params", inplace=False)
    assert params.predictions["mu"].shape == (1, 3, 2)
    if bounds_from_data:
        assert "lower_data" not in params.predictions_constant_data
        assert "upper_data" not in params.predictions_constant_data
    single_params = model.predict(
        idata, data=new_data.iloc[:1], kind="response_params", inplace=False
    )
    assert single_params.predictions["mu"].shape == (1, 3, 1)
    predictions = model.predict(idata, data=new_data, kind="response", inplace=False)
    samples = predictions.predictions[model.response_term.label]
    assert samples.shape == (1, 3, 2)
    single = model.predict(idata, data=new_data.iloc[:1], kind="response", inplace=False)
    assert single.predictions[model.response_term.label].shape == (1, 3, 1)

    bounds_data = new_data.assign(y=[0.1, 0.8])
    lower, upper = -1.0, 2.0
    if bounds_from_data:
        bounds_data = bounds_data.assign(lower=[-0.8, 0.3], upper=[0.8, 1.6])
        lower, upper = bounds_data.lower.to_numpy(), bounds_data.upper.to_numpy()
    if constrained:
        assert (samples > lower).all() and (samples < upper).all()
    else:
        conditional = model.predict(
            idata, data=bounds_data, kind="response_conditional", inplace=False
        )
        conditional_samples = conditional.predictions[model.response_term.label]
        assert (conditional_samples > lower).all()
        assert (conditional_samples < upper).all()
        if bounds_from_data:
            conditional_single = model.predict(
                idata, data=bounds_data.iloc[:1], kind="response_conditional", inplace=False
            )
            assert conditional_single.predictions[model.response_term.label].shape == (1, 3, 1)
            with pytest.raises(
                ValueError, match="Use kind='response' for unconditional predictions"
            ):
                model.predict(
                    idata,
                    data=bounds_data.drop(columns="upper"),
                    kind="response_conditional",
                    inplace=False,
                )

    likelihood = model.compute_log_likelihood(idata, data=bounds_data, inplace=False)
    actual = likelihood.log_likelihood[model.response_term.label].to_numpy()
    posterior = idata.posterior
    mu = (
        posterior["a_Intercept"].to_numpy()[..., None]
        + posterior["a_z"].to_numpy()[..., None] * bounds_data.z.to_numpy()
        + posterior["rate"].to_numpy()[..., None] * bounds_data.x.to_numpy()
    )
    np.testing.assert_allclose(predictions.predictions["mu"], mu)
    sigma = idata.posterior["sigma"].to_numpy()[..., None]
    from scipy.stats import truncnorm

    expected = truncnorm.logpdf(
        bounds_data.y.to_numpy(),
        (np.asarray(lower) - mu) / sigma,
        (np.asarray(upper) - mu) / sigma,
        loc=mu,
        scale=sigma,
    )
    np.testing.assert_allclose(actual, expected, atol=5e-7)
    if bounds_from_data:
        with pytest.raises(
            ValueError, match="Truncated response log-likelihood requires bound variables"
        ):
            model.compute_log_likelihood(
                idata, data=bounds_data.drop(columns="upper"), inplace=False
            )

    assert model.backend.model is original_model
    for name, values in original_data.items():
        np.testing.assert_array_equal(model.backend.model[name].get_value(), values)


@pytest.mark.usefixtures("mock_pymc_sample")
@pytest.mark.parametrize(
    ("family", "expression"),
    [
        ("categorical", "z + nl(0.7)"),
        ("multinomial", "shared * x"),
        ("dirichlet_multinomial", "rate * x + shared"),
    ],
)
def test_nonlinear_vector_prediction(family, expression):
    from scipy.special import softmax

    data = vector_parent_data()
    response = "y" if family == "categorical" else "counts(c1, c2, c3, n=n)"
    names = tuple(name for name in ("shared", "rate") if name in expression)
    additionals = ("rate ~ 1 + z",) if "rate" in names else ()
    model = bmb.Model(
        bmb.Formula(f"{response} ~ {expression}", *additionals, nlpars=names), data, family=family
    )
    model.set_alias({model.family.likelihood.parent: {model.family.likelihood.parent: "parameter"}})
    idata = model.fit(draws=3, chains=1, random_seed=101)
    posterior = idata.posterior
    for count in (len(data), 2, 1):
        observed = data.iloc[:count]
        new_data = None if count == len(data) else observed.copy()
        result = model.predict(
            idata, data=new_data, kind="response", inplace=False, random_seed=102
        )
        x = observed.x.to_numpy()[None, None, :, None]
        centered_z = (observed.z.to_numpy() - data.z.mean())[None, None, :, None]
        if family == "categorical":
            eta = posterior.Intercept_centered.values[:, :, None, :]
            eta = eta + posterior.z.values[:, :, None, :] * centered_z + 0.7
        elif family == "multinomial":
            eta = np.broadcast_to(posterior.shared.values[:, :, None, None] * x, (1, 3, count, 2))
        else:
            rate = posterior.rate_Intercept_centered.values[:, :, None, None]
            rate = rate + posterior.rate_z.values[:, :, None, None] * centered_z
            eta = rate * x + posterior.shared.values[:, :, None, None]
        if family == "dirichlet_multinomial":
            expected = np.broadcast_to(np.exp(eta), (1, 3, count, 3))
        else:
            reference = np.zeros_like(eta[..., :1])
            expected = softmax(np.concatenate([reference, eta], axis=-1), axis=-1)
        group = result.posterior if new_data is None else result.predictions
        np.testing.assert_allclose(group["parameter"], expected)
        sampled = result.posterior_predictive if new_data is None else result.predictions
        draws = sampled[model.response_term.label].values
        if family == "categorical":
            assert draws.shape == (1, 3, count)
            assert np.isin(draws, [0, 1, 2]).all()
            expected_loglik = np.log(expected[:, :, np.arange(count), observed.y.cat.codes])
        else:
            np.testing.assert_array_equal(draws.sum(axis=-1), np.full((1, 3, count), 4))
            observed_counts = observed[["c1", "c2", "c3"]].to_numpy()
            if family == "multinomial":
                expected_loglik = stats.multinomial.logpmf(
                    observed_counts, n=observed.n, p=expected
                )
            else:
                expected_loglik = stats.dirichlet_multinomial.logpmf(
                    observed_counts, alpha=expected, n=observed.n
                )
        likelihood = model.compute_log_likelihood(idata, data=new_data, inplace=False)
        np.testing.assert_allclose(
            likelihood.log_likelihood[model.response_term.label], expected_loglik
        )


@pytest.mark.usefixtures("mock_pymc_sample")
@pytest.mark.parametrize("sparse_dot", [False, True])
@pytest.mark.parametrize("family", ["categorical", "dirichlet_multinomial"])
def test_nonlinear_vector_group_prediction(monkeypatch, sparse_dot, family):
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)
    data = vector_parent_data()
    response = "y" if family == "categorical" else "counts(c1, c2, c3, n=n)"
    parent = "a" if family == "dirichlet_multinomial" else "p"
    model = bmb.Model(
        bmb.Formula(f"{response} ~ rate * x", "rate ~ 0 + z + (1 | group)", nlpars=("rate",)),
        data,
        family=family,
        center_predictors=False,
    )
    model.set_alias({"rate": {"rate": "r", "1|group": "group_effect", "z": "slope"}})
    idata = model.fit(draws=3, chains=1, random_seed=103)
    assert idata.posterior["group_effect"].dims == ("chain", "draw", "group_dim")
    for groups in (["g", "h"], ["g"], ["new", "new"]):
        new_data = pd.DataFrame(
            {"x": [0.3] * len(groups), "z": [0.2] * len(groups), "group": groups, "n": 4}
        )
        result = model.predict(idata, data=new_data, inplace=False, random_seed=104)
        values = result.predictions[parent].values
        assert values.shape == (1, 3, len(groups), 3)
        if parent == "p":
            np.testing.assert_allclose(values.sum(axis=-1), 1)
        if groups[0] == "new":
            np.testing.assert_allclose(values[:, :, 0], values[:, :, 1])
        else:
            effects = idata.posterior.group_effect.sel(group_dim=groups).values
            slope = idata.posterior.slope.values[:, :, None]
            eta = (effects + 0.2 * slope) * 0.3
            size = 2 if parent == "p" else 3
            eta = np.broadcast_to(eta[..., None], (*eta.shape, size))
            weights = np.exp(np.concatenate([np.zeros((*eta.shape[:-1], 1)), eta], axis=-1))
            expected = weights / weights.sum(axis=-1, keepdims=True)
            if parent == "a":
                expected = np.exp(eta)
            np.testing.assert_allclose(values, expected)
        population = model.predict(
            idata, data=new_data, include_group_specific=False, inplace=False
        )
        eta = idata.posterior.slope.values[:, :, None, None] * 0.2 * 0.3
        size = 2 if parent == "p" else 3
        eta = np.broadcast_to(eta, (*eta.shape[:-1], size))
        weights = np.exp(np.concatenate([np.zeros((*eta.shape[:-1], 1)), eta], axis=-1))
        expected = weights / weights.sum(axis=-1, keepdims=True)
        if parent == "a":
            expected = np.exp(eta)
        np.testing.assert_allclose(
            population.predictions[parent], np.broadcast_to(expected, values.shape)
        )


@pytest.mark.usefixtures("mock_pymc_sample")
@pytest.mark.parametrize("categories", [2, 3])
def test_nonlinear_vector_dependencies_and_offsets(categories):
    data = vector_parent_data()
    if categories == 2:
        data = data[data.y != "last"].copy()
        data["y"] = data.y.cat.remove_unused_categories()
    formula = bmb.Formula(
        "y ~ offset(x) + nl(curve)",
        "curve ~ rate * x + shared",
        "rate ~ 0 + z",
        nlpars=("curve", "rate", "shared"),
    )
    model = bmb.Model(formula, data, family="categorical", center_predictors=False)
    idata = model.fit(draws=3, chains=1, random_seed=106)
    for count in (len(data), 1):
        new_data = data.iloc[:count]
        result = model.predict(idata, data=new_data, inplace=False)
        eta = (
            idata.posterior.rate_z.values[:, :, None, None]
            * new_data.z.to_numpy()[None, None, :, None]
            * new_data.x.to_numpy()[None, None, :, None]
            + idata.posterior.shared.values[:, :, None, None]
            + idata.posterior.Intercept.values[:, :, None, :]
            + new_data.x.to_numpy()[None, None, :, None]
        )
        weights = np.exp(np.concatenate([np.zeros((*eta.shape[:-1], 1)), eta], axis=-1))
        np.testing.assert_allclose(
            result.predictions.p, weights / weights.sum(axis=-1, keepdims=True)
        )


@pytest.mark.usefixtures("mock_pymc_sample")
def test_nonlinear_competing_risks_predictions_and_log_likelihood():
    from bambi.interpret.effects import predictions

    data = competing_risks_nonlinear_data()
    formula = bmb.Formula(
        "risks(time, status, cause) ~ 0 + nl(rate*x) + z",
        "rate ~ 1 + z",
        nlpars=("rate",),
    )
    prior = bmb.Prior("Normal", mu=0, sigma=2)
    model = bmb.Model(
        formula,
        data,
        family="exponential",
        priors={"rate": {"Intercept": prior, "z": prior}, "z": prior},
        center_predictors=False,
    )
    model.set_alias({"mu": {"mu": "event_rate"}})
    model.build()
    assert model.backend.model.named_vars_to_dims["rate"] == ("__obs__",)
    assert model.backend.model.named_vars_to_dims["event_rate"] == ("__obs__", "cause_dim")

    original_data = {
        name: model.backend.model[name].get_value().copy()
        for name in ("time_data", "status_data", "cause_data")
    }
    idata = model.fit(draws=3, chains=2)
    coefficient_values = {
        "rate_Intercept": 0.25,
        "rate_z": 0.1,
        "z": np.array([0.3, -0.2]),
    }
    posterior = idata.posterior.to_dataset().copy(deep=True)
    for name, value in coefficient_values.items():
        posterior[name] = posterior[name].copy(data=np.broadcast_to(value, posterior[name].shape))
    idata["posterior"] = posterior

    x = data.x.to_numpy()[:, None]
    z = data.z.to_numpy()[:, None]
    mu = np.exp(
        (coefficient_values["rate_Intercept"] + coefficient_values["rate_z"] * z) * x
        + coefficient_values["z"] * z
    )
    parameter_prediction = model.predict(idata, kind="response_params", inplace=False)
    expected_mu = np.broadcast_to(mu, (2, 3, *mu.shape))
    np.testing.assert_allclose(parameter_prediction.posterior["event_rate"], expected_mu)
    training_loglik = model.compute_log_likelihood(idata, inplace=False)
    expected_loglik = exponential_competing_risks_loglik(mu, data)
    np.testing.assert_allclose(
        training_loglik.log_likelihood["time"],
        np.broadcast_to(expected_loglik, (2, 3, len(data))),
    )

    for new_data in (
        data.iloc[[0]].assign(time=[1.25], status=["right"], cause=["none"]),
        data.iloc[[0, 1]].assign(status=["right", "event"], cause=["none", "cause_b"]),
    ):
        parameters = model.predict(
            idata, data=new_data[["x", "z"]], kind="response_params", inplace=False
        )
        predicted_mu = parameters.predictions["event_rate"].values[0, 0]
        new_x = new_data.x.to_numpy()[:, None]
        new_z = new_data.z.to_numpy()[:, None]
        eta = (
            coefficient_values["rate_Intercept"] + coefficient_values["rate_z"] * new_z
        ) * new_x + coefficient_values["z"] * new_z
        np.testing.assert_allclose(predicted_mu, np.exp(eta))
        likelihood = model.compute_log_likelihood(idata, data=new_data, inplace=False)
        expected = exponential_competing_risks_loglik(predicted_mu, new_data)
        np.testing.assert_allclose(
            likelihood.log_likelihood["time"], np.broadcast_to(expected, (2, 3, len(new_data)))
        )
        draws = model.predict(
            idata,
            data=new_data[["x", "z"]],
            kind="response",
            inplace=False,
            random_seed=21,
        ).predictions["time"]
        assert draws.shape == (2, 3, len(new_data))

    conditional = model.predict(
        idata, data=data, kind="response_conditional", inplace=False, random_seed=22
    ).predictions["time"]
    right_censored = data.status.to_numpy() == "right"
    assert (conditional.values[..., right_censored] >= data.time.to_numpy()[right_censored]).all()
    single = model.predict(
        idata,
        data=data.iloc[[1]],
        kind="response_conditional",
        inplace=False,
        random_seed=23,
    ).predictions["time"]
    assert single.shape == (2, 3, 1)
    assert (single.values >= data.time.iloc[[1]].to_numpy()).all()

    summary = predictions(model, idata, conditional={"x": [0.2], "z": [0.1]}).summary
    assert set(summary.cause_dim) == {"cause_a", "cause_b"}
    for name, values in original_data.items():
        np.testing.assert_array_equal(model.backend.model[name].get_value(), values)


@pytest.mark.usefixtures("mock_pymc_sample")
def test_nonlinear_competing_risks_marginal_cause_parameter_dependency():
    data = competing_risks_nonlinear_data()
    formula = bmb.Formula(
        "risks(time, status, cause) ~ 0 + nl(rate*x + alpha)",
        "rate ~ 1 + z",
        nlpars=("rate",),
    )
    model = bmb.Model(formula, data, family="weibull_ph", center_predictors=False)
    model.build()
    assert model.backend.model.named_vars_to_dims["alpha"] == ("cause_dim",)

    idata = model.fit(draws=3, chains=2)
    posterior = idata.posterior.to_dataset().copy(deep=True)
    values = {
        "alpha": np.array([0.5, 1.2]),
        "rate_Intercept": 0.1,
        "rate_z": 0.05,
    }
    for name, value in values.items():
        posterior[name] = posterior[name].copy(data=np.broadcast_to(value, posterior[name].shape))
    idata["posterior"] = posterior

    params = model.predict(idata, kind="response_params", inplace=False)
    x = data.x.to_numpy()[:, None]
    z = data.z.to_numpy()[:, None]
    eta = (values["rate_Intercept"] + values["rate_z"] * z) * x + values["alpha"]
    expected_lam = np.exp(eta)
    np.testing.assert_allclose(
        params.posterior["lam"], np.broadcast_to(expected_lam, (2, 3, *expected_lam.shape))
    )


@pytest.mark.usefixtures("mock_pymc_sample")
@pytest.mark.parametrize("sparse_dot", [False, True])
def test_nonlinear_competing_risks_group_prediction(monkeypatch, sparse_dot):
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)
    data = competing_risks_nonlinear_data().assign(group=["g", "h"] * 4)
    model = bmb.Model(
        bmb.Formula(
            "risks(time, status, cause) ~ rate*x", "rate ~ 0 + z + (1 | group)", nlpars=("rate",)
        ),
        data,
        family="exponential",
        center_predictors=False,
    )
    model.set_alias(
        {
            "mu": {"mu": "event_scale"},
            "rate": {"rate": "r", "z": "slope", "1|group": "group_effect"},
        }
    )
    idata = model.fit(draws=3, chains=1, random_seed=126)
    assert idata.posterior.group_effect.dims == ("chain", "draw", "group_dim")
    fixed_eta = 0.2 * idata.posterior.slope.values * 0.3
    for groups in (["g", "h"], ["g"], ["new", "new"]):
        new_data = pd.DataFrame({"x": 0.3, "z": 0.2, "group": groups})
        result = model.predict(idata, data=new_data, inplace=False, random_seed=127)
        values = result.predictions.event_scale.values
        assert values.shape == (1, 3, len(groups), 2)
        assert np.isfinite(values).all() and (values > 0).all()
        if groups[0] == "new":
            np.testing.assert_allclose(values[:, :, 0], values[:, :, 1])
        else:
            effects = idata.posterior.group_effect.sel(group_dim=groups).values
            expected = np.exp(fixed_eta[:, :, None] + effects * 0.3)
            np.testing.assert_allclose(values, np.broadcast_to(expected[..., None], values.shape))
        population = model.predict(
            idata, data=new_data, include_group_specific=False, inplace=False
        )
        expected = np.exp(fixed_eta[:, :, None, None])
        np.testing.assert_allclose(
            population.predictions.event_scale, np.broadcast_to(expected, values.shape)
        )


@pytest.mark.usefixtures("mock_pymc_sample")
def test_nonlinear_numeric_vector_response_fixed_values_and_predictions():
    from scipy.stats import multivariate_normal

    data = vector_normal_data()
    formula = bmb.Formula(
        "join(y1, y2) ~ 0 + nl(rate*x) + z",
        "rate ~ 1 + z",
        nlpars=("rate",),
    )
    prior = bmb.Prior("Normal", mu=0, sigma=2)
    model = bmb.Model(
        formula,
        data,
        family=vector_normal_family(),
        priors={"rate": {"Intercept": prior, "z": prior}, "z": prior},
        extra_namespace={"join": join_vector_response},
        center_predictors=False,
    )
    model.set_alias({"mu": {"mu": "mean"}, "y1": "outcome"})
    model.build()
    backend = model.backend.model
    response_name = model.response_term.label
    event_dim = f"{model.response_term.name}_dim"
    assert response_name == "outcome"
    assert backend.named_vars_to_dims["mean"] == ("__obs__", event_dim)
    assert backend.named_vars_to_dims["rate"] == ("__obs__",)
    np.testing.assert_array_equal(backend.coords[event_dim], [0, 1])

    coefficients = {
        "rate_Intercept": 0.3,
        "rate_z": 0.1,
        "z": np.array([-0.15, 0.2]),
    }
    z = data.z.to_numpy()[:, None]
    x = data.x.to_numpy()[:, None]
    expected_mu = (coefficients["rate_Intercept"] + coefficients["rate_z"] * z) * x
    expected_mu = expected_mu + coefficients["z"] * z
    actual_mu = backend.compile_fn(backend["mean"], inputs=backend.free_RVs)(coefficients)
    np.testing.assert_allclose(actual_mu, expected_mu)

    idata = model.fit(draws=3, chains=2, random_seed=129)
    posterior = idata.posterior.to_dataset().copy(deep=True)
    for name, value in coefficients.items():
        posterior[name] = posterior[name].copy(data=np.broadcast_to(value, posterior[name].shape))
    idata["posterior"] = posterior
    original_response = model.response_term.data.copy()
    params = model.predict(idata, kind="response_params", inplace=False)
    np.testing.assert_allclose(
        params.posterior["mean"], np.broadcast_to(expected_mu, (2, 3, *expected_mu.shape))
    )
    prediction = model.predict(params, kind="response", inplace=False, random_seed=130)
    draws = prediction.posterior_predictive[response_name]
    assert draws.shape == (2, 3, len(data), 2)
    likelihood = model.compute_log_likelihood(params, inplace=False)
    expected_logp = np.array(
        [
            multivariate_normal.logpdf(row, mean=mu, cov=VECTOR_NORMAL_COV)
            for row, mu in zip(data[["y1", "y2"]].to_numpy(), expected_mu)
        ]
    )
    np.testing.assert_allclose(
        likelihood.log_likelihood[response_name], np.broadcast_to(expected_logp, (2, 3, len(data)))
    )

    for count in (2, 1):
        new_data = data.iloc[:count]
        predicted = model.predict(
            params,
            data=new_data[["x", "z"]],
            kind="response_params",
            inplace=False,
        )
        new_mu = expected_mu[:count]
        np.testing.assert_allclose(
            predicted.predictions["mean"], np.broadcast_to(new_mu, (2, 3, count, 2))
        )
        response_draws = model.predict(
            params,
            data=new_data[["x", "z"]],
            kind="response",
            inplace=False,
            random_seed=131,
        )
        assert response_draws.predictions[response_name].shape == (2, 3, count, 2)
        new_likelihood = model.compute_log_likelihood(params, data=new_data, inplace=False)
        np.testing.assert_allclose(
            new_likelihood.log_likelihood[response_name],
            np.broadcast_to(expected_logp[:count], (2, 3, count)),
        )
    np.testing.assert_array_equal(model.response_term.data, original_response)
    from bambi.interpret.effects import predictions

    summary = predictions(model, params, conditional={"x": [-0.2, 0.3], "z": [0.1]}).summary
    actual = summary.pivot(index="x", columns=event_dim, values="estimate")
    rate = coefficients["rate_Intercept"] + 0.1 * coefficients["rate_z"]
    expected = rate * np.array([[-0.2], [0.3]]) + 0.1 * coefficients["z"]
    np.testing.assert_allclose(actual[[0, 1]], expected)


@pytest.mark.usefixtures("mock_pymc_sample")
@pytest.mark.parametrize("sparse_dot", [False, True])
def test_nonlinear_numeric_vector_response_group_prediction(monkeypatch, sparse_dot):
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)
    data = vector_normal_data().assign(group=["g", "h"] * 3)
    model = bmb.Model(
        bmb.Formula("join(y1, y2) ~ rate*x", "rate ~ 0 + z + (1 | group)", nlpars=("rate",)),
        data,
        family=vector_normal_family(),
        extra_namespace={"join": join_vector_response},
        center_predictors=False,
    )
    model.set_alias(
        {
            "mu": {"mu": "mean"},
            "rate": {"rate": "r", "z": "slope", "1|group": "group_effect"},
            "y1": "outcome",
        }
    )
    idata = model.fit(draws=3, chains=1, random_seed=134)
    assert idata.posterior.group_effect.dims == ("chain", "draw", "group_dim")
    fixed_mean = 0.2 * idata.posterior.slope.values * 0.3
    for groups in (["g", "h"], ["g"], ["new", "new"]):
        new_data = pd.DataFrame({"x": 0.3, "z": 0.2, "group": groups})
        result = model.predict(
            idata, data=new_data, kind="response", inplace=False, random_seed=135
        )
        values = result.predictions["mean"].values
        assert values.shape == (1, 3, len(groups), 2)
        assert result.predictions.outcome.shape == values.shape
        if groups[0] == "new":
            np.testing.assert_allclose(values[:, :, 0], values[:, :, 1])
        else:
            effects = idata.posterior.group_effect.sel(group_dim=groups).values
            expected = fixed_mean[:, :, None] + effects * 0.3
            np.testing.assert_allclose(values, np.broadcast_to(expected[..., None], values.shape))
        population = model.predict(
            idata, data=new_data, include_group_specific=False, inplace=False
        )
        np.testing.assert_allclose(
            population.predictions["mean"],
            np.broadcast_to(fixed_mean[:, :, None, None], values.shape),
        )


@pytest.mark.usefixtures("mock_pymc_sample")
def test_conditional_coefficient_uses_scalar_auxiliary_dimension():
    from scipy.stats import multivariate_t

    family = vector_student_t_family()
    data = vector_normal_data()
    formula = bmb.Formula(
        "join(y1, y2) ~ 0 + nl(0.7)",
        "nu ~ 0 + nl(log(2 + exp(rate*x)))",
        "rate ~ 1 + z",
        nlpars=("rate",),
    )
    prior = bmb.Prior("Normal", mu=0, sigma=1)
    model = bmb.Model(
        formula,
        data,
        family=family,
        priors={"rate": {"Intercept": prior, "z": prior}},
        extra_namespace={"join": join_vector_response},
        center_predictors=False,
    )
    model.set_alias(
        {
            "mu": {"mu": "mean"},
            "nu": {"nu": "df"},
            "rate": {"Intercept": "rate0", "z": "rate_z"},
        }
    )
    model.build()
    backend = model.backend.model
    assert backend.named_vars_to_dims["rate"] == ("__obs__",)

    point = {"rate0": 0.3, "rate_z": -0.2}
    rate = point["rate0"] + point["rate_z"] * data.z.to_numpy()
    expected_nu = 2 + np.exp(rate * data.x.to_numpy())
    expected_mu = np.full((len(data), 2), 0.7)
    actual_nu, actual_mu = backend.compile_fn(
        [backend["df"], backend["mean"]], inputs=backend.free_RVs
    )(point)
    np.testing.assert_allclose(actual_nu, expected_nu)
    np.testing.assert_allclose(actual_mu, expected_mu)

    with pm.Model() as direct:
        rate0 = pm.Normal("rate0", 0, 1)
        rate_z = pm.Normal("rate_z", 0, 1)
        nu = 2 + pt.exp((rate0 + rate_z * data.z.to_numpy()) * data.x.to_numpy())
        mu = np.full((len(data), 2), 0.7)
        pm.MvStudentT(
            "observed",
            nu=nu,
            mu=mu,
            scale=VECTOR_NORMAL_COV,
            observed=data[["y1", "y2"]].to_numpy(),
        )
    direct_point = {"rate0": point["rate0"], "rate_z": point["rate_z"]}
    actual_logp = backend.compile_logp()(point)
    expected_logp = direct.compile_logp()(direct_point)
    assert np.isfinite(actual_logp) and np.isfinite(expected_logp)
    np.testing.assert_allclose(actual_logp, expected_logp)

    idata = model.fit(draws=3, chains=2, random_seed=221)
    posterior = idata.posterior.to_dataset().copy(deep=True)
    for name, value in point.items():
        posterior[name] = posterior[name].copy(data=np.full(posterior[name].shape, value))
    idata["posterior"] = posterior
    params = model.predict(idata, kind="response_params", inplace=False)
    np.testing.assert_allclose(
        params.posterior["df"], np.broadcast_to(expected_nu, (2, 3, len(data)))
    )
    np.testing.assert_allclose(
        params.posterior["mean"], np.broadcast_to(expected_mu, (2, 3, len(data), 2))
    )
    response_name = model.response_term.label
    prediction = model.predict(params, kind="response", inplace=False, random_seed=222)
    assert prediction.posterior_predictive[response_name].shape == (2, 3, len(data), 2)

    for count in (2, 1):
        new_data = data.iloc[:count]
        predicted = model.predict(
            params, data=new_data[["x", "z"]], kind="response_params", inplace=False
        )
        new_nu = expected_nu[:count]
        assert predicted.predictions["df"].shape == (2, 3, count)
        np.testing.assert_allclose(predicted.predictions["mean"], np.full((2, 3, count, 2), 0.7))
        np.testing.assert_allclose(
            predicted.predictions["df"], np.broadcast_to(new_nu, (2, 3, count))
        )
        response_prediction = model.predict(
            params,
            data=new_data[["x", "z"]],
            kind="response",
            inplace=False,
            random_seed=223,
        )
        assert response_prediction.predictions[response_name].shape == (2, 3, count, 2)
        log_likelihood = model.compute_log_likelihood(params, data=new_data, inplace=False)
        expected_logp = np.array(
            [
                multivariate_t.logpdf(
                    row, loc=np.full(2, 0.7), shape=VECTOR_NORMAL_COV, df=nu_value
                )
                for row, nu_value in zip(new_data[["y1", "y2"]].to_numpy(), new_nu)
            ]
        )
        np.testing.assert_allclose(
            log_likelihood.log_likelihood[response_name],
            np.broadcast_to(expected_logp, (2, 3, count)),
        )


@pytest.mark.usefixtures("mock_pymc_sample")
@pytest.mark.parametrize("sparse_dot", [False, True])
def test_scalar_auxiliary_mixed_coefficient_group_prediction(monkeypatch, sparse_dot):
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)
    data = vector_normal_data().assign(group=["g", "h"] * 3)
    model = bmb.Model(
        bmb.Formula(
            "join(y1, y2) ~ 0 + nl(0.7)",
            "nu ~ 0 + nl(log(2 + exp(k*x)))",
            "k ~ 0 + z + nl(j*x) + (1 | group)",
            "j ~ 0 + x",
            nlpars=("k", "j"),
        ),
        data,
        family=vector_student_t_family(),
        extra_namespace={"join": join_vector_response},
        center_predictors=False,
    )
    idata = model.fit(draws=3, chains=1, random_seed=224)
    assert idata.posterior["k_1|group"].dims == ("chain", "draw", "group_dim")
    fixed_k = 0.2 * idata.posterior.k_z.values + 0.09 * idata.posterior.j_x.values
    for groups in (["g", "h"], ["g"], ["new", "new"]):
        new_data = pd.DataFrame({"x": 0.3, "z": 0.2, "group": groups})
        result = model.predict(idata, data=new_data, inplace=False, random_seed=225)
        nu = result.predictions.nu.values
        assert nu.shape == (1, 3, len(groups))
        if groups[0] == "new":
            np.testing.assert_allclose(nu[:, :, 0], nu[:, :, 1])
        else:
            effects = idata.posterior["k_1|group"].sel(group_dim=groups).values
            expected = 2 + np.exp((fixed_k[..., None] + effects) * 0.3)
            np.testing.assert_allclose(nu, expected)
        population = model.predict(
            idata, data=new_data, include_group_specific=False, inplace=False
        )
        expected = 2 + np.exp(fixed_k[..., None] * 0.3)
        np.testing.assert_allclose(population.predictions.nu, np.broadcast_to(expected, nu.shape))


@pytest.fixture(name="golf_model")
def make_golf_model():
    data = pd.DataFrame(
        {
            "distance": [2.0, 3.0, 4.0, 5.0],
            "attempts": [1443, 694, 455, 353],
            "successes": [1346, 577, 337, 208],
            "ball_radius": np.repeat((1.68 / 2) / 12, 4),
            "hole_radius": np.repeat((4.25 / 2) / 12, 4),
        }
    )
    formula = bmb.Formula(
        "prop(successes, attempts) ~ "
        "2 * normal_cdf(asin((hole_radius - ball_radius) / distance) / sigma_angle) - 1",
        nlpars=("sigma_angle",),
    )
    model = bmb.Model(
        formula,
        data,
        family="binomial",
        link="identity",
        priors={
            "sigma_angle": bmb.Prior("HalfNormal", sigma=0.5),
        },
    )
    model.build()
    return model


def test_one_edge_parameter_dependency_matches_direct_calculation():
    data = pd.DataFrame({"y": [0.2, 0.3, 0.4], "x": [1.0, 2.0, 3.0]})
    formula = bmb.Formula("y ~ a * x", "sigma ~ a ** 2 + 0.1", nlpars=("a",))
    model = bmb.Model(formula, data, center_predictors=False)
    model.build()
    draws = xr.Dataset({"a": (("chain", "draw"), [[0.5, -0.25]])})

    with model.backend.model:
        actual = pm.compute_deterministics(draws, var_names=["sigma"], progressbar=False)

    expected = np.exp(draws.a**2 + 0.1).values[..., None]
    np.testing.assert_allclose(actual.sigma, np.broadcast_to(expected, actual.sigma.shape))


def test_nonlinear_parameter_dag_matches_golf_calculation(
    nonlinear_parameter_dag_model, nonlinear_parameter_dag_draws
):
    model = nonlinear_parameter_dag_model
    with model.backend.model:
        actual = pm.compute_deterministics(
            nonlinear_parameter_dag_draws, var_names=["mu", "sigma"], progressbar=False
        )
    expected_mu, expected_sigma = golf_parameter_values(nonlinear_parameter_dag_draws, model.data)

    np.testing.assert_allclose(actual.mu, expected_mu)
    np.testing.assert_allclose(actual.sigma, expected_sigma)


def test_exponential_log_density_matches_direct_pymc(nonlinear_exponential_model):
    data = nonlinear_exponential_model.data
    with pm.Model(coords={"__obs__": np.arange(len(data))}) as reference:
        x = pm.Data("x", data["x"], dims="__obs__")
        z = pm.Data("z", data["z"], dims="__obs__")
        a_intercept = pm.Normal("a_Intercept", mu=0, sigma=2)
        a_z = pm.Normal("a_z", mu=0, sigma=1)
        b = pm.Normal("b", mu=1, sigma=2)
        k = pm.LogNormal("k", mu=0, sigma=0.5)
        sigma = pm.HalfNormal("sigma", sigma=1)
        mu = a_intercept + a_z * z + b * pm.math.exp(-k * x)
        pm.Normal("y", mu=mu, sigma=sigma, observed=data["y"], dims="__obs__")

    actual_logp = nonlinear_exponential_model.backend.model.compile_logp()
    expected_logp = reference.compile_logp()
    for a_intercept, a_z, b, k, sigma in [(0.4, 0.2, 1.5, 0.8, 0.3), (-0.2, 0.5, 2, 1.2, 0.7)]:
        point = {
            "a_Intercept": np.array(a_intercept),
            "a_z": np.array(a_z),
            "b": np.array(b, dtype=float),
            "k_log__": np.log(k),
            "sigma_log__": np.log(sigma),
        }
        np.testing.assert_allclose(actual_logp(point), expected_logp(point))


@pytest.mark.parametrize(
    "family",
    ["exponential", "weibull", "weibull_ph", "lognormal", "loglogistic", "gamma", "wald"],
)
def test_nonlinear_competing_risks_families_build(family):
    data = competing_risks_nonlinear_data()
    formula = bmb.Formula(
        "risks(time, status, cause) ~ nl(rate*x)", "rate ~ 1 + z", nlpars=("rate",)
    )
    model = bmb.Model(formula, data, family=family, link="log" if family == "gamma" else None)

    model.build()

    parent = model.family.likelihood.parent
    assert model.backend.model.named_vars_to_dims[parent] == ("__obs__", "cause_dim")
    assert np.isfinite(model.backend.model.compile_logp()(model.backend.model.initial_point()))


def test_constant_parameters_match_linear_regression():
    data = linear_data()
    nonlinear = bmb.Model(
        bmb.Formula("y ~ a + b * x", nlpars=("a", "b")),
        data,
        priors={
            "a": normal_prior(),
            "b": normal_prior(),
        },
        center_predictors=False,
    )
    linear = bmb.Model(
        "y ~ x",
        data,
        priors={"Intercept": normal_prior(), "x": normal_prior()},
        center_predictors=False,
    )
    nonlinear.build()
    linear.build()

    nonlinear_draws = xr.Dataset(
        {
            "a": (("chain", "draw"), [[1.25]]),
            "b": (("chain", "draw"), [[-0.75]]),
            "sigma": (("chain", "draw"), [[1.0]]),
        }
    )
    linear_draws = xr.Dataset(
        {
            "Intercept": (("chain", "draw"), [[1.25]]),
            "x": (("chain", "draw"), [[-0.75]]),
            "sigma": (("chain", "draw"), [[1.0]]),
        }
    )

    with nonlinear.backend.model:
        nonlinear_mu = pm.compute_deterministics(
            nonlinear_draws, var_names=["mu"], progressbar=False
        )["mu"]
    with linear.backend.model:
        linear_mu = pm.compute_deterministics(linear_draws, var_names=["mu"], progressbar=False)[
            "mu"
        ]

    xr.testing.assert_allclose(nonlinear_mu, linear_mu)


def test_omitted_constant_formulas_match_explicit_intercepts():
    data = linear_data()
    formulas = [
        bmb.Formula("y ~ a + b * x", nlpars=("a", "b")),
        bmb.Formula("y ~ a + b * x", "a ~ 1", "b ~ 1", nlpars=("a", "b")),
    ]
    draws = xr.Dataset(
        {
            "a": (("chain", "draw"), [[1.25]]),
            "b": (("chain", "draw"), [[-0.75]]),
            "sigma": (("chain", "draw"), [[1.0]]),
        }
    )
    predictions = []

    for index, formula in enumerate(formulas):
        coefficient_draws = draws
        if index == 1:
            coefficient_draws = draws.rename({"a": "a_Intercept", "b": "b_Intercept"})
        model = bmb.Model(formula, data, center_predictors=False)
        model.build()
        with model.backend.model:
            predictions.append(
                pm.compute_deterministics(
                    coefficient_draws,
                    var_names=["mu"],
                    progressbar=False,
                )["mu"]
            )

    xr.testing.assert_allclose(predictions[0], predictions[1])


@pytest.mark.parametrize(
    "family, auxiliary",
    [
        ("cumulative", "threshold"),
        ("sratio", "threshold"),
        ("cratio", "threshold"),
        ("acat", "threshold"),
        ("osm", "alpha"),
        ("osm", "delta"),
    ],
)
@pytest.mark.parametrize(
    "parent_predictor, auxiliary_predictor",
    [
        ("x", "x"),
        ("a*x", "x"),
        ("0", "0"),
        ("0", "1"),
        ("0", "a*x"),
        ("0", "x + (1 + x|group)"),
    ],
)
def test_ordinal_auxiliary_formulas(family, auxiliary, parent_predictor, auxiliary_predictor):
    data = ordinal_nonlinear_data()
    data["group"] = ["a", "a", "b", "b", "c", "c"]
    nonlinear = "a*x" in (parent_predictor, auxiliary_predictor)
    formula = bmb.Formula(
        f"y ~ {parent_predictor}",
        f"{auxiliary} ~ {auxiliary_predictor}",
        *(("a ~ 1 + z",) if nonlinear else ()),
        nlpars=("a",) if nonlinear else (),
    )
    model = bmb.Model(formula, data, family=family)
    assert auxiliary in model.conditional_parameters
    if auxiliary_predictor == "x":
        assert "x" in model.parameters[auxiliary].terms
    model.build()
    backend = model.backend.model
    auxiliary_value, probabilities = pm.draw([backend[auxiliary], backend["p"]], draws=3)
    assert auxiliary_value.shape == (3, len(data), 2)
    assert probabilities.shape == (3, len(data), 3)
    assert np.all(np.isfinite(probabilities))
    assert np.all(probabilities >= 0)
    np.testing.assert_allclose(probabilities.sum(axis=-1), 1)
    if family == "cumulative":
        assert np.all(np.diff(auxiliary_value, axis=-1) > 0)
    if auxiliary == "delta":
        assert np.all(auxiliary_value > 0)
        np.testing.assert_allclose(auxiliary_value.sum(axis=-1), 1)
    assert np.isfinite(backend.compile_logp()(backend.initial_point()))


@pytest.mark.parametrize("categories", [3, 4])
@pytest.mark.parametrize("explicit_link", [False, True])
def test_osm_delta_reference_logit(categories, explicit_link):
    from scipy.special import softmax

    data = ordinal_nonlinear_data()
    data["y"] = pd.Categorical(np.arange(len(data)) % categories, ordered=True)
    model = bmb.Model(
        bmb.Formula("y ~ 0 + nl(0.4*x)", "delta ~ 0 + x"),
        data,
        family="osm",
        link={"p": "logit", "alpha": "identity", "delta": "softmax"} if explicit_link else None,
    )
    assert model.family.link["delta"].name == "softmax"
    assert model.family.get_param_spec("delta").links == ["softmax"]
    model.build()
    backend = model.backend.model
    slopes = np.linspace(-0.3, 0.5, categories - 2)
    values = {"alpha": np.zeros(categories - 1), "delta_x": slopes}
    assert backend.named_vars_to_dims["delta_x"] == ("delta_dim_reduced",)
    assert backend.eval_rv_shapes()["delta_x"] == (categories - 2,)
    actual_delta, actual_probability = backend.compile_fn(
        [backend["delta"], backend["p"]], inputs=backend.free_RVs
    )(values)
    logits = np.column_stack([np.zeros(len(data)), data.x.to_numpy()[:, None] * slopes])
    expected_delta = softmax(logits, axis=-1)
    np.testing.assert_allclose(actual_delta, expected_delta)
    phi = np.column_stack(
        [np.zeros(len(data)), np.cumsum(expected_delta[:, :-1], axis=-1), np.ones(len(data))]
    )
    expected_probability = softmax(0.4 * data.x.to_numpy()[:, None] * phi, axis=-1)
    np.testing.assert_allclose(actual_probability, expected_probability)
    assert_ip_dlogp(model)


def test_nonlinear_ordinal_hsgp_uses_a_scalar_predictor():
    data = ordinal_nonlinear_data()
    model = bmb.Model(bmb.Formula("y ~ hsgp(x, m=3, c=1.5) + nl(0.2*x)"), data, family="cumulative")
    model.build()
    assert_ip_dlogp(model)
    probabilities = model.backend.model["p"].eval()
    assert probabilities.shape == (len(data), 3)
    np.testing.assert_allclose(probabilities.sum(axis=-1), 1)


def test_nonlinear_coefficient_can_depend_on_another_coefficient():
    formula = bmb.Formula("y ~ a + b * x", "a ~ 1 + b", nlpars=("a", "b"))
    model = bmb.Model(formula, linear_data())
    model.build()
    draws = xr.Dataset(
        {
            "b": (("chain", "draw"), [[0.25, -0.5]]),
            "sigma": (("chain", "draw"), [[1.0, 1.0]]),
        }
    )

    with model.backend.model:
        actual = pm.compute_deterministics(draws, var_names=["mu"], progressbar=False)

    x = xr.DataArray(linear_data().x.to_numpy(), dims="__obs__")
    expected = 1 + draws.b + draws.b * x
    np.testing.assert_allclose(actual.mu, expected)


@pytest.mark.parametrize("auto_scale", [False, True])
def test_marginal_coefficient_matches_explicit_intercept_density(auto_scale):
    prior = bmb.Prior("Normal", mu=0.3, sigma=1.2)
    models = [
        bmb.Model(
            bmb.Formula("y ~ a * x", *additionals, nlpars=("a",)),
            linear_data(),
            priors={"a": prior, "sigma": 1.0},
            auto_scale=auto_scale,
        )
        for additionals, prior in [
            ((), prior),
            (("a ~ 1",), {"Intercept": prior}),
        ]
    ]
    for model in models:
        model.build()
    for value in (-0.5, 0.0, 1.3):
        points = [{"a": value}, {"a_Intercept": value}]
        logps = [model.backend.model.compile_logp()(point) for model, point in zip(models, points)]
        gradients = [
            model.backend.model.compile_dlogp()(point) for model, point in zip(models, points)
        ]
        np.testing.assert_allclose(*logps)
        np.testing.assert_allclose(*gradients)


def test_nonlinear_weighted_response_matches_manual_logp():
    from scipy.stats import halfnorm, norm

    data = weighted_nonlinear_data()
    model = weighted_nonlinear_model(data)
    model.build()
    point = {"a_Intercept": 0.3, "a_z": -0.2, "b": 1.1, "sigma_log__": np.log(1.2)}
    sigma = np.exp(point["sigma_log__"])
    mu = point["a_Intercept"] + point["a_z"] * data.z.to_numpy() + point["b"] * data.x.to_numpy()

    actual_mu = model.backend.model.compile_fn(
        model.backend.model["mu"],
        inputs=[model.backend.model[name] for name in ("a_Intercept", "a_z", "b")],
    )({name: point[name] for name in ("a_Intercept", "a_z", "b")})
    np.testing.assert_allclose(actual_mu, mu)

    expected = np.sum(data.w * norm.logpdf(data.y, loc=mu, scale=sigma))
    expected += sum(
        norm.logpdf(point[name], loc=0, scale=2) for name in ("a_Intercept", "a_z", "b")
    )
    expected += halfnorm.logpdf(sigma, scale=1) + np.log(sigma)
    np.testing.assert_allclose(model.backend.model.compile_logp()(point), expected)


@pytest.mark.parametrize("family", ["categorical", "multinomial", "dirichlet_multinomial"])
@pytest.mark.parametrize("mixed", [False, True])
def test_nonlinear_vector_parent_matches_pymc(family, mixed):
    data = vector_parent_data()
    response = "y" if family == "categorical" else "counts(c1, c2, c3, n=n)"
    parent = "a" if family == "dirichlet_multinomial" else "p"
    size = 3 if family == "dirichlet_multinomial" else 2
    rhs = "z + nl(shared + rate * x)" if mixed else "shared + rate * x"
    formula = bmb.Formula(f"{response} ~ {rhs}", "rate ~ 1 + z", nlpars=("rate", "shared"))
    priors = {"shared": normal_prior(), "rate": {"Intercept": normal_prior(), "z": normal_prior()}}
    if mixed:
        priors[parent] = {"Intercept": normal_prior(), "z": normal_prior()}
    model = bmb.Model(formula, data, family=family, priors=priors, center_predictors=False)
    model.build()
    backend = model.backend.model
    dim = next(iter(backend.__bambi_attrs__["response_coords"]))
    coord_key = "response_coords" if size == 3 else "response_coords_reduced"
    coef_dim = next(iter(backend.__bambi_attrs__[coord_key]))
    assert backend.named_vars_to_dims["rate"] == ("__obs__",)
    assert backend.named_vars_to_dims[parent] == ("__obs__", dim)
    assert backend.named_vars_to_dims["shared"] == ()
    levels = ["middle", "first", "last"] if family == "categorical" else ["c1", "c2", "c3"]
    assert list(backend.coords[dim]) == levels
    if size == 2:
        assert list(backend.coords[coef_dim]) == levels[1:]
    point = {
        "shared": np.array(0.4),
        "rate_Intercept": np.array(0.3),
        "rate_z": np.array(-0.2),
    }
    with pm.Model() as direct:
        shared = pm.Normal("shared", 0, 2)
        intercept = pm.Normal("rate_Intercept", 0, 2)
        slope = pm.Normal("rate_z", 0, 2)
        eta = shared + (intercept + data.z.to_numpy()[:, None] * slope) * data.x.to_numpy()[:, None]
        eta = pt.broadcast_to(eta, (len(data), size))
        if mixed:
            base = pm.Normal("Intercept", 0, 2, shape=size)
            linear = pm.Normal("z", 0, 2, shape=size)
            eta += base + data.z.to_numpy()[:, None] * linear
            point.update(Intercept=np.linspace(0.1, 0.3, size), z=np.linspace(-0.2, 0.1, size))
        if family == "dirichlet_multinomial":
            value = pt.exp(eta)
            pm.DirichletMultinomial(
                "observed", n=data.n, a=value, observed=data[["c1", "c2", "c3"]]
            )
        else:
            value = pt.special.softmax(
                pt.concatenate([pt.zeros((len(data), 1)), eta], axis=1), axis=1
            )
            if family == "categorical":
                pm.Categorical("observed", p=value, observed=data.y.cat.codes)
            else:
                pm.Multinomial("observed", n=data.n, p=value, observed=data[["c1", "c2", "c3"]])
        pm.Deterministic("value", value)
    np.testing.assert_allclose(backend.compile_logp()(point), direct.compile_logp()(point))
    actual = backend.compile_fn(backend[parent], inputs=backend.free_RVs)(point)
    expected = direct.compile_fn(direct["value"], inputs=direct.free_RVs)(point)
    np.testing.assert_allclose(actual, expected)
    if parent == "p":
        np.testing.assert_allclose(actual.sum(axis=-1), 1)


def test_nonlinear_dirichlet_multinomial_constant_concentration():
    data = vector_parent_data()
    model = bmb.Model(
        bmb.Formula("counts(c1, c2, c3, n=n) ~ 0 + nl(0.7)"), data, family="dirichlet_multinomial"
    )
    model.build()
    np.testing.assert_allclose(
        model.backend.model["a"].eval(), np.full((len(data), 3), np.exp(0.7))
    )


def test_nonlinear_coefficient_dimensions_follow_expression_inputs():
    class VectorNormalFamily(bmb.Family):
        RESPONSE_NDIM = 1
        PARAMETERS = {
            "mu": ParamSpec(links=["identity"], ndim=1, coefs_dim=DimType.RESPONSE),
            "sigma": ParamSpec(links=["log"], ndim=1, coefs_dim=DimType.RESPONSE),
        }

    family = VectorNormalFamily(
        "vector_normal",
        bmb.Likelihood("Normal", params=["mu", "sigma"], parent="mu"),
        {"mu": "identity", "sigma": "log"},
    )
    data = vector_normal_data()
    model = bmb.Model(
        bmb.Formula(
            "join(y1, y2) ~ 0 + nl(curve)",
            "sigma ~ 0 + z",
            "curve ~ 0 + x + nl(sigma*x)",
            nlpars=("curve",),
        ),
        data,
        family=family,
        extra_namespace={"join": join_vector_response},
        center_predictors=False,
    )
    model.build()
    backend = model.backend.model
    event_dim = f"{model.response_term.name}_dim"
    assert backend.named_vars_to_dims["curve_x"] == ()
    assert backend.named_vars_to_dims["curve"] == ("__obs__", event_dim)
    point = {"curve_x": 0.3, "sigma_z": np.array([0.2, 0.4])}
    expected_sigma = np.exp(data.z.to_numpy()[:, None] * point["sigma_z"])
    expected_curve = (0.3 + expected_sigma) * data.x.to_numpy()[:, None]
    curve, mu = backend.compile_fn([backend["curve"], backend["mu"]], inputs=backend.free_RVs)(
        point
    )
    np.testing.assert_allclose(curve, expected_curve)
    np.testing.assert_allclose(mu, expected_curve)


def test_scalar_auxiliary_coefficient_chain_stops_at_likelihood_parameter():
    data = vector_normal_data()
    prior = normal_prior(sigma=1)
    chained = bmb.Model(
        bmb.Formula(
            "join(y1, y2) ~ 0 + nl(nu*x)",
            "nu ~ 0 + nl(log(2 + exp(k*x)))",
            "k ~ 0 + z + nl(j*x)",
            "j ~ 0 + z",
            nlpars=("k", "j"),
        ),
        data,
        family=vector_student_t_family(),
        priors={"j": {"z": prior}, "k": {"z": prior}},
        extra_namespace={"join": join_vector_response},
        center_predictors=False,
    )
    chained.build()
    assert chained.backend.model.named_vars_to_dims["j"] == ("__obs__",)
    assert chained.backend.model.named_vars_to_dims["k"] == ("__obs__",)
    chained_point = {"j_z": 0.2, "k_z": 0.1}
    expected_j = chained_point["j_z"] * data.z.to_numpy()
    expected_k = chained_point["k_z"] * data.z.to_numpy() + expected_j * data.x.to_numpy()
    expected_nu = 2 + np.exp(expected_k * data.x.to_numpy())
    expected_mu = np.broadcast_to(expected_nu[:, None] * data.x.to_numpy()[:, None], (len(data), 2))
    actual_nu, actual_mu = chained.backend.model.compile_fn(
        [chained.backend.model["nu"], chained.backend.model["mu"]],
        inputs=chained.backend.model.free_RVs,
    )(chained_point)
    np.testing.assert_allclose(actual_nu, expected_nu)
    np.testing.assert_allclose(actual_mu, expected_mu)


@pytest.mark.parametrize("coefficient_formula", [None, "shared ~ 1", "shared ~ 1 + z"])
def test_coefficient_is_shared_across_scalar_and_vector_consumers(coefficient_formula):
    family = vector_student_t_family()
    data = vector_normal_data()
    additionals = ()
    prior = 0.7
    point = {}
    expected_shared = np.full(len(data), 0.7)
    if coefficient_formula is not None:
        additionals = (coefficient_formula,)
        prior = {"Intercept": normal_prior()}
        point["shared_Intercept"] = 0.7
        if coefficient_formula == "shared ~ 1 + z":
            prior["z"] = normal_prior()
            point["shared_z"] = 0.2
            expected_shared += 0.2 * data.z.to_numpy()
    model = bmb.Model(
        bmb.Formula(
            "join(y1, y2) ~ 0 + nl(shared)",
            "nu ~ 0 + nl(log(shared))",
            *additionals,
            nlpars=("shared",),
        ),
        data,
        family=family,
        priors={"shared": prior},
        extra_namespace={"join": join_vector_response},
        center_predictors=False,
    )
    model.build()
    coefficient = model.parameter_graph.nonlinear_coefficients["shared"]
    if coefficient_formula is None:
        assert isinstance(coefficient, MarginalCoefficient)
    else:
        assert isinstance(coefficient, ConditionalCoefficient)
        assert model.backend.model.named_vars_to_dims["shared"] == ("__obs__",)
    mu, nu = model.backend.model.compile_fn(
        [model.backend.model["mu"], model.backend.model["nu"]],
        inputs=model.backend.model.free_RVs,
    )(point)
    np.testing.assert_allclose(mu, np.broadcast_to(expected_shared[:, None], (len(data), 2)))
    np.testing.assert_allclose(nu, expected_shared)

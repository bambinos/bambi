from tests.bambi.integration.helpers import bounded_beta_model, cure_model

import numpy as np
import pandas as pd
import pytensor
import xarray as xr
import pymc as pm
import pytest

import bambi as bmb


def test_bernoulli_bad_numeric(data_n100):
    error_msg = "Numeric response must be all 0 and 1 for 'bernoulli' family"
    with pytest.raises(ValueError, match=error_msg):
        model = bmb.Model("y1 ~ y2", data_n100, family="bernoulli")
        model.build()


@pytest.mark.parametrize("family", ["cumulative", "sratio", "cratio", "acat"])
def test_ordinal_cutpoint_dimensions(data_inhaler, family):
    model = bmb.Model("rating ~ period", data_inhaler, family=family)
    model.build()

    pymc_model = model.backend.model
    assert pymc_model.named_vars_to_dims["threshold"] == ("threshold_dim",)
    assert list(pymc_model.coords["threshold_dim"]) == ["1->2", "2->3", "3->4"]
    assert pymc_model.eval_rv_shapes()["threshold"] == (3,)


def test_cumulative_accepts_pymc_ordered_transform(data_inhaler):
    prior = bmb.Prior(
        "Normal",
        mu=[-0.5, 0, 0.5],
        sigma=1.5,
        transform=pm.distributions.transforms.ordered,
    )
    model = bmb.Model(
        "rating ~ period", data_inhaler, family="cumulative", priors={"threshold": prior}
    )
    model.build()

    backend = model.backend.model
    threshold = backend["threshold"]
    assert backend.eval_rv_shapes()["threshold"] == (3,)
    assert isinstance(backend.rvs_to_transforms[threshold], pm.distributions.transforms.Ordered)


@pytest.mark.parametrize(
    "family, parent, shape, model_cure, model_shape",
    [
        ("cure_weibull", "mu", "alpha", False, False),
        ("cure_weibull", "mu", "alpha", True, True),
        ("cure_exponential", "mu", None, False, False),
        ("cure_gamma", "mu", "alpha", False, False),
        ("cure_lognormal", "mu", "sigma", False, False),
        ("cure_loglogistic", "mu", "alpha", False, False),
        ("cure_weibull_ph", "lam", "alpha", False, False),
        ("cure_exponential", "mu", None, True, False),
        ("cure_gamma", "mu", "alpha", True, True),
        ("cure_gamma", "mu", "alpha", True, False),
        ("cure_lognormal", "mu", "sigma", True, True),
        ("cure_lognormal", "mu", "sigma", False, True),
        ("cure_loglogistic", "mu", "alpha", True, True),
        ("cure_weibull_ph", "lam", "alpha", True, True),
    ],
)
def test_cure_model_construction(model_cure, model_shape, family, parent, shape):
    model = cure_model(model_cure, model_shape, family, shape)
    assert model.family.link["cure"].name == "logit"
    assert set(model.conditional_parameters) == {parent} | ({"cure"} if model_cure else set()) | (
        {shape} if model_shape and shape else set()
    )

    point = model.backend.model.initial_point()
    assert np.isfinite(model.backend.model.compile_logp()(point))
    assert np.isfinite(model.backend.model.compile_dlogp()(point)).all()


@pytest.mark.parametrize("model_kappa", [False, True])
@pytest.mark.parametrize(
    "family, others",
    [
        ("ordered_beta", []),
        ("zero_one_inflated_beta", []),
        ("zero_one_inflated_beta", ["coi"]),
        ("zero_one_inflated_beta", ["zoi", "coi"]),
    ],
)
def test_bounded_beta_model_construction(zero_one_data, family, others, model_kappa):
    model = bounded_beta_model(zero_one_data, family, others, model_kappa)
    assert model.family.link["mu"].name == "logit"
    assert model.family.link["kappa"].name == "log"
    expected = {"mu"} | set(others) | ({"kappa"} if model_kappa else set())
    assert set(model.conditional_parameters) == expected
    assert set(model.marginal_parameters) == set(model.family.likelihood.params) - expected

    point = model.backend.model.initial_point()
    assert np.isfinite(model.backend.model.compile_logp()(point))
    assert np.isfinite(model.backend.model.compile_dlogp()(point)).all()


@pytest.mark.parametrize("coi", [0.0, 1.0])
def test_zero_one_inflated_beta_fixed_coi(zero_one_data, coi):
    # Fixing 'coi' gives a zero-inflated (coi = 0) or one-inflated (coi = 1) beta.
    boundary = 1 - coi
    data = zero_one_data[zero_one_data["y"] != boundary]
    model = bmb.Model("y ~ x", data, family="zero_one_inflated_beta", priors={"coi": coi})
    model.build()
    pm_model = model.backend.model
    assert "coi" not in {rv.name for rv in pm_model.free_RVs}
    assert "coi" in {var.name for var in pm_model.data_vars}
    point = pm_model.initial_point()
    assert np.isfinite(pm_model.compile_logp()(point))


def test_offset_contributes_to_linear_predictor():
    data = pd.DataFrame({"events": [1, 1], "exposure": [1.0, 100.0]})
    model = bmb.Model("events ~ offset(np.log(exposure))", data, family="poisson")
    model.build()

    with model.backend.model:
        mu = pm.draw(model.backend.model["mu"], draws=1, random_seed=121195)

    np.testing.assert_allclose(mu[1] / mu[0], 100)

    new_data = pd.DataFrame({"events": [1, 1], "exposure": [10.0, 1000.0]})
    prediction_data, _, _ = model.backend._build_new_data(
        new_data, purpose="prediction", kind="response_params"
    )
    np.testing.assert_allclose(
        prediction_data["offset(np.log(exposure))_data"], np.log(new_data["exposure"])
    )


def test_ordered_beta_response_receives_transformed_cutpoints(zero_one_data):
    model = bmb.Model("y ~ x", zero_one_data, family="ordered_beta")
    model.build()
    pm_model = model.backend.model
    response_node = pm_model["y"].owner
    _, _, c0, c1 = response_node.op.dist_params(response_node)
    cut0 = pm_model.rvs_to_values[pm_model["cut0"]]
    logdelta = pm_model.rvs_to_values[pm_model["logdelta"]]
    outputs = pm_model.replace_rvs_by_values([c0, c1])
    evaluate = pytensor.function([cut0, logdelta], outputs, on_unused_input="ignore")
    c0, c1 = evaluate(-1.5, 0.7)
    np.testing.assert_allclose(np.squeeze(c0), -1.5)
    np.testing.assert_allclose(np.squeeze(c1), -1.5 + np.exp(0.7))


@pytest.mark.parametrize("eta", [-20.0, 0.0, 20.0, 1000.0])
def test_logexpm1_scale_link(data_n100, eta):
    model = bmb.Model(
        bmb.Formula("y1 ~ 0", "sigma ~ 1"),
        data_n100,
        link={"mu": "identity", "sigma": "logexpm1"},
    )
    model.build()
    backend = model.backend.model
    point = backend.initial_point()
    point["sigma_Intercept"] = np.asarray(eta)

    sigma = backend.compile_fn(backend["sigma"], inputs=backend.free_RVs)(point)
    np.testing.assert_allclose(sigma, np.logaddexp(0, eta))
    assert np.isfinite(backend.compile_logp()(point))
    assert np.isfinite(backend.compile_dlogp()(point)).all()


def test_poisson_prior_predictive(data_crossed):
    data_crossed["count"] = (data_crossed["Y"] - data_crossed["Y"].min()).round()
    model1 = bmb.Model("count ~ threecats + continuous + dummy", data_crossed, family="poisson")

    model1.build()

    # Now test prior predictive
    pps = model1.prior_predictive(draws=200, random_seed=1234)

    keys = ["Intercept", "threecats", "continuous", "dummy"]
    shapes = [(1, 200), (1, 200, 2), (1, 200), (1, 200)]

    for key, shape in zip(keys, shapes):
        assert pps.prior[key].shape == shape

    assert pps.prior_predictive["count"].shape == (1, 200, 120)
    assert pps.observed_data["count"].shape == (120,)

    pps = model1.prior_predictive(draws=200, var_names=["count"], random_seed=1234)
    assert set(pps.children) == {"prior_predictive", "observed_data", "prior", "constant_data"}

    pps = model1.prior_predictive(draws=200, var_names=["Intercept"], random_seed=1234)
    assert set(pps.children) == {"prior_predictive", "observed_data", "prior", "constant_data"}


def test_truncated_normal_response_distribution(truncated_data):
    priors = {
        "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
        "x": bmb.Prior("Normal", mu=0, sigma=1),
        "sigma": bmb.Prior("HalfNormal", sigma=1),
    }
    model = bmb.Model("truncated(y, -5, 5) ~ x", truncated_data, priors=priors)
    model.build()
    assert isinstance(model.backend.model.observed_RVs[0].owner.op, pm.TruncatedNormal.rv_type)


@pytest.mark.parametrize("out_of_sample", [False, True])
def test_modeled_kappa_predictions(out_of_sample):
    data = pd.DataFrame({"y": [-0.2, 0.0, 0.2], "x": [-1.0, 0.0, 1.0]})
    model = bmb.Model(
        bmb.Formula("y ~ x", "kappa ~ x"),
        data,
        family="vonmises",
        link={"mu": "identity", "kappa": "log"},
        center_predictors=False,
    )
    model.build()
    posterior = xr.Dataset(
        {
            name: (("chain", "draw"), [[value]])
            for name, value in {
                "Intercept": 4.0,
                "x": 0.5,
                "kappa_Intercept": -1.0,
                "kappa_x": 0.5,
            }.items()
        },
        coords={"chain": [0], "draw": [0]},
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})
    new_data = pd.DataFrame({"x": [-2.0, 0.5, 3.0, 5.0]}) if out_of_sample else None
    x = (new_data if out_of_sample else data)["x"].to_numpy()
    predicted = model.predict(idata, data=new_data, inplace=False)
    prediction_group = "predictions" if out_of_sample else "posterior"

    np.testing.assert_allclose(
        predicted[prediction_group]["kappa"].values.ravel(), np.exp(-1.0 + 0.5 * x)
    )
    np.testing.assert_allclose(
        np.angle(np.exp(1j * predicted[prediction_group]["mu"].values.ravel())),
        np.angle(np.exp(1j * (4.0 + 0.5 * x))),
    )
    if not out_of_sample:
        graph = pm.compute_deterministics(posterior, var_names=["kappa"], model=model.backend.model)
        np.testing.assert_allclose(predicted[prediction_group]["kappa"], graph["kappa"])

    response = model.predict(idata, kind="response", data=new_data, inplace=False)
    response_draws = response["predictions" if out_of_sample else "posterior_predictive"]["y"]
    assert np.isfinite(response_draws).all().item()
    assert (response_draws.min() >= -np.pi).item()
    assert (response_draws.max() <= np.pi).item()


def test_competing_risks_time_and_cause_predictions_match_exponential_distribution():
    data = pd.DataFrame(
        {
            "time": [1.0, 2.0, 3.0, 4.0],
            "status": ["right", "event", "event", "right"],
            "cause": ["none", "cause_b", "cause_a", "none"],
        }
    )
    model = bmb.Model("risks(time, status, cause) ~ 1", data, family="exponential")
    model.build()

    response = model.response_term.label
    response_dim = f"{response}_dim"
    # The exponential family models the mean, so these intercepts correspond to
    # cause-specific rates 2 and 3. The first event is Exp(5), and cause 1 wins
    # with probability 2 / 5.
    posterior = xr.Dataset(
        {
            "Intercept": (
                ("chain", "draw", response_dim),
                np.broadcast_to(np.log([1 / 2, 1 / 3]), (1, 1000, 2)),
            )
        }
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})

    result = model.predict(idata, kind="time_and_cause", inplace=False, random_seed=1234)
    times = result.posterior_predictive[f"{response}_time"]
    causes = result.posterior_predictive[f"{response}_cause"]

    np.testing.assert_allclose(times.mean(), 1 / 5, atol=0.015)
    np.testing.assert_allclose((causes == 1).mean(), 2 / 5, atol=0.03)

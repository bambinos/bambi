import numpy as np
import pandas as pd
import pytensor
import pytensor.tensor as pt
import pytest
import bambi as bmb
from bambi.backend.pymc.transform import transforms_registry
import pymc as pm


def test_links(data_random_n100):
    FAMILIES = {
        "asymmetriclaplace": ["identity", "log", "logexpm1", "inverse"],
        "bernoulli": ["identity", "logit", "probit", "cloglog"],
        "beta": ["logit", "probit", "cloglog"],
        "exgaussian": ["identity", "log", "logexpm1", "inverse"],
        "gamma": ["identity", "inverse", "log", "logexpm1"],
        "gaussian": ["identity", "log", "logexpm1", "inverse"],
        "loglogistic": ["identity", "log", "logexpm1", "inverse"],
        "lognormal": ["identity", "log", "logexpm1", "inverse"],
        "negativebinomial": ["identity", "log", "logexpm1", "cloglog"],
        "ordered_beta": ["logit"],
        "poisson": ["identity", "log", "logexpm1"],
        "vonmises": ["identity"],
        "wald": ["inverse", "inverse_squared", "identity", "log", "logexpm1"],
        "zero_one_inflated_beta": ["logit", "probit", "cloglog"],
    }
    for family, links in FAMILIES.items():
        for link in links:
            if family == "bernoulli":
                formula = "binary_num ~ continuous2"
            else:
                formula = "count2 ~ continuous2"
            bmb.Model(formula, data_random_n100, family=family, link=link)


def test_bad_links(data_random_n100):
    """Passes names of links that are not suitable for the family."""
    FAMILIES = {
        "bernoulli": ["inverse", "inverse_squared", "log", "logexpm1"],
        "beta": ["inverse", "inverse_squared", "log", "logexpm1"],
        "exgaussian": ["logit", "probit", "cloglog"],
        "gamma": ["logit", "probit", "cloglog"],
        "gaussian": ["logit", "probit", "cloglog"],
        "loglogistic": ["logit", "probit", "cloglog"],
        "lognormal": ["logit", "probit", "cloglog"],
        "negativebinomial": ["logit", "probit", "inverse", "inverse_squared"],
        "ordered_beta": ["probit", "cloglog", "identity", "log", "logexpm1"],
        "poisson": ["logit", "probit", "cloglog", "inverse", "inverse_squared"],
        "vonmises": ["logit", "probit", "cloglog"],
        "wald": ["logit", "probit", "cloglog"],
        "zero_one_inflated_beta": ["inverse", "inverse_squared", "log", "logexpm1"],
    }

    for family, links in FAMILIES.items():
        for link in links:
            with pytest.raises(ValueError):
                if family == "bernoulli":
                    formula = "binary_num ~ continuous2"
                else:
                    formula = "count2 ~ continuous2"
                bmb.Model(formula, data_random_n100, family=family, link=link)


@pytest.mark.parametrize("model_cure", [False, True])
@pytest.mark.parametrize("model_shape", [False, True])
@pytest.mark.parametrize(
    "family, parent, shape",
    [
        ("cure_weibull", "mu", "alpha"),
        ("cure_exponential", "mu", None),
        ("cure_gamma", "mu", "alpha"),
        ("cure_lognormal", "mu", "sigma"),
        ("cure_loglogistic", "mu", "alpha"),
        ("cure_weibull_ph", "lam", "alpha"),
    ],
)
def test_cure_model_construction(model_cure, model_shape, family, parent, shape):
    rng = np.random.default_rng(1234)
    x = rng.normal(size=100)
    cure = 1 / (1 + np.exp(-(-0.5 + 0.3 * x)))
    event_time = np.exp(0.3 * x) * rng.weibull(1.5, size=100)
    event_time[rng.uniform(size=100) < cure] = np.inf
    follow_up = rng.uniform(2, 8, size=100)
    data = pd.DataFrame(
        {
            "time": np.minimum(event_time, follow_up),
            "status": np.where(event_time > follow_up, "right", "none"),
            "x": x,
        }
    )
    additionals = []
    if model_cure:
        additionals.append("cure ~ x")
    if model_shape and shape:
        additionals.append(f"{shape} ~ x")

    model = bmb.Model(bmb.Formula("censored(time, status) ~ x", *additionals), data, family=family)
    model.build()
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
    additionals = [f"{name} ~ x" for name in others]
    if model_kappa:
        additionals.append("kappa ~ x")

    model = bmb.Model(bmb.Formula("y ~ x", *additionals), zero_one_data, family=family)
    model.build()
    assert model.family.link["mu"].name == "logit"
    assert model.family.link["kappa"].name == "log"
    expected = {"mu"} | set(others) | ({"kappa"} if model_kappa else set())
    assert set(model.conditional_parameters) == expected
    assert set(model.marginal_parameters) == set(model.family.likelihood.params) - expected
    point = model.backend.model.initial_point()
    assert np.isfinite(model.backend.model.compile_logp()(point))
    assert np.isfinite(model.backend.model.compile_dlogp()(point)).all()


def test_ordered_beta_cutpoints_transform(zero_one_data):
    model = bmb.Model("y ~ x", zero_one_data, family="ordered_beta")
    model.build()
    transform = transforms_registry.get_parameter_transform(model.family)
    parameters = {"mu": pt.as_tensor(0.5), "kappa": pt.as_tensor(10.0)}
    parameters |= {"cut0": pt.as_tensor(-1.0), "logdelta": pt.as_tensor(0.0)}
    parameters = transform(parameters)
    assert set(parameters) == {"mu", "kappa", "c0", "c1"}
    assert parameters["c0"].eval() == -1
    assert parameters["c1"].eval() == pytest.approx(0)

    # The response receives the transformed cutpoints.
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


@pytest.fixture(scope="module")
def data_n100():
    size = 100
    rng = np.random.default_rng(121195)
    data = pd.DataFrame(
        {
            "b1": rng.binomial(n=1, p=0.5, size=size),
            "n1": rng.poisson(lam=2, size=size),
            "n2": rng.poisson(lam=2, size=size),
            "y1": rng.normal(size=size),
            "y2": rng.normal(size=size),
            "y3": rng.normal(size=size),
            "cat2": rng.choice(["a", "b"], size=size),
            "cat4": rng.choice(list("MNOP"), size=size),
            "cat5": rng.choice(list("FGHIJK"), size=size),
        }
    )
    return data


class TestGaussian:
    @pytest.mark.parametrize("eta", [-20.0, 0.0, 20.0, 1000.0])
    def test_logexpm1_scale_link(self, data_n100, eta):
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


class TestOrdinal:
    @pytest.mark.parametrize("family", ["cumulative", "sratio", "cratio", "acat"])
    def test_ordinal_cutpoint_dimensions(self, data_inhaler, family):
        model = bmb.Model("rating ~ period", data_inhaler, family=family)
        model.build()

        pymc_model = model.backend.model
        assert pymc_model.named_vars_to_dims["threshold"] == ("threshold_dim",)
        assert list(pymc_model.coords["threshold_dim"]) == ["1->2", "2->3", "3->4"]
        assert pymc_model.eval_rv_shapes()["threshold"] == (3,)

    def test_cumulative_accepts_pymc_ordered_transform(self, data_inhaler):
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

        assert model.backend.model.eval_rv_shapes()["threshold"] == (3,)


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


class TestBernoulli:
    def test_bernoulli_bad_numeric(self, data_n100):
        error_msg = "Numeric response must be all 0 and 1 for 'bernoulli' family"
        with pytest.raises(ValueError, match=error_msg):
            model = bmb.Model("y1 ~ y2", data_n100, family="bernoulli")
            model.build()

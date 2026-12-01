from tests.bambi.integration.helpers import bounded_beta_model, cure_model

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

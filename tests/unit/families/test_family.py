from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

import bambi as bmb
from bambi.defaults.families import BUILTIN_FAMILIES, get_builtin_family
from bambi.families.link import LINKS

FAMILY_LINKS = {
    "acat": ["logit", "probit", "cloglog"],
    "asymmetriclaplace": ["identity", "log", "logexpm1", "inverse"],
    "bernoulli": ["identity", "logit", "probit", "cloglog"],
    "beta": ["logit", "probit", "cloglog"],
    "beta_binomial": ["logit", "probit", "cloglog"],
    "binomial": ["identity", "logit", "probit", "cloglog"],
    "categorical": ["softmax"],
    "cratio": ["logit", "probit", "cloglog"],
    "cumulative": ["logit", "probit", "cloglog"],
    "cure_exponential": ["identity", "log", "logexpm1", "inverse"],
    "cure_gamma": ["identity", "log", "logexpm1", "inverse"],
    "cure_lognormal": ["identity", "log", "logexpm1", "inverse"],
    "cure_loglogistic": ["identity", "log", "logexpm1", "inverse"],
    "cure_weibull": ["identity", "log", "logexpm1", "inverse"],
    "cure_weibull_ph": ["identity", "log", "logexpm1", "inverse"],
    "dirichlet_multinomial": ["log", "logexpm1"],
    "exgaussian": ["identity", "log", "logexpm1", "inverse"],
    "exponential": ["identity", "log", "logexpm1", "inverse"],
    "gamma": ["identity", "log", "logexpm1", "inverse"],
    "gaussian": ["identity", "log", "logexpm1", "inverse"],
    "hurdle_gamma": ["identity", "log", "logexpm1", "inverse"],
    "hurdle_lognormal": ["identity", "log", "logexpm1", "inverse"],
    "hurdle_negativebinomial": ["identity", "log", "logexpm1", "cloglog"],
    "hurdle_poisson": ["identity", "log", "logexpm1"],
    "laplace": ["identity", "log", "logexpm1", "inverse"],
    "loglogistic": ["identity", "log", "logexpm1", "inverse"],
    "lognormal": ["identity", "log", "logexpm1", "inverse"],
    "multinomial": ["softmax"],
    "negativebinomial": ["identity", "log", "logexpm1", "cloglog"],
    "ordered_beta": ["logit"],
    "osm": ["logit"],
    "poisson": ["identity", "log", "logexpm1"],
    "sratio": ["logit", "probit", "cloglog"],
    "t": ["identity", "log", "logexpm1", "inverse"],
    "vonmises": ["identity"],
    "wald": ["inverse", "inverse_squared", "identity", "log", "logexpm1"],
    "weibull": ["identity", "log", "logexpm1", "inverse"],
    "weibull_ph": ["identity", "log", "logexpm1", "inverse"],
    "zero_inflated_binomial": ["identity", "logit", "probit", "cloglog"],
    "zero_inflated_negativebinomial": ["identity", "log", "logexpm1", "cloglog"],
    "zero_inflated_poisson": ["identity", "log", "logexpm1"],
    "zero_one_inflated_beta": ["logit", "probit", "cloglog"],
}


def test_family_class():
    """Test construction of a custom family with a supplied likelihood."""
    likelihood = bmb.Likelihood("Cheese", params=["holes", "milk"], parent="holes")
    family = bmb.Family("cheese", likelihood=likelihood, link="logit")

    for name in ["name", "likelihood", "link"]:
        assert hasattr(family, name)


def test_family_link_unsupported():
    """Test that unsupported family links are rejected."""
    prior = bmb.Prior("CheeseWhiz", holes=0, taste=-10)
    likelihood = bmb.Likelihood("Cheese", parent="holes", params=["holes", "milk"])
    family = bmb.Family("cheese", likelihood=likelihood, link="cloglog")
    family.set_default_priors({"milk": prior})
    with pytest.raises(
        ValueError, match="Link 'Empty' cannot be used for 'holes' with family 'cheese'"
    ):
        family.link = "Empty"


def test_links():
    """Test supported parent links for every built-in family."""
    assert set(FAMILY_LINKS) == set(BUILTIN_FAMILIES)

    for name, links in FAMILY_LINKS.items():
        family = get_builtin_family(name)
        parent = family.likelihood.parent
        for link in links:
            family.link = link
            assert isinstance(family.link[parent], bmb.Link)
            assert family.link[parent].name == link


def test_bad_links():
    """Test unsupported parent links for every built-in family."""
    for name, links in FAMILY_LINKS.items():
        family = get_builtin_family(name)
        parent = family.likelihood.parent
        for link in LINKS.keys() - set(links):
            message = f"Link '{link}' cannot be used for '{parent}' with family '{name}'"
            with pytest.raises(ValueError, match=message):
                family.link = link


@pytest.mark.parametrize("name", ["mu", "sigma"])
def test_family_get_param_spec_returns_declared_metadata(name):
    """Test built-in parameter metadata is returned unchanged."""
    family = get_builtin_family("gaussian")

    assert family.get_param_spec(name) is family.PARAMETERS[name]


def test_family_get_param_spec_rejects_unknown_parameter():
    """Test declared parameter metadata rejects unknown parameter names."""
    family = get_builtin_family("gaussian")

    with pytest.raises(KeyError, match="unknown"):
        family.get_param_spec("unknown")


def test_custom_family_get_param_spec_allows_registered_links():
    """Test custom families without metadata accept registered string links."""
    family = bmb.Family(
        "custom", bmb.Likelihood("Custom", params=["rate", "shape"], parent="rate"), "log"
    )

    assert set(family.get_param_spec("rate").links) == set(LINKS)
    assert family.get_param_spec("rate").ndim == 0
    assert family.get_param_spec("rate").coefs_dim is None


def test_family_auxiliary_parameters_keep_likelihood_order():
    """Test auxiliary parameters exclude the parent without changing their order."""
    likelihood = bmb.Likelihood("Custom", params=["shape", "rate", "offset"], parent="rate")
    family = bmb.Family("custom", likelihood, "log")

    assert family.auxiliary_parameters == ["shape", "offset"]


def test_family_set_default_priors_ignores_parent_and_unknown_parameters():
    """Test only auxiliary parameters receive family default priors."""
    family = get_builtin_family("gaussian")
    sigma_prior = bmb.Prior("HalfNormal", sigma=2)
    initial = bmb.Prior("HalfNormal", sigma=3)

    family.set_default_priors({"mu": initial, "sigma": sigma_prior, "unknown": initial})

    assert family.default_priors == {"sigma": sigma_prior}


def test_family_link_accepts_explicit_link_objects():
    """Test custom Link instances can be supplied for likelihood parameters."""
    family = get_builtin_family("gaussian")
    custom = bmb.Link("custom", inverse_link=np.exp)

    family.link = {"mu": custom, "sigma": "log"}

    assert family.link["mu"] is custom
    assert family.link["sigma"].name == "log"


def test_family_link_rejects_invalid_value_type():
    """Test the family link setter rejects non-link values."""
    family = get_builtin_family("gaussian")

    with pytest.raises(ValueError, match="must be set to a string or a Link instance"):
        family.link = {"mu": 42}


def test_family_conditional_moments_supports_aliases_and_constant_parameters():
    """Test posterior aliases and fixed auxiliary parameters are resolved correctly."""
    family = get_builtin_family("gaussian")
    model = SimpleNamespace(
        parameters={
            "mu": SimpleNamespace(label="location", prior=None),
            "sigma": SimpleNamespace(label="scale", prior=2.0),
        },
        response_term=SimpleNamespace(is_binomial=False),
    )
    posterior = xr.Dataset({"location": (("chain", "draw", "__obs__"), [[[1.0, 3.0]]])})

    mean, variance = family.conditional_moments(model, posterior)

    xr.testing.assert_identical(mean, posterior["location"])
    np.testing.assert_allclose(variance, 4.0)


def test_family_conditional_moments_requires_missing_parameter_predictions():
    """Test missing nonconstant parameters produce an actionable error."""
    family = get_builtin_family("gaussian")
    model = SimpleNamespace(
        parameters={
            "mu": SimpleNamespace(label="location", prior=None),
            "sigma": SimpleNamespace(label="scale", prior=bmb.Prior("HalfNormal", sigma=1)),
        },
        response_term=SimpleNamespace(is_binomial=False),
    )
    posterior = xr.Dataset({"location": (("chain", "draw", "__obs__"), [[[1.0, 3.0]]])})

    with pytest.raises(ValueError, match="The parameter 'scale' was not found in the posterior"):
        family.conditional_moments(model, posterior)


def test_family_conditional_moments_uses_original_binomial_trials():
    """Test binomial moments broadcast each observation's number of trials."""
    family = get_builtin_family("binomial")
    trials = np.array([2.0, 5.0, 10.0])
    p = xr.DataArray([[[0.25, 0.5, 0.8]]], dims=("chain", "draw", "__obs__"))
    model = SimpleNamespace(
        parameters={"p": SimpleNamespace(label="p", prior=None)},
        response_term=SimpleNamespace(
            is_binomial=True, data=np.column_stack((np.zeros(len(trials)), trials))
        ),
    )

    mean, variance = family.conditional_moments(model, xr.Dataset({"p": p}))

    expected_mean = trials * p
    expected_variance = trials * p * (1 - p)

    xr.testing.assert_allclose(mean.transpose(*p.dims), expected_mean)
    xr.testing.assert_allclose(variance.transpose(*p.dims), expected_variance)


def test_family_conditional_moments_rejects_out_of_sample_binomial_draws():
    """Test binomial R-squared rejects posterior arrays with a different observation count."""
    family = get_builtin_family("binomial")
    model = SimpleNamespace(
        parameters={"p": SimpleNamespace(label="p", prior=None)},
        response_term=SimpleNamespace(is_binomial=True, data=np.zeros((3, 2))),
    )
    posterior = xr.Dataset({"p": (("chain", "draw", "__obs__"), [[[0.2, 0.4]]])})

    with pytest.raises(ValueError, match="original observations"):
        family.conditional_moments(model, posterior)


def test_custom_family_without_moments_reports_unsupported():
    """Test custom families without a moments implementation raise NotImplementedError."""
    family = bmb.Family("custom", bmb.Likelihood("Custom", ["rate"], "rate"), "identity")

    with pytest.raises(NotImplementedError, match="does not implement"):
        family.moments({})

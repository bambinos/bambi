import pytest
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
    likelihood = bmb.Likelihood("Cheese", params=["holes", "milk"], parent="holes")
    family = bmb.Family("cheese", likelihood=likelihood, link="logit")

    for name in ["name", "likelihood", "link"]:
        assert hasattr(family, name)


def test_family_link_unsupported():
    prior = bmb.Prior("CheeseWhiz", holes=0, taste=-10)
    likelihood = bmb.Likelihood("Cheese", parent="holes", params=["holes", "milk"])
    family = bmb.Family("cheese", likelihood=likelihood, link="cloglog")
    family.set_default_priors({"milk": prior})
    with pytest.raises(
        ValueError, match="Link 'Empty' cannot be used for 'holes' with family 'cheese'"
    ):
        family.link = "Empty"


def test_links():
    assert set(FAMILY_LINKS) == set(BUILTIN_FAMILIES)

    for name, links in FAMILY_LINKS.items():
        family = get_builtin_family(name)
        parent = family.likelihood.parent
        for link in links:
            family.link = link
            assert isinstance(family.link[parent], bmb.Link)
            assert family.link[parent].name == link


def test_bad_links():
    for name, links in FAMILY_LINKS.items():
        family = get_builtin_family(name)
        parent = family.likelihood.parent
        for link in LINKS.keys() - set(links):
            message = f"Link '{link}' cannot be used for '{parent}' with family '{name}'"
            with pytest.raises(ValueError, match=message):
                family.link = link

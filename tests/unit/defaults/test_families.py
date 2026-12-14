"""Unit tests for the built-in family registry and its factory."""

import pytest

from bambi.defaults import get_builtin_family
from bambi.defaults.families import BUILTIN_FAMILIES
from bambi.priors import Prior


@pytest.mark.parametrize("name", BUILTIN_FAMILIES)
def test_builtin_family_matches_registry(name):
    """Build each family with its registered likelihood, links, and priors."""
    specification = BUILTIN_FAMILIES[name]

    family = get_builtin_family(name)

    # The likelihood determines the implementation and its parameter order.
    assert type(family) is specification["family"]
    assert family.likelihood.name == specification["likelihood"]["name"]
    assert family.likelihood.params == specification["likelihood"]["params"]
    assert family.likelihood.parent == specification["likelihood"]["parent"]

    # Each parameter receives its own declared link.
    assert set(family.link) == set(specification["link"])
    for parameter, link_name in specification["link"].items():
        assert family.link[parameter].name == link_name

    # Families without auxiliary priors retain an empty mapping.
    expected_priors = specification.get("default_priors", {})
    assert set(family.default_priors) == set(expected_priors)
    for parameter, prior_config in expected_priors.items():
        prior_name = prior_config["name"]
        prior_args = {key: value for key, value in prior_config.items() if key != "name"}
        assert family.default_priors[parameter] == Prior(prior_name, **prior_args)


def test_builtin_family_defaults_are_independent(monkeypatch):
    """Editing a family leaves existing instances and future defaults independent."""
    # Isolate the registry so a failed independence check cannot affect later tests.
    spec = BUILTIN_FAMILIES["gaussian"]["likelihood"]
    monkeypatch.setitem(spec, "params", spec["params"].copy())
    first = get_builtin_family("gaussian")
    second = get_builtin_family("gaussian")

    first.likelihood.params.reverse()
    first.default_priors["sigma"].update(sigma=8)
    first.default_priors.clear()
    first.link.clear()

    # Both an existing instance and a fresh lookup retain the registered defaults.
    for family in (second, get_builtin_family("gaussian")):
        assert family.likelihood.params == ["mu", "sigma"]
        assert family.default_priors["sigma"] == Prior("HalfNormal", auto_scale=True, sigma=1)
        assert family.link["mu"].name == "identity"


def test_families_without_default_priors_have_separate_mappings():
    """Editing one Bernoulli family's priors leaves another family's mapping empty."""
    first = get_builtin_family("bernoulli")
    second = get_builtin_family("bernoulli")

    first.default_priors["p"] = Prior("Beta", alpha=2, beta=2)

    assert second.default_priors == {}


@pytest.mark.parametrize(
    ("name", "likelihood", "parent", "links"),
    [
        ("gaussian", "Normal", "mu", {"mu": "identity", "sigma": "log"}),
        ("t", "StudentT", "mu", {"mu": "identity", "sigma": "log", "nu": "log"}),
        ("cumulative", "Cumulative", "p", {"p": "logit", "threshold": "identity"}),
        (
            "ordered_beta",
            "OrderedBeta",
            "mu",
            {"mu": "logit", "kappa": "log", "cut0": "identity", "logdelta": "identity"},
        ),
        (
            "cure_weibull_ph",
            "CureWeibull",
            "lam",
            {"lam": "log", "alpha": "log", "cure": "logit"},
        ),
        ("weibull_ph", "Weibull", "lam", {"lam": "log", "alpha": "log"}),
    ],
)
def test_selected_family_configurations(name, likelihood, parent, links):
    """Test representative family defaults against independently specified values."""
    family = get_builtin_family(name)

    assert family.likelihood.name == likelihood
    assert family.likelihood.parent == parent
    assert {parameter: link.name for parameter, link in family.link.items()} == links


@pytest.mark.parametrize(
    ("name", "parameter", "expected"),
    [
        ("gaussian", "sigma", Prior("HalfNormal", auto_scale=True, sigma=1)),
        ("t", "nu", Prior("Gamma", alpha=2, beta=0.1)),
        (
            "cumulative",
            "threshold",
            Prior("Normal", auto_scale=True, mu=0, sigma=1, transform="ordered"),
        ),
        ("ordered_beta", "cut0", Prior("Normal", mu=-1, sigma=1.5)),
        ("ordered_beta", "logdelta", Prior("Normal", mu=0.3, sigma=1.1)),
        ("cure_weibull_ph", "cure", Prior("Beta", alpha=2, beta=2)),
    ],
)
def test_selected_family_default_priors(name, parameter, expected):
    """Test representative prior defaults against independent expectations."""
    # Sometimes we set `auto_scale=True`, other times we use its default `auto_scale=False`.
    family = get_builtin_family(name)

    assert family.default_priors[parameter] == expected


def test_unknown_builtin_family():
    """Test that unknown family names are rejected with a useful error."""
    with pytest.raises(ValueError, match="'custom' is not a valid built-in family name"):
        get_builtin_family("custom")

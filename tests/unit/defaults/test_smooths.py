"""Unit tests for the built-in spline prior specifications."""

import pytest

from bambi.defaults.smooths import CC_DEFAULT_PRIORS, CR_DEFAULT_PRIORS, TP_DEFAULT_PRIORS


@pytest.mark.parametrize(
    ("priors", "expected_components"),
    [
        (CR_DEFAULT_PRIORS, {"constant", "linear", "curvature"}),
        (CC_DEFAULT_PRIORS, {"constant", "curvature"}),
        (TP_DEFAULT_PRIORS, {"constant", "linear", "curvature"}),
    ],
    ids=["cr", "cc", "tp"],
)
def test_smooth_default_prior_components(priors, expected_components):
    """Test each spline basis defines priors for its supported components."""
    assert set(priors) == expected_components


@pytest.mark.parametrize(
    "priors", [CR_DEFAULT_PRIORS, CC_DEFAULT_PRIORS, TP_DEFAULT_PRIORS], ids=["cr", "cc", "tp"]
)
def test_smooth_default_prior_distributions(priors):
    """Test spline components have the expected Normal and hierarchical priors."""
    for component in set(priors) - {"curvature"}:
        assert priors[component] == {"name": "Normal", "mu": 0, "sigma": 2.5}

    # Curvature is regularized with a HalfNormal prior on its scale.
    assert priors["curvature"] == {
        "name": "Normal",
        "mu": 0,
        "sigma": {"name": "HalfNormal", "auto_scale": True, "sigma": 1},
    }


def test_smooth_prior_specs_are_independent():
    """Test spline bases do not share mutable component specifications."""
    configurations = [CR_DEFAULT_PRIORS, CC_DEFAULT_PRIORS, TP_DEFAULT_PRIORS]

    for index, first in enumerate(configurations):
        for second in configurations[index + 1 :]:
            assert first is not second
            for component in first.keys() & second.keys():
                assert first[component] is not second[component]
            assert first["curvature"]["sigma"] is not second["curvature"]["sigma"]

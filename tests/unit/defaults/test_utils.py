"""Unit tests for the default prior and family construction helpers."""

from types import SimpleNamespace

import pytest
from formulae import design_matrices

from bambi.defaults import get_default_prior
from bambi.defaults.utils import (
    _build_prior_from_spec,
    generate_family,
    generate_prior_smooth,
)
from bambi.families.builtin import Gaussian
from bambi.priors import Prior
from bambi.terms import SmoothTerm
from bambi.transformations import CCSpline, CRSpline, TPSpline


def test_build_prior_from_spec():
    """Test prior specifications are converted to the expected Prior objects."""
    spec = {"name": "Normal", "mu": 2, "sigma": 3}

    result = _build_prior_from_spec(spec)

    assert result == Prior("Normal", mu=2, sigma=3)
    assert spec == {"name": "Normal", "mu": 2, "sigma": 3}


def test_build_prior_from_spec_recurses_into_hyperpriors():
    """Test nested prior specifications become independent nested Prior objects."""
    spec = {
        "name": "Normal",
        "mu": 0,
        "sigma": {"name": "HalfNormal", "sigma": {"name": "Exponential", "lam": 2}},
    }

    first = _build_prior_from_spec(spec)
    second = _build_prior_from_spec(spec)

    expected = Prior("Normal", mu=0, sigma=Prior("HalfNormal", sigma=Prior("Exponential", lam=2)))
    assert first == expected
    first.args["sigma"].args["sigma"].update(lam=5)
    assert second == expected
    assert spec["sigma"]["sigma"]["lam"] == 2


@pytest.mark.parametrize("spec", [None, "Normal", {}, {"sigma": 1}, []])
def test_build_prior_from_spec_rejects_invalid_specs(spec):
    """Test prior specifications require a dictionary containing a distribution name."""
    with pytest.raises(ValueError, match="Prior specification must be a dictionary"):
        _build_prior_from_spec(spec)


def test_default_common_and_intercept_priors():
    """Test intercepts and common slopes receive the standard Normal prior."""
    expected = Prior("Normal", auto_scale=True, mu=0, sigma=1)

    assert get_default_prior("intercept") == expected
    assert get_default_prior("common") == expected


def test_default_flat_priors():
    """Test flat intercept and common-effect priors use the Flat distribution."""
    expected = Prior("Flat")

    assert get_default_prior("intercept_flat") == expected
    assert get_default_prior("common_flat") == expected


def test_default_group_specific_priors():
    """Test group-specific priors include the expected scale hyperpriors."""
    assert get_default_prior("group_specific") == Prior(
        "Normal", auto_scale=True, mu=0, sigma=Prior("HalfNormal", sigma=1)
    )
    assert get_default_prior("group_specific_flat") == Prior(
        "Normal", mu=0, sigma=Prior("HalfFlat")
    )


def test_default_group_specific_hyperpriors_are_independent():
    """Test updating one group-specific hyperprior does not modify later priors."""
    first = get_default_prior("group_specific")
    second = get_default_prior("group_specific")

    first.args["sigma"].update(sigma=3)

    assert second.args["sigma"] == Prior("HalfNormal", sigma=1)


def test_default_prior_rejects_unknown_term_type():
    """Test unrecognized term types report an informative error."""
    with pytest.raises(ValueError, match="Unrecognized term type: unknown"):
        get_default_prior("unknown")


@pytest.mark.parametrize(
    ("call", "keys"),
    [
        ("cr(x, df=6)", {"linear", "curvature"}),
        ("cc(x, period=5, df=6)", {"curvature"}),
        ("tp(x, df=6, center=False)", {"constant", "linear", "curvature"}),
    ],
)
def test_default_smooth_priors_match_the_basis(smooth_data, call, keys):
    """Test default smooth priors match the components present in each spline basis."""
    design = design_matrices(
        f"0 + {call}", smooth_data, extra_namespace={"cr": CRSpline, "cc": CCSpline, "tp": TPSpline}
    )
    term = SmoothTerm(design.common.terms[call], prior=None)

    priors = get_default_prior("smooth", term=term, auto_scale=False)

    assert set(priors) == keys
    assert not any(prior.auto_scale for prior in priors.values())
    assert priors["curvature"] == Prior(
        "Normal", auto_scale=False, mu=0, sigma=Prior("HalfNormal", auto_scale=True, sigma=1)
    )


@pytest.mark.parametrize("auto_scale", [False, True])
def test_default_smooth_priors_respect_auto_scaling(smooth_data, auto_scale):
    """Test automatic scaling propagates to each smooth component prior."""
    call = "cr(x, df=6, center=False)"
    design = design_matrices(f"0 + {call}", smooth_data, extra_namespace={"cr": CRSpline})
    term = SmoothTerm(design.common.terms[call], prior=None)

    priors = get_default_prior("smooth", term=term, auto_scale=auto_scale)

    assert priors
    assert all(prior.auto_scale is auto_scale for prior in priors.values())


def test_default_smooth_hyperpriors_are_independent(smooth_data):
    """Test separate smooths do not share mutable curvature hyperpriors."""
    design = design_matrices("cr(x, df=6)", smooth_data, extra_namespace={"cr": CRSpline})
    term = SmoothTerm(design.common.terms["cr(x, df=6)"], prior=None)
    first = get_default_prior("smooth", term=term, auto_scale=True)
    second = get_default_prior("smooth", term=term, auto_scale=True)

    first["curvature"].args["sigma"].update(sigma=3)

    assert second["curvature"].args["sigma"] == Prior("HalfNormal", auto_scale=True, sigma=1)


def test_default_smooth_rejects_unknown_basis():
    """Test unsupported smooth bases fail with a descriptive error."""
    term = SimpleNamespace(basis="unknown")

    with pytest.raises(ValueError, match="Unsupported smooth basis"):
        generate_prior_smooth(term, auto_scale=True)


def test_default_hsgp_priors_report_unknown_kernel():
    """Test unsupported HSGP covariance functions list available alternatives."""
    with pytest.raises(ValueError, match=r"'Periodic'.*Available options.*ExpQuad"):
        get_default_prior("hsgp", cov_func="Periodic")


@pytest.mark.parametrize("kernel", ["ExpQuad", "Matern32", "Matern52"])
def test_default_hsgp_covariance_priors_are_independent(kernel):
    """Test HSGP covariance priors have expected values and independent instances."""
    first = get_default_prior("hsgp", cov_func=kernel)
    second = get_default_prior("hsgp", cov_func=kernel)

    first["sigma"].update(lam=4)
    first["ell"].update(beta=7)

    assert second == {
        "sigma": Prior("Exponential", lam=1),
        "ell": Prior("InverseGamma", alpha=3, beta=2),
    }


def test_generate_family_builds_likelihood_links_and_priors():
    """Test family generation initializes likelihood, links, and auxiliary priors."""
    specification = {"name": "Normal", "params": ["mu", "sigma"], "parent": "mu"}
    priors = {"sigma": {"name": "HalfNormal", "sigma": 2}}

    family = generate_family(
        "gaussian", specification, {"mu": "identity", "sigma": "log"}, Gaussian, priors
    )

    assert isinstance(family, Gaussian)
    assert family.name == "gaussian"
    assert family.likelihood.name == "Normal"
    assert family.likelihood.params == ["mu", "sigma"]
    assert family.likelihood.parent == "mu"
    assert family.link["mu"].name == "identity"
    assert family.link["sigma"].name == "log"
    assert family.default_priors == {"sigma": Prior("HalfNormal", sigma=2)}
    assert priors == {"sigma": {"name": "HalfNormal", "sigma": 2}}

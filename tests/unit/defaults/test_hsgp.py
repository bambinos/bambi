"""Unit tests for the built-in HSGP covariance prior specifications."""

import pytest

from bambi.defaults.hsgp import HSGP_COV_PARAMS_DEFAULT_PRIORS


def test_hsgp_supported_covariance_kernels():
    """Test the default prior registry contains all supported HSGP kernels."""
    assert set(HSGP_COV_PARAMS_DEFAULT_PRIORS) == {"ExpQuad", "Matern32", "Matern52"}


@pytest.mark.parametrize("kernel", ["ExpQuad", "Matern32", "Matern52"])
def test_hsgp_covariance_default_priors(kernel):
    """Test each covariance kernel defines the expected amplitude and length-scale priors."""
    priors = HSGP_COV_PARAMS_DEFAULT_PRIORS[kernel]

    assert priors == {
        "sigma": {"name": "Exponential", "lam": 1},
        "ell": {"name": "InverseGamma", "alpha": 3, "beta": 2},
    }


def test_hsgp_covariance_prior_specs_are_independent():
    """Test kernels do not share mutable prior specifications."""
    kernels = list(HSGP_COV_PARAMS_DEFAULT_PRIORS.values())

    for index, first in enumerate(kernels):
        for second in kernels[index + 1 :]:
            assert first is not second
            assert first["sigma"] is not second["sigma"]
            assert first["ell"] is not second["ell"]

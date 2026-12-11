"""Integration tests for prior sampling and plotting."""

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

import bambi as bmb


def test_poisson_prior_predictive_selection(binomial_dose_by_site):
    """Test prior predictive sampling respects variable selection and response support."""
    data = binomial_dose_by_site
    model = bmb.Model("successes ~ dose + site", data, family="poisson")
    model.build()

    prior = model.prior_predictive(draws=10, var_names=["successes", "dose"], random_seed=42)
    samples = prior["prior_predictive"]["successes"]

    # Only the requested coefficient is retained in the prior group.
    assert set(prior["prior"].data_vars) == {"dose"}
    assert prior["prior"]["dose"].dims == ("chain", "draw")

    # Response draws follow the support of the Poisson distribution.
    assert samples.dims == ("chain", "draw", "__obs__")
    assert samples.shape == (1, 10, len(data))
    assert np.issubdtype(samples.dtype, np.integer)
    assert (samples >= 0).all()
    np.testing.assert_array_equal(prior["observed_data"]["successes"], data["successes"])


def test_plot_priors_requires_built_model():
    """Test plotting priors requires a built model."""
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [0.0, 1.0, 2.0]})
    model = bmb.Model("y ~ x", data)

    with pytest.raises(ValueError, match="Model is not built yet"):
        model.plot_priors()


def test_plot_priors_selects_requested_term():
    """Test prior plots include only the requested term."""
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [0.0, 1.0, 2.0]})
    model = bmb.Model("y ~ x", data)
    model.build()

    existing_figures = set(plt.get_fignums())
    try:
        collection = model.plot_priors(var_names=["x"], draws=10, random_seed=42)
        assert set(collection.viz["plot"].data_vars) == {"x"}
    finally:
        # Close only figures created by this test.
        for number in set(plt.get_fignums()) - existing_figures:
            plt.close(number)


def test_plot_priors_skips_a_wrapped_flat_intercept():
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [1.0, 2.0, 3.0]})
    model = bmb.Model("y ~ x", data, priors={"Intercept": bmb.Prior("Flat")})
    model.build()

    existing_figures = set(plt.get_fignums())
    try:
        collection = model.plot_priors(var_names=["Intercept", "x"], draws=10, random_seed=42)
        assert set(collection.viz["plot"].data_vars) == {"x"}
    finally:
        for number in set(plt.get_fignums()) - existing_figures:
            plt.close(number)

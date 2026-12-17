"""Interpret prior draws before fitting a model."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import bambi as bmb


@pytest.fixture
def prior_model():
    data = pd.DataFrame({"x": np.arange(6.0), "y": [1, 3, 4, 6, 5, 8], "g": ["a", "b"] * 3})
    model = bmb.Model("y ~ x + (1 | g)", data)
    model.build()
    return model, model.prior_predictive(draws=50, random_seed=42)


def test_prior_predictions(prior_model):
    """Predictions at new values use the original coefficient and group draws."""
    model, idata = prior_model
    grid = {"x": [0.0, 2.0], "g": ["a"]}
    prior = idata.prior
    intercept = prior["Intercept"] + prior["1|g"].sel(g_dim="a")

    result = bmb.interpret.predictions(model, idata, conditional=grid, group="prior")

    mu = result.draws.moments["mean"]
    np.testing.assert_allclose(mu[..., 0], intercept)
    np.testing.assert_allclose(mu[..., 1], intercept + 2 * prior["x"])
    np.testing.assert_allclose(result.draws.moments["variance"][..., 0], prior["sigma"] ** 2)
    assert "posterior" not in result.draws
    assert "posterior" not in idata and "moments" not in idata


def test_prior_predictive_plot(prior_model):
    """Plot predictive draws on the requested grid before fitting the model."""
    model, idata = prior_model

    figure = bmb.interpret.plot_predictions(
        model, idata, conditional={"x": [0.0, 2.0]}, target="y", group="prior"
    )

    np.testing.assert_allclose(figure.axes[0].lines[0].get_xdata(), [0, 2])
    plt.close(figure)


def test_prior_comparisons_and_slopes(prior_model):
    """A unit contrast and a slope both recover the mean prior slope."""
    model, idata = prior_model
    idata = xr.DataTree.from_dict({"prior": idata.prior.dataset})
    expected = idata.prior["x"].mean().item()

    comparisons = bmb.interpret.comparisons(model, idata, wrt={"x": [0.0, 1.0]}, group="prior")
    slopes = bmb.interpret.slopes(model, idata, wrt="x", group="prior")

    np.testing.assert_allclose(comparisons.summary.estimate, expected)
    np.testing.assert_allclose(slopes.summary.estimate, expected)


def test_compare_prior_means(prior_model):
    """Compare prior predictions after averaging over a common grid of groups."""
    model, idata = prior_model

    result = bmb.interpret.comparisons(
        model,
        idata,
        {"x": [2.0, 0.0]},
        conditional="g",
        group="prior",
        average_by="all",
        average_first=True,
    )

    assert result.summary.estimate.item() == pytest.approx(-2 * idata.prior["x"].mean().item())


def test_select_group(prior_model):
    """Selecting the prior preserves the posterior used by default."""
    model, idata = prior_model
    posterior = xr.zeros_like(idata.prior.dataset.isel(draw=slice(0, 10)))
    idata["posterior"] = posterior

    default = bmb.interpret.predictions(model, idata)
    prior = bmb.interpret.predictions(model, idata, group="prior")

    np.testing.assert_allclose(default.summary.estimate, 0)
    assert prior.draws.moments.sizes["draw"] == idata.prior.sizes["draw"]
    assert prior.draws.posterior.dataset.identical(posterior)
    assert idata.posterior.dataset.identical(posterior)


def test_missing_posterior(prior_model):
    """Prior draws are never selected implicitly."""
    model, idata = prior_model

    with pytest.raises(ValueError, match="does not contain a 'posterior' group"):
        bmb.interpret.predictions(model, idata)


def test_missing_prior(prior_model):
    """Requesting prior draws requires a prior group even when a posterior is present."""
    model, idata = prior_model
    idata["posterior"] = idata.prior.dataset
    del idata["prior"]

    with pytest.raises(ValueError, match="does not contain a 'prior' group"):
        bmb.interpret.predictions(model, idata, group="prior")


def test_invalid_group(prior_model):
    """Predictive draws cannot be selected as parameter draws."""
    model, idata = prior_model

    with pytest.raises(ValueError, match="'posterior' or 'prior'"):
        bmb.interpret.predictions(model, idata, group="prior_predictive")

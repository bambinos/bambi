import numpy as np
import pandas as pd
import pytest
import xarray as xr

import bambi as bmb


def test_moments_use_original_observations_by_default(gaussian_draws):
    """Use the original observations without modifying existing predictions or posterior draws."""
    model, idata = gaussian_draws
    model.predict(idata, data=pd.DataFrame({"x": [10.0]}))
    original = idata.copy(deep=True)
    posterior = original.posterior
    expected = posterior["Intercept"].values[..., None] + (
        posterior["x"].values[..., None] * model.data["x"].to_numpy()
    )

    mean, variance = model.moments(idata)

    np.testing.assert_allclose(mean, expected)
    np.testing.assert_allclose(variance, posterior.get("sigma", 1) ** 2)
    xr.testing.assert_identical(idata, original)


@pytest.mark.parametrize("scale", ["fixed", "estimated", "modeled"])
def test_moments_on_new_data(scale):
    """Combine predicted location with a fixed, estimated, or predicted scale."""
    data = pd.DataFrame({"x": [1, 2, 3], "y": [2, 4, 3]})
    new_data = pd.DataFrame({"x": [0, 1]})
    dims = ("chain", "draw")
    posterior = xr.Dataset({"x": (dims, [[1.0]])})
    formula = "y ~ 0 + x"
    priors = None
    if scale == "fixed":
        priors = {"sigma": 0.5}
    elif scale == "estimated":
        posterior["sigma"] = (dims, [[0.5]])
    else:
        formula = bmb.Formula(formula, "sigma ~ 1")
        posterior["sigma_Intercept"] = (dims, [[np.log(0.5)]])
    model = bmb.Model(formula, data, family="lognormal", priors=priors)
    model.build()
    idata = xr.DataTree.from_dict({"posterior": posterior})
    model.predict(idata)
    original = idata.copy(deep=True)

    mean, variance = model.moments(idata, data=new_data)

    expected = np.exp(np.array([[[0.0, 1.0]]]) + 0.5**2 / 2)
    np.testing.assert_allclose(mean, expected)
    np.testing.assert_allclose(variance, np.expm1(0.5**2) * expected**2)
    xr.testing.assert_identical(idata, original)


@pytest.mark.parametrize("trials, expected", [("n", [7, 9]), ("n + 2", [9, 11]), ("10", [10, 10])])
def test_binomial_moments_use_new_trials(trials, expected):
    """Use the prediction trial counts even when the original data have the same length."""
    data = pd.DataFrame({"y": [1, 2], "n": [3, 4], "x": [0, 1]})
    model = bmb.Model(f"prop(y, {trials}) ~ 0 + x", data, family="binomial")
    model.set_alias({"y": "successes"})
    model.build()
    posterior = xr.Dataset({"x": (("chain", "draw"), [[0.0]])})
    idata = xr.DataTree.from_dict({"posterior": posterior})
    new_data = pd.DataFrame({"x": [1, 2], "n": [7, 9]})

    mean, variance = model.moments(idata, data=new_data)

    np.testing.assert_allclose(mean.squeeze(), np.array(expected) * 0.5)
    np.testing.assert_allclose(variance.squeeze(), np.array(expected) * 0.25)


def test_moments_respect_group_specific_effects():
    """Recompute fitted values when earlier predictions used different group effects."""
    data = pd.DataFrame({"y": [1, 2, 3, 4], "g": ["a", "b", "a", "b"]})
    model = bmb.Model("y ~ 1 + (1 | g)", data, noncentered=False, priors={"sigma": 1})
    model.build()
    posterior = xr.Dataset(
        {
            "Intercept": (("chain", "draw"), [[2.0]]),
            "1|g_sigma": (("chain", "draw"), [[1.0]]),
            "1|g": (("chain", "draw", "g_dim"), [[[3.0, -1.0]]]),
        },
        coords={"g_dim": ["a", "b"]},
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})
    model.predict(idata, include_group_specific=False)

    full, _ = model.moments(idata)
    common, _ = model.moments(idata, include_group_specific=False)

    np.testing.assert_allclose(full, [[[5, 1, 5, 1]]])
    np.testing.assert_allclose(common, 2)

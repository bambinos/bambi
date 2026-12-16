"""Integration tests for the general Model.predict API contract."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import bambi as bmb


@pytest.mark.parametrize("kind", ["response_params", "response_mean", "response"])
@pytest.mark.parametrize("out_of_sample", [False, True])
@pytest.mark.parametrize(
    ("selection", "positions"),
    [({"draws": 6}, [0, 3, 6, 10, 13, 16]), ({"thin": 7}, [0, 7, 14])],
)
def test_predict_draw_selection(gaussian_draws, selection, positions, out_of_sample, kind):
    """Selected posterior draws determine fitted values and label each prediction."""
    model, idata = gaussian_draws
    original = idata.copy(deep=True)
    data = pd.DataFrame({"x": [0.5, 1.5, 1.75]}) if out_of_sample else None
    x = (data if out_of_sample else model.data)["x"].to_numpy()
    selected = original.posterior.isel(draw=positions)
    expected_mu = selected["Intercept"].values[..., None] + selected["x"].values[..., None] * x

    result = model.predict(
        idata, data=data, kind=kind, inplace=False, random_seed=1234, **selection
    )

    # Fitted values use the selected coefficients at each requested observation.
    predictions = result.predictions if out_of_sample else result.posterior
    assert predictions["mu"].dims == ("chain", "draw", "__obs__")
    np.testing.assert_allclose(predictions["mu"], expected_mu)
    np.testing.assert_array_equal(predictions["draw"], selected["draw"])
    np.testing.assert_array_equal(predictions["chain"], selected["chain"])
    if kind == "response_mean":
        xr.testing.assert_allclose(predictions["y_mean"], predictions["mu"])
    if kind == "response":
        samples = predictions["y"] if out_of_sample else result.posterior_predictive["y"]
        assert samples.dims == predictions["mu"].dims
        assert samples.shape == expected_mu.shape
        np.testing.assert_array_equal(samples["draw"], predictions["draw"])
        np.testing.assert_array_equal(samples["chain"], predictions["chain"])
    else:
        assert "y" not in predictions
        assert "posterior_predictive" not in result

    # Diagnostics follow the same selection. Fixed parameters stay in constant_data.
    xr.testing.assert_identical(
        result.sample_stats.dataset, original.sample_stats.isel(draw=positions).dataset
    )
    xr.testing.assert_identical(result.constant_data.dataset, original.constant_data.dataset)
    np.testing.assert_array_equal(result.posterior["draw"], selected["draw"])
    np.testing.assert_array_equal(result.posterior["chain"], selected["chain"])
    if "sigma" in original.constant_data:
        assert "sigma" not in result.posterior
    xr.testing.assert_identical(idata, original)


def test_predict_replaces_out_of_sample_groups(gaussian_draws):
    """Test inplace predictions replace outdated observation data and response draws."""
    model, idata = gaussian_draws
    original_posterior = idata.posterior.to_dataset().copy(deep=True)
    first_data = pd.DataFrame({"x": [-2.0, 1.5, 3.0]})
    next_data = pd.DataFrame({"x": [2.5]})

    model.predict(idata, data=first_data, kind="response", random_seed=42)

    # Response predictions include both samples and distribution parameters.
    assert set(idata.predictions.data_vars) >= {"y", "mu"}
    assert idata.predictions.sizes["__obs__"] == 3

    result = model.predict(idata, data=next_data, kind="response_params")
    expected_mu = original_posterior["Intercept"] + 2.5 * original_posterior["x"]

    # Recomputing only response parameters removes stale response samples.
    assert result is None
    assert "y" not in idata.predictions
    assert idata.predictions.sizes["__obs__"] == 1
    xr.testing.assert_allclose(idata.predictions["mu"].isel(__obs__=0, drop=True), expected_mu)
    np.testing.assert_array_equal(idata.predictions_constant_data["x_data"], [2.5])

    # Replacement does not modify the fitted posterior.
    xr.testing.assert_identical(idata.posterior.to_dataset(), original_posterior)


@pytest.mark.parametrize("out_of_sample", [False, True])
def test_predict_response_mean_mixture(out_of_sample):
    """Use the predicted mixture weights and preserve the original probability parameter."""
    train = pd.DataFrame({"y": [0.0, 0.25, 0.5, 0.75, 1.0], "x": [-2, -1, 0, 1, 2]})
    model = bmb.Model(bmb.Formula("y ~ x", "zoi ~ x"), train, family="zero_one_inflated_beta")
    model.build()
    dims = ("chain", "draw")
    posterior = xr.Dataset(
        {
            "Intercept": (dims, [[0.0, 0.0]]),
            "x": (dims, [[0.0, 0.0]]),
            "zoi_Intercept": (dims, [[0.0, 0.0]]),
            "zoi_x": (dims, [[np.log(3), np.log(3)]]),
            "coi": (dims, [[0.25, 0.75]]),
            "kappa": (dims, [[5.0, 6.0]]),
        }
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})
    model.predict(idata, kind="response_mean")
    data = pd.DataFrame({"x": [-1, 1]}) if out_of_sample else None
    model.predict(idata, data=data, kind="response_mean")
    target = idata.predictions if out_of_sample else idata.posterior.isel(__obs__=[1, 3])
    assert target["y_mean"].dims == ("chain", "draw", "__obs__")
    np.testing.assert_allclose(target["mu"], 0.5)
    np.testing.assert_allclose(target["y_mean"], [[[0.4375, 0.3125], [0.5625, 0.6875]]])


@pytest.mark.parametrize(
    "formula, expected", [("prop(y, n) ~ x", [1.5, 5]), ("p(y, 10) ~ x", [2.5, 2.5])]
)
def test_predict_response_mean_binomial_trials(formula, expected):
    train = pd.DataFrame({"y": [0, 1, 2, 4], "n": [5, 8, 10, 12], "x": [-1, 0, 1, 2]})
    model = bmb.Model(formula, train, family="zero_inflated_binomial", priors={"psi": 0.5})
    model.build()
    dims = ("chain", "draw")
    posterior = xr.Dataset({"Intercept": (dims, [[0.0]]), "x": (dims, [[0.0]])})
    idata = xr.DataTree.from_dict({"posterior": posterior})
    data = pd.DataFrame({"x": [-1, 1], "n": [6, 20]})
    model.predict(idata, data=data, kind="response_mean")
    np.testing.assert_allclose(idata.predictions["y_mean"][0, 0], expected)


@pytest.mark.parametrize("out_of_sample", [False, True])
def test_predict_response_mean_alias_collision(out_of_sample):
    train = pd.DataFrame({"y": [0, 1, 2, 4], "x": [-1, 0, 1, 2]})
    model = bmb.Model("y ~ x", train, family="hurdle_poisson")
    model.set_alias({"mu": "y_mean"})
    model.build()
    idata = xr.DataTree.from_dict({"posterior": xr.Dataset(), "predictions": xr.Dataset()})
    original = idata.copy(deep=True)
    with pytest.raises(ValueError, match="y_mean"):
        model.predict(idata, data=train if out_of_sample else None, kind="response_mean")
    xr.testing.assert_identical(idata, original)


@pytest.mark.parametrize(
    "formula, family",
    [("truncated(y, lb=0) ~ x", "gaussian"), ("y ~ x", "cure_weibull"), ("y ~ x", "t")],
)
def test_predict_response_mean_unsupported(formula, family):
    train = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "x": [-1, 0, 1, 2]})
    model = bmb.Model(formula, train, family=family)
    model.build()
    with pytest.raises(NotImplementedError, match="response_mean"):
        model.predict(xr.DataTree(), kind="response_mean")

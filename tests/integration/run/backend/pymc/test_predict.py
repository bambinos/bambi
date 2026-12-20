"""Integration tests for the general Model.predict API contract."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr


@pytest.mark.parametrize("kind", ["response_params", "response"])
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

import numpy as np
import pytest
import xarray as xr

from bambi import interpret


def test_pairwise_predictions(cancellation_model, mocker):
    """Contrast each plan within each region using only the original joint draws."""
    model, idata = cancellation_model
    idata.posterior["region"].values[...] = 0.7
    idata.posterior["Intercept"].values[...] = np.linspace(-1, 2, 20).reshape(2, 10)
    preds = interpret.predictions(
        model,
        idata,
        conditional={"plan": ["C", "A", "B"], "region": ["south", "north"]},
        prob=None,
    )
    original = preds.draws.copy(deep=True)
    predict = mocker.spy(model, "predict")

    result = interpret.contrast(preds, "pairwise", None, "region", [0.8, 0.9], False)

    predict.assert_not_called()
    xr.testing.assert_identical(preds.draws, original)
    assert result.summary.region.tolist() == ["south"] * 3 + ["north"] * 3
    assert result.summary.contrast.tolist() == ["A - C", "B - C", "B - A"] * 2
    mu = original.moments["mean"].values
    expected = mu[..., [2, 4, 4, 3, 5, 5]] - mu[..., [0, 0, 2, 1, 1, 3]]
    np.testing.assert_allclose(result.draws.estimates["estimate"], expected)
    np.testing.assert_allclose(result.summary.estimate, expected.mean(axis=(0, 1)))
    for q, col in [(0.05, "lower_5.0%"), (0.9, "upper_90.0%")]:
        np.testing.assert_allclose(result.summary[col], np.quantile(expected, q, axis=(0, 1)))


def test_reference_slopes(mtcars_fixture):
    """Compare the slopes at each axle ratio to the first ratio in the supplied grid."""
    model, idata = mtcars_fixture
    slopes = interpret.slopes(
        model, idata, wrt="hp", conditional={"drat": [4.0, 3.0, 3.5]}, prob=None
    )

    result = interpret.contrast(slopes, method="reference", prob=None)

    assert result.summary.columns.tolist() == ["contrast", "estimate"]
    assert result.summary.contrast.tolist() == ["3.0 - 4.0", "3.5 - 4.0"]
    mu = slopes.draws.moments["mean"].values
    dydx = (mu[..., 3:] - mu[..., :3]) / 1e-4
    np.testing.assert_allclose(result.draws.estimates["estimate"], dydx[..., 1:] - dydx[..., :1])


def test_consecutive_comparisons(cancellation_model):
    """Compute differences of differences for successive values of x."""
    model, idata = cancellation_model
    changes = interpret.comparisons(
        model, idata, wrt={"plan": ["A", "B"]}, conditional={"x": [0, 1, 2]}
    )

    result = interpret.contrast(changes, method="consecutive")

    assert result.summary.contrast.tolist() == ["1 - 0", "2 - 1"]
    p = changes.draws.moments["mean"].values
    expected = np.diff(p[..., 3:] - p[..., :3], axis=-1)
    np.testing.assert_allclose(result.draws.estimates["estimate"], expected, atol=1e-12)


def test_joint_uncertainty(mtcars_fixture):
    """Cancel a varying intercept when the difference is constant in every draw."""
    model, idata = mtcars_fixture
    for name in idata.posterior.data_vars:
        if "hp" in name:
            idata.posterior[name].values[...] = 0
    idata.posterior["hp"].values[...] = 2
    preds = interpret.predictions(model, idata, conditional={"hp": [100, 101]})

    result = interpret.contrast(preds, method="pairwise", prob=0.9)

    assert preds.draws.estimates["estimate"].std("draw").min() > 0
    np.testing.assert_allclose(result.summary[["estimate", "lower_5.0%", "upper_95.0%"]], 2)


def test_ambiguous_profiles(cancellation_model):
    """Require an explicit grouping when multiple variables distinguish the profiles."""
    model, idata = cancellation_model
    preds = interpret.predictions(model, idata, conditional=["plan", "region"])

    with pytest.raises(ValueError, match="wrt"):
        interpret.contrast(preds, method="pairwise")
    with pytest.raises(ValueError, match="one row per level"):
        interpret.contrast(preds, method="pairwise", wrt="plan")
    with pytest.raises(ValueError, match="method"):
        interpret.contrast(preds, method="unknown", wrt="plan", by="region")


def test_named_contrasts(cancellation_model):
    """Apply several named contrasts by level within each region, allowing omitted levels."""
    model, idata = cancellation_model
    idata.posterior["region"].values[...] = 0.5
    preds = interpret.predictions(
        model, idata, conditional={"plan": ["C", "A", "B"], "region": ["south", "north"]}
    )
    method = {
        "C vs average": {"A": -0.5, "B": -0.5, "C": 1},
        "B vs A": {"B": 1, "A": -1},
    }

    result = interpret.contrast(preds, method=method, by="region")

    assert result.summary.contrast.tolist() == ["C vs average", "B vs A"] * 2
    assert result.summary.region.tolist() == ["south"] * 2 + ["north"] * 2
    p = preds.draws.moments["mean"].values
    expected = p[..., :2] - (p[..., 2:4] + p[..., 4:]) / 2
    np.testing.assert_allclose(result.draws.estimates["estimate"][..., ::2], expected)
    np.testing.assert_allclose(
        result.draws.estimates["estimate"][..., 1::2], p[..., 4:] - p[..., 2:4]
    )


@pytest.mark.parametrize(
    "method, message",
    [
        ({}, "at least one contrast"),
        ({"empty": {}}, "coefficients by level"),
        ({"unknown": {"A": -1, "D": 1}}, "Unknown levels"),
        ({"invalid": {"A": 1, "B": 1}}, "sum to zero"),
    ],
)
def test_invalid_coefficients(cancellation_model, method, message):
    """Report invalid coefficients before computing any contrasts."""
    model, idata = cancellation_model
    preds = interpret.predictions(model, idata, conditional="plan")

    with pytest.raises(ValueError, match=message):
        interpret.contrast(preds, method=method)


def test_contrast_group_order(cancellation_model):
    """Match numeric levels by value across groups with different observation orders."""
    model, idata = cancellation_model
    idata.posterior["region"].values[...] = 0.5
    preds = interpret.predictions(model, idata, prob=None)
    method = {"Change": {1: 1, 0: -1}}

    result = interpret.contrast(preds, method=method, wrt="x", by="region")

    p = preds.draws.moments["mean"].values
    assert result.summary.region.tolist() == ["south", "north"]
    np.testing.assert_allclose(result.draws.estimates["estimate"], p[..., [2, 1]] - p[..., [0, 3]])

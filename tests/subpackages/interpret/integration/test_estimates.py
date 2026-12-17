import numpy as np
import pytest
import xarray as xr

from bambi import interpret


def test_transformed_predictions(mtcars_fixture):
    """Keep transformed group means alongside the original predictions."""
    model, idata = mtcars_fixture
    original = idata.copy(deep=True)

    summary, draws = interpret.predictions(
        model, idata, average_by="am", transforms={"mpg": np.square}, prob=None
    )

    xr.testing.assert_identical(idata, original)
    estimates = draws.estimates["estimate"]
    assert estimates.dims == ("chain", "draw", "row")
    for i, am in enumerate(summary.am):
        rows = np.flatnonzero(model.data.am == am)
        expected = (draws.moments["mean"].isel(__obs__=rows) ** 2).mean("__obs__")
        np.testing.assert_allclose(estimates.isel(row=i), expected)


@pytest.mark.parametrize(
    "function, kwargs",
    [
        (interpret.predictions, {"average_by": "sex"}),
        (interpret.slopes, {"wrt": "length", "average_by": "sex"}),
        (interpret.comparisons, {"wrt": {"length": [70, 30, 50]}, "conditional": "sex"}),
        (interpret.comparisons, {"wrt": {"length": [70, 30, 50]}, "average_by": "sex"}),
    ],
)
def test_estimates_follow_summary_rows(food_choice, function, kwargs):
    """Match every response category, group and pair to its own draws and intervals."""
    model, idata = food_choice

    result = function(model, idata, target="p", prob=0.8, use_hdi=False, **kwargs)

    estimates = result.draws.estimates["estimate"]
    assert estimates.sizes["row"] == len(result.summary)
    np.testing.assert_allclose(estimates.mean(("chain", "draw")), result.summary.estimate)
    bounds = estimates.quantile([0.1, 0.9], dim=("chain", "draw"))
    np.testing.assert_allclose(bounds, result.summary[["lower_10.0%", "upper_90.0%"]].T)


@pytest.mark.parametrize("average_first", [False, True])
def test_comparison_draws(cancellation_model, average_first):
    """Store each transformed ratio after applying the requested averaging order."""
    model, idata = cancellation_model

    result = interpret.comparisons(
        model,
        idata,
        {"plan": ["A", "B"]},
        comparison="ratio",
        transforms={"cancel": np.log},
        average_by="all",
        average_first=average_first,
    )

    expected = np.log(13 / 7) if average_first else np.log(2)
    np.testing.assert_allclose(result.draws.estimates["estimate"], expected)

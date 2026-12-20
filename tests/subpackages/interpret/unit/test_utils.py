import numpy as np
import pandas as pd
import xarray as xr

from bambi.interpret.utils import summarize_draws


def test_grouped_response_levels():
    """Match sorted response levels to groups by position even with repeated index labels."""
    data = pd.DataFrame({"region": ["north", "south"]}, index=[5, 5])
    draws = xr.DataArray(
        np.arange(8).reshape(1, 2, 2, 2),
        dims=("chain", "draw", "__obs__", "choice_dim"),
        coords={"__obs__": [10, 20], "choice_dim": ["B", "A"]},
    )

    summary, estimates = summarize_draws(draws, data, prob=[], use_hdi=True, average_by="region")

    assert summary.columns.tolist() == ["choice_dim", "region", "estimate"]
    assert summary.choice_dim.tolist() == ["A", "A", "B", "B"]
    assert summary.region.tolist() == ["north", "south", "north", "south"]
    np.testing.assert_array_equal(estimates, [[[1, 3, 0, 2], [5, 7, 4, 6]]])
    np.testing.assert_array_equal(summary.estimate, [3, 5, 2, 4])

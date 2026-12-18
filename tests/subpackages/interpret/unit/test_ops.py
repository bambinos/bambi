import numpy as np
import xarray as xr

from bambi.interpret.ops import odds_ratio


def test_odds_ratio_boundaries():
    """Leave zero and infinite odds intact at the boundaries of the unit interval."""
    reference = xr.DataArray([0.5, 0.5, 0, 1, 0, 1])
    alternative = xr.DataArray([0, 1, 0.5, 0.5, 0, 1])

    result = odds_ratio(reference, alternative)

    np.testing.assert_allclose(result, [0, np.inf, np.inf, 0, np.nan, np.nan])

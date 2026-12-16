"""Predictions with named matrix terms."""

import numpy as np
import xarray as xr

import bambi as bmb


def test_matrix_term_predictions(group_data):
    """Predictions preserve column order for both main effects and interactions."""
    data = group_data.assign(y=group_data.x**2)
    formula = bmb.Formula("y ~ 0 + sensors + g:sensors", terms={"sensors": ["z", "x"]})
    model = bmb.Model(formula, data)
    model.build()
    draws = model.prior_predictive(draws=5, random_seed=67)["prior"].dataset
    new = data[["x", "g", "z"]].iloc[[3, 0, 6]].assign(extra=1)
    idata = xr.DataTree.from_dict({"posterior": draws})

    model.predict(idata, data=new)

    sensors = new[["z", "x"]].to_numpy().T
    slopes = draws.sensors.values
    difference = draws["g:sensors"].sel(g_dim_reduced="b").values
    expected = slopes @ sensors + (difference @ sensors) * (new.g == "b").to_numpy()
    np.testing.assert_allclose(idata.predictions["mu"], expected)

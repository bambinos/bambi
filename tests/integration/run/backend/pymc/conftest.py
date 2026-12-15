import numpy as np
import pandas as pd
import pytest
import xarray as xr

import bambi as bmb


@pytest.fixture(
    scope="module",
    params=[
        pytest.param((None, True), id="estimated-sigma-centered"),
        pytest.param((1, False), id="fixed-sigma-uncentered"),
    ],
)
def _gaussian_draws(request):
    data = pd.DataFrame({"x": [-1.0, 0.0, 1.0, 2.0], "y": [0.2, -0.5, 1.1, 0.7]})
    sigma, center = request.param

    priors = {"sigma": sigma} if sigma is not None else None
    model = bmb.Model("y ~ x", data, priors=priors, center_predictors=center)
    model.build()

    dims = ("chain", "draw")
    intercept = np.linspace(-0.5, 0.5, 20)[None, :]
    slope = np.linspace(0.25, 1.25, 20)[None, :]
    posterior = xr.Dataset({"Intercept": (dims, intercept), "x": (dims, slope)})
    if sigma is None:
        posterior["sigma"] = (dims, np.linspace(0.5, 1.5, 20)[None, :])

    diagnostics = xr.Dataset({"diverging": (dims, np.zeros((1, 20), dtype=bool))})
    coords = {"chain": [3], "draw": np.arange(10, 50, 2)}
    posterior = posterior.assign_coords(coords)
    diagnostics = diagnostics.assign_coords(coords)
    constants = xr.Dataset({"sigma": sigma}) if sigma is not None else xr.Dataset()
    draws = xr.DataTree.from_dict(
        {"posterior": posterior, "sample_stats": diagnostics, "constant_data": constants}
    )
    return model, draws


@pytest.fixture
def gaussian_draws(_gaussian_draws):
    model, draws = _gaussian_draws
    return model, draws.copy(deep=True)


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(("y ~ x + category", "gaussian"), id="gaussian-common"),
        pytest.param(("y ~ x + category + (1 + x | group)", "gaussian"), id="gaussian-group"),
        pytest.param(("choice ~ x + category", "categorical"), id="categorical"),
    ],
)
def _built_model_draws(request):
    formula, family = request.param
    data = pd.DataFrame(
        {
            "y": [0.2, 0.5, 0.3, 0.8, 0.4, 0.7],
            "x": [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5],
            "category": pd.Categorical(["a", "b"] * 3),
            "group": ["g1", "g1", "g2", "g2", "g3", "g3"],
            "choice": pd.Categorical(["one", "two", "three"] * 2),
        }
    )
    model = bmb.Model(formula, data, family=family)
    model.build()
    prior = model.prior_predictive(draws=4, omit_offsets=True, random_seed=1234)
    # These checks only need draws, so use the prior without fitting the model.
    idata = xr.DataTree.from_dict({"posterior": prior["prior"].dataset})
    return model, idata


@pytest.fixture
def built_model_draws(_built_model_draws):
    model, idata = _built_model_draws
    return model, idata.copy(deep=True)

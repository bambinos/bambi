"""Prior draws with shared parameters."""

import numpy as np
import pytest
import xarray as xr
from scipy.stats import norm

import bambi as bmb


def test_shared_scalar_hyperparameter(group_data):
    """Both slopes use the same scalar scale in each draw of the log prior."""
    scale = bmb.Param("tau")
    priors = {
        "tau": bmb.Prior("HalfNormal", sigma=1),
        "x": bmb.Prior("Normal", mu=0, sigma=scale),
        "z": bmb.Prior("Normal", mu=0, sigma=scale),
    }
    data = group_data.assign(y=group_data.x + group_data.z)
    model = bmb.Model("y ~ 0 + x + z", data, priors=priors)
    model.build()
    draws = model.prior_predictive(draws=10, random_seed=42)["prior"].dataset
    idata = xr.DataTree.from_dict({"posterior": draws})

    model.compute_log_prior(idata)

    assert draws.tau.dims == ("chain", "draw")
    for name in ("x", "z"):
        expected = norm.logpdf(draws[name], scale=draws.tau)
        np.testing.assert_allclose(idata["log_prior"][name], expected)


def test_vector_hyperparameter_coordinates(group_data):
    """The hyperparameter and the categorical term retain their own coordinates."""
    priors = {
        "locations": bmb.Prior("Normal", mu=[0, 0.1, 0.2], sigma=1),
        "c": bmb.Prior("Normal", mu=bmb.Param("locations"), sigma=1),
    }
    model = bmb.Model("z ~ 0 + c", group_data, priors=priors)
    model.build()

    draws = model.prior_predictive(draws=5, random_seed=42)["prior"].dataset

    assert draws.locations.dims == ("chain", "draw", "locations_dim")
    assert draws.c.dims == ("chain", "draw", "c_dim")
    np.testing.assert_array_equal(draws.locations_dim, [0, 1, 2])
    np.testing.assert_array_equal(draws.c_dim, ["a", "b", "c"])


@pytest.mark.parametrize("sparse", [False, True])
def test_parameter_for_new_groups(group_data, monkeypatch, sparse):
    """Doubling the shared scale doubles the predicted effects for new groups."""
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse)
    priors = {
        "1|g": bmb.Prior("Normal", mu=0, sigma=bmb.Param("tau")),
        "tau": bmb.Prior("HalfNormal", sigma=1),
    }
    model = bmb.Model("z ~ 0 + (1|g)", group_data, priors=priors)
    model.set_alias({"tau": "scale"})
    model.build()
    draws = model.prior_predictive(draws=8, random_seed=42)["prior"].dataset
    idata = xr.DataTree.from_dict({"posterior": draws})
    new = group_data.iloc[:2].assign(g="new")

    first = model.predict(idata, data=new, random_seed=42, inplace=False)
    idata["posterior"]["scale"] *= 2
    second = model.predict(idata, data=new, random_seed=42, inplace=False)

    np.testing.assert_allclose(second["predictions"]["mu"], first["predictions"]["mu"] * 2)

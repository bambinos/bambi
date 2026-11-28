import bambi as bmb
import pandas as pd
import numpy as np
from tests.helpers import linear_data
import xarray as xr


def golf_parameter_values(draws, data):
    distance = xr.DataArray(data.distance.to_numpy(), dims="__obs__")
    attempts = xr.DataArray(data.attempts.to_numpy(), dims="__obs__")
    p_distance = draws.p_distance_Intercept + draws.p_distance_distance * distance
    mu = draws.p_angle * p_distance
    sigma = np.sqrt(mu * (1 - mu) / attempts + draws.sigma_y**2)
    return mu, sigma


def nonlinear_auxiliary_data():
    x = np.linspace(-1, 1, 12)
    return pd.DataFrame({"y": 1 + x, "x": x, "z": x**2, "group": np.repeat(["a", "b", "c"], 4)})


def nonlinear_auxiliary_formula(groups=False):
    suffix = " + (1 | group)" if groups else ""
    additionals = ["sigma ~ z" + suffix]
    if groups:
        additionals.insert(0, "a ~ 1" + suffix)
    return bmb.Formula("y ~ a * x", *additionals, nlpars=("a",))


def ordinal_nonlinear_data():
    return pd.DataFrame(
        {
            "y": pd.Categorical(
                ["low", "mid", "high", "low", "mid", "high"],
                categories=["low", "mid", "high"],
                ordered=True,
            ),
            "x": [-1.0, -0.4, 0.0, 0.2, 0.7, 1.3],
            "z": [0.0, 1.0, 0.2, -0.4, 0.3, 1.1],
        }
    )


def vector_parent_data():
    data = linear_data(6)
    data["y"] = pd.Categorical(
        ["middle", "last", "first"] * 2, categories=["middle", "first", "last"], ordered=True
    )
    data["c1"] = [1, 2, 0, 3, 1, 2]
    data["c2"] = [2, 0, 3, 1, 2, 1]
    data["c3"] = [1, 2, 1, 0, 1, 1]
    data["n"] = data[["c1", "c2", "c3"]].sum(axis=1)
    data["group"] = ["g", "h"] * 3
    return data


def nonlinear_alias_model(groups=False, auxiliary=True, bare=False, noncentered=True):
    x = np.linspace(-1, 1, 12)
    data = pd.DataFrame({"y": 1 + x, "x": x, "z": x**2, "g": np.repeat(["u", "v", "w"], 4)})
    suffix = " + (1 | g)" if groups else ""
    formulas = ["y ~ a" if bare else "y ~ a * x"]
    if groups:
        formulas.append("a ~ 1" + suffix)
    if auxiliary:
        formulas.append("sigma ~ z" + suffix)
    return bmb.Model(
        bmb.Formula(*formulas, nlpars=("a",)),
        data,
        center_predictors=False,
        noncentered=noncentered,
    )


def _hyper_normal(**kwargs):
    return bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1), **kwargs)

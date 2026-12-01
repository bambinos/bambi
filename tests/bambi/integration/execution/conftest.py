import xarray as xr
import pytest
import bambi as bmb
import numpy as np
import pandas as pd


@pytest.fixture
def nonlinear_parameter_dag_model():
    data = pd.DataFrame(
        {
            "distance": [0.0, 0.5, 1.0, 1.5],
            "attempts": [20, 40, 80, 160],
            "success_rate": [0.42, 0.38, 0.33, 0.29],
        }
    )
    formula = bmb.Formula(
        "success_rate ~ p_angle * p_distance",
        "sigma ~ 0.5 * log(mu * (1 - mu) / attempts + sigma_y ** 2)",
        "p_distance ~ 1 + distance",
        nlpars=("p_angle", "p_distance", "sigma_y"),
    )
    model = bmb.Model(formula, data, center_predictors=False)
    model.build()
    return model


@pytest.fixture
def nonlinear_parameter_dag_draws():
    return xr.Dataset(
        {
            "p_angle": (("chain", "draw"), [[0.8, 0.7]]),
            "p_distance_Intercept": (("chain", "draw"), [[0.55, 0.65]]),
            "p_distance_distance": (("chain", "draw"), [[-0.08, -0.12]]),
            "sigma_y": (("chain", "draw"), [[0.03, 0.05]]),
        }
    )


@pytest.fixture
def nonlinear_exponential_model():
    data = pd.DataFrame(
        {"x": [0.0, 0.5, 1.5, 3.0], "z": [-1.0, 0.0, 0.5, 2.0], "y": [2.0, 1.5, 1.0, 0.8]}
    )
    formula = bmb.Formula("y ~ a + b * exp(-k * x)", "a ~ 1 + z", nlpars=("a", "b", "k"))
    model = bmb.Model(
        formula,
        data,
        priors={
            "a": {
                "Intercept": bmb.Prior("Normal", mu=0, sigma=2),
                "z": bmb.Prior("Normal", mu=0, sigma=1),
            },
            "b": bmb.Prior("Normal", mu=1, sigma=2),
            "k": bmb.Prior("LogNormal", mu=0, sigma=0.5),
            "sigma": bmb.Prior("HalfNormal", sigma=1),
        },
        center_predictors=False,
    )
    model.build()
    return model

from unittest.mock import patch

import matplotlib
import numpy as np
import pandas as pd
import pytest
from pymc.testing import mock_sample

import bambi as bmb

from tests.helpers import DATA_DIR

matplotlib.use("Agg")


@pytest.fixture(scope="session")
def _integer_data_fixture():
    """Model with an integer predictor"""
    rng = np.random.default_rng(121195)
    n = 100
    x_int = rng.integers(0, 10, size=n)
    x_float = rng.normal(size=n)
    y = 2.0 + 0.5 * x_int + 1.5 * x_float + rng.normal(scale=0.5, size=n)
    data = pd.DataFrame({"x_int": x_int, "x_float": x_float, "y": y})
    model = bmb.Model("y ~ x_int + x_float", data)
    with patch("pymc.sample", mock_sample):
        idata = model.fit(draws=16, chains=2, random_seed=1234)
    return model, idata


@pytest.fixture
def integer_data_fixture(_integer_data_fixture):
    model, idata = _integer_data_fixture
    return model, idata.copy(deep=True)


@pytest.fixture
def boolean_data_fixture(mock_pymc_sample):
    """Model with a boolean predictor and the mean fixed at 1 + 2 * x + 1.5 * treated."""
    data = pd.DataFrame(
        {
            "x": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "treated": [False, True, False, False, True, False],
            "y": [1.1, 4.4, 5.1, 7.0, 10.6, 11.0],
        }
    )
    model = bmb.Model("y ~ x + treated", data, center_predictors=False)
    idata = model.fit(draws=4, chains=2, random_seed=1234)
    posterior = idata.posterior.to_dataset().copy(deep=True)
    for name, value in {"Intercept": 1.0, "x": 2.0, "treated": 1.5}.items():
        posterior[name] = posterior[name] * 0 + value
    idata["posterior"] = posterior
    return model, idata


@pytest.fixture
def cancellation_model(mock_pymc_sample):
    """Give plans A and B cancellation probabilities (0.2, 0.5) and (0.5, 0.8)."""
    data = pd.DataFrame(
        {
            "cancel": [0, 1, 1, 0],
            "plan": pd.Categorical(["A", "B", "C", "A"]),
            "region": pd.Categorical(["south", "north", "south", "north"]),
            "x": [0, 1, 1, 0],
        },
        index=[5, 3, 5, 5],
    )
    model = bmb.Model("cancel ~ plan + region + x", data, family="bernoulli")
    idata = model.fit(chains=2, draws=10, random_seed=42).copy(deep=True)
    idata.posterior["Intercept"].values[...] = -np.log(4)
    idata.posterior["plan"].values[...] = np.log([4, 16])
    idata.posterior["x"].values[...] = np.log(4)
    idata.posterior["region"].values[...] = 0
    return model, idata


@pytest.fixture
def nonlinear_interpret_fixture(mock_pymc_sample):
    data = pd.DataFrame(
        {
            "x": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5],
            "z": [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5],
            "y": [1.8, 1.5, 1.3, 1.2, 1.1, 1.0],
        }
    )
    formula = bmb.Formula(
        "y ~ a + b * exp(-x)",
        "a ~ 1 + z",
        nlpars=("a", "b"),
    )
    priors = {
        "a": {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "z": bmb.Prior("Normal", mu=0, sigma=1),
        },
        "b": bmb.Prior("Normal", mu=0, sigma=1),
    }
    model = bmb.Model(formula, data, priors=priors, center_predictors=False)
    idata = model.fit(draws=4, chains=2, random_seed=1234)
    posterior = idata.posterior.to_dataset().copy(deep=True)
    # Fix the response surface to 1 + 0.4 * z + 2 * exp(-x) for every draw.
    for name, value in {"a_Intercept": 1.0, "a_z": 0.4, "b": 2.0}.items():
        posterior[name] = posterior[name] * 0 + value
    idata["posterior"] = posterior
    return model, idata


@pytest.fixture(scope="session")
def _mtcars_fixture():
    """Model with common level effects only"""
    data = pd.read_csv(DATA_DIR / "mtcars.csv")
    data["am"] = pd.Categorical(data["am"], categories=[0, 1], ordered=True)
    model = bmb.Model("mpg ~ hp * drat * am", data)
    with patch("pymc.sample", mock_sample):
        idata = model.fit(draws=16, chains=2, random_seed=1234)
    return model, idata


@pytest.fixture(scope="session")
def _sleep_study():
    """Mixed-effects model with group-specific effects.

    Fitted on a subset of subjects so that the full dataset (set as model.data
    after fitting) contains unseen groups, enabling tests for new-group handling.
    """
    data = pd.read_csv(DATA_DIR / "sleepstudy.csv")
    # Fit on a subset; keep 308, 335, 352, 372 (used in explicit-value tests)
    train_subjects = [308, 309, 310, 330, 331, 332, 333, 334, 335, 337, 352, 372]
    train = data[data["Subject"].isin(train_subjects)].copy()
    model = bmb.Model("Reaction ~ Days + (Days | Subject)", train)
    with patch("pymc.sample", mock_sample):
        idata = model.fit(draws=16, chains=2, random_seed=1234)
    # Expose full dataset so default grids include unseen subjects
    model.data = data
    return model, idata


@pytest.fixture(scope="session")
def _food_choice():
    """Categorical family model with multiple response categories"""
    rng = np.random.default_rng(121195)
    n = 200
    data = pd.DataFrame(
        {
            "length": rng.normal(50, 10, size=n),
            "sex": rng.choice(["male", "female"], size=n),
            "choice": rng.choice(["fish", "invertebrate", "other"], size=n),
        }
    )
    model = bmb.Model("choice ~ length + sex", data, family="categorical")
    with patch("pymc.sample", mock_sample):
        idata = model.fit(draws=16, chains=2, random_seed=1234)
    return model, idata


@pytest.fixture
def mtcars_fixture(_mtcars_fixture):
    model, idata = _mtcars_fixture
    return model, idata.copy(deep=True)


@pytest.fixture
def sleep_study(_sleep_study):
    model, idata = _sleep_study
    return model, idata.copy(deep=True)


@pytest.fixture
def food_choice(_food_choice):
    model, idata = _food_choice
    return model, idata.copy(deep=True)

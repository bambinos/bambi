from unittest.mock import patch
from pymc.testing import mock_sample
import pytest
import bambi as bmb
import numpy as np
import pandas as pd


# NOTE: scope is session so we fit it once per session.
@pytest.fixture(scope="session")
def _mtcars_fixture():
    """Model with common level effects only"""
    data = bmb.load_data("mtcars")
    data["am"] = pd.Categorical(data["am"], categories=[0, 1], ordered=True)
    model = bmb.Model("mpg ~ hp * drat * am", data)
    with patch("pymc.sample", mock_sample):
        idata = model.fit(tune=500, draws=500, chains=2, random_seed=1234)
    return model, idata


@pytest.fixture(scope="session")
def _sleep_study():
    """Mixed-effects model with group-specific effects.

    Fitted on a subset of subjects so that the full dataset (set as model.data
    after fitting) contains unseen groups, enabling tests for new-group handling.
    """
    data = bmb.load_data("sleepstudy")
    # Fit on a subset; keep 308, 335, 352, 372 (used in explicit-value tests)
    train_subjects = [308, 309, 310, 330, 331, 332, 333, 334, 335, 337, 352, 372]
    train = data[data["Subject"].isin(train_subjects)].copy()
    model = bmb.Model("Reaction ~ Days + (Days | Subject)", train)
    with patch("pymc.sample", mock_sample):
        idata = model.fit(tune=500, draws=500, chains=2, random_seed=1234)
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
        idata = model.fit(tune=500, draws=500, chains=2, random_seed=1234)
    return model, idata


@pytest.fixture(scope="session")
def _formulae_transform():
    """Model with a formula-level transformation (np.exp)"""
    rng = np.random.default_rng(121195)
    n = 100
    data = pd.DataFrame(
        {
            "x1": rng.choice(["a", "b", "c"], size=n),
            "x2": rng.normal(size=n),
            "y": rng.normal(size=n),
        }
    )
    model = bmb.Model("y ~ np.exp(x2) + x1", data)
    with patch("pymc.sample", mock_sample):
        idata = model.fit(tune=500, draws=500, chains=2, random_seed=1234)
    return model, idata


@pytest.fixture(scope="session")
def _nonformulae_transform():
    """Model with a pre-transformed predictor column"""
    rng = np.random.default_rng(121195)
    n = 100
    raw = rng.uniform(0.1, 10, size=n)
    data = pd.DataFrame(
        {
            "x1": np.log(raw),
            "y": rng.normal(size=n),
        }
    )
    model = bmb.Model("y ~ x1", data)
    with patch("pymc.sample", mock_sample):
        idata = model.fit(tune=500, draws=500, chains=2, random_seed=1234)
    return model, idata


@pytest.fixture(scope="session")
def _distributional_fixture():
    """Distributional model (gamma family with alpha submodel)"""
    rng = np.random.default_rng(121195)
    n = 200
    x = rng.uniform(-1.5, 1.5, n)
    shape = np.exp(0.3 + x * 0.5 + rng.normal(scale=0.1, size=n))
    y = rng.gamma(shape, np.exp(0.5 + 1.1 * x) / shape, n)
    data = pd.DataFrame({"x": x, "y": y})
    formula = bmb.Formula("y ~ x", "alpha ~ x")
    model = bmb.Model(formula, data, family="gamma")
    with patch("pymc.sample", mock_sample):
        idata = model.fit(tune=500, draws=500, chains=2, random_seed=1234)
    return model, idata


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
        idata = model.fit(tune=500, draws=500, chains=2, random_seed=1234)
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


@pytest.fixture
def formulae_transform(_formulae_transform):
    model, idata = _formulae_transform
    return model, idata.copy(deep=True)


@pytest.fixture
def nonformulae_transform(_nonformulae_transform):
    model, idata = _nonformulae_transform
    return model, idata.copy(deep=True)


@pytest.fixture
def distributional_fixture(_distributional_fixture):
    model, idata = _distributional_fixture
    return model, idata.copy(deep=True)


@pytest.fixture
def integer_data_fixture(_integer_data_fixture):
    model, idata = _integer_data_fixture
    return model, idata.copy(deep=True)

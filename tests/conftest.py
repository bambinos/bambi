from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import preliz as pz
import pytest

import bambi as bmb
from pymc.testing import mock_sample, mock_sample_setup_and_teardown
from tests.helpers import DATA_DIR

mock_pymc_sample = pytest.fixture(scope="function")(mock_sample_setup_and_teardown)

RANDOM_SEED = sum(map(ord, "Test smooths"))


@pytest.fixture(scope="function")
def data_diabetes():
    data = pd.read_csv(Path(__file__).parent / "data" / "diabetes.txt", sep="\t")
    data["age_grp"] = 0
    data.loc[data["AGE"] > 40, "age_grp"] = 1
    data.loc[data["AGE"] > 60, "age_grp"] = 2
    return data


@pytest.fixture
def smooth_data():
    x = np.linspace(0, 5, 40)
    eps = pz.Normal(mu=0, sigma=0.1).rvs(len(x), random_state=RANDOM_SEED)
    return pd.DataFrame({"x": x, "y": np.sin(6 * x) + eps})


@pytest.fixture
def grouped_smooth_data():
    x = np.concatenate([np.linspace(-i, i + 1, 30 + i) for i in range(3)])
    group = np.repeat(["a", "b", "c"], [30, 31, 32])
    eps = pz.Normal(mu=0, sigma=0.05).rvs(len(x), random_state=RANDOM_SEED)
    return pd.DataFrame(
        {
            "x": x,
            "y": np.sin(3 * x) + eps,
            "group": pd.Categorical(group, categories=["c", "a", "b"], ordered=True),
        }
    ).sample(frac=1, random_state=RANDOM_SEED)


@pytest.fixture(scope="module")
def data_1d_multiple_groups():
    return pd.read_csv(DATA_DIR / "gam_data.csv")


@pytest.fixture(scope="function")
def data_beetle():
    return pd.DataFrame(
        {
            "x": np.array([1.6907, 1.7242, 1.7552, 1.7842, 1.8113, 1.8369, 1.8610, 1.8839]),
            "n": np.array([59, 60, 62, 56, 63, 59, 62, 60]),
            "y": np.array([6, 13, 18, 28, 52, 53, 61, 60]),
        }
    )


@pytest.fixture
def nonlinear_interpret_model():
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
    return model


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

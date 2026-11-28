import numpy as np
import pytest
import pandas as pd
import preliz as pz
import pathlib

RANDOM_SEED = sum(map(ord, "Test smooths"))


@pytest.fixture(scope="function")
def data_diabetes():
    data = pd.read_csv(pathlib.Path(__file__).parent / "data" / "diabetes.txt", sep="\t")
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

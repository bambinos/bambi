import bambi as bmb
import numpy as np
import pandas as pd
from tests.helpers import DATA_DIR
import pytest


@pytest.fixture
def nonlinear_ownership_data():
    return pd.DataFrame({"y": [0.2, 0.3, 0.4], "x": [1.0, 2.0, 3.0], "z": [0.0, 0.5, 1.0]})


@pytest.fixture(scope="module")
def data_1d_single_group():
    rng = np.random.default_rng(seed=121195)
    size = 100
    b, sigma = 5, 1.5
    x = np.linspace(0, 10, size)
    y = b * np.sin(x / 1.75) + rng.normal(scale=sigma, size=size)
    return pd.DataFrame({"x": x, "y": y})


@pytest.fixture
def data_n100():
    size = 100
    rng = np.random.default_rng(121195)
    data = pd.DataFrame(
        {
            "b1": rng.binomial(n=1, p=0.5, size=size),
            "n1": rng.poisson(lam=2, size=size),
            "n2": rng.poisson(lam=2, size=size),
            "y1": rng.normal(size=size),
            "y2": rng.normal(size=size),
            "y3": rng.normal(size=size),
            "cat2": rng.choice(["a", "b"], size=size),
            "cat4": rng.choice(list("MNOP"), size=size),
            "cat5": rng.choice(list("FGHIJK"), size=size),
        }
    )
    return data


@pytest.fixture(scope="module")
def cat_response_cat_preds_data():
    data = pd.read_csv(DATA_DIR / "categorical_family_categorical_predictor.csv")
    return data


@pytest.fixture(scope="module")
def zi_count_data():
    rng = np.random.default_rng(1234)
    n1, n2 = 30, 70
    y = np.concatenate([np.zeros(n1), rng.poisson(3, size=n2)])
    x = np.concatenate(
        [rng.normal(loc=-1, scale=0.25, size=n1), rng.normal(loc=0.5, scale=0.5, size=n2)]
    )
    return pd.DataFrame({"x": x, "y": y})


@pytest.fixture(scope="module")
def zi_bounded_count_data():
    rng = np.random.default_rng(1234)
    n1, n2 = 40, 60
    y = np.concatenate([np.zeros(n1), rng.binomial(n=30, p=0.6, size=n2)])
    x = np.concatenate(
        [rng.normal(loc=-1, scale=0.25, size=n1), rng.normal(loc=0.5, scale=0.5, size=n2)]
    )
    return pd.DataFrame({"x": x, "y": y})


@pytest.fixture(scope="module")
def zi_continuous_data():
    rng = np.random.default_rng(1234)
    n1, n2 = 40, 60
    y = np.concatenate([np.zeros(n1), rng.gamma(shape=2, scale=3, size=n2)])
    x = np.concatenate(
        [rng.normal(loc=-1, scale=0.25, size=n1), rng.normal(loc=0.5, scale=0.5, size=n2)]
    )
    return pd.DataFrame({"x": x, "y": y})


@pytest.fixture(scope="module")
def truncated_data():
    rng = np.random.default_rng(12345)
    slope, intercept, sigma, N = 1, 0, 2, 200
    x = rng.uniform(-10, 10, N)
    y = rng.normal(loc=slope * x + intercept, scale=sigma)
    bounds = [-5, 5]
    keep = (y >= bounds[0]) & (y <= bounds[1])
    xt = x[keep]
    yt = y[keep]

    return pd.DataFrame({"x": xt, "y": yt})


@pytest.fixture
def model():
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [0.0, 1.0, 2.0], "z": [0.0, 0.0, 1.0]})
    return bmb.Model("y ~ x + z", data)


@pytest.fixture
def count_data():
    return pd.DataFrame(
        {
            "y1": [1, 2, 3],
            "y2": [3, 4, 3],
            "x1": [0.0, 1.0, 2.0],
            "x2": [2.0, 1.0, 0.0],
        }
    )


@pytest.fixture(scope="function")
def data_random_n100():
    size = 100
    rng = np.random.default_rng(121195)

    data = pd.DataFrame(
        {
            "continuous1": rng.normal(size=size),
            "continuous2": rng.normal(size=size),
            "continuous3": rng.normal(size=size),
            "binary_num": rng.binomial(n=1, p=0.5, size=size),
            "binary_cat": rng.choice(["a", "b"], size=size),
            "count1": rng.poisson(lam=2, size=size),
            "count2": 1 + rng.poisson(lam=3, size=size),
            "categorical1": rng.choice(list("MNOP"), size=size),
            "categorical2": rng.choice(list("FGHIJK"), size=size),
        }
    )
    return data


@pytest.fixture(scope="function")
def data_anes():
    return bmb.load_data("ANES")


@pytest.fixture(scope="function")
def data_crossed():
    """
    Group specific effects:
    10 subjects, 12 items, 5 sites
    Subjects crossed with items, nested in sites
    Items crossed with sites

    Common effects:
    A continuous predictor, a numeric dummy, and a three-level category
    (levels a,b,c)

    Structure:
    Subjects nested in dummy (e.g., gender), crossed with threecats
    Items crossed with dummy, nested in threecats
    Sites partially crossed with dummy (4/5 see a single dummy, 1/5 sees both
    dummies)
    Sites crossed with threecats
    """
    data = pd.read_csv(DATA_DIR / "crossed_random.csv")
    data["subj"] = data["subj"].astype(str)
    data["fourcats"] = sum([[x] * 10 for x in ["a", "b", "c", "d"]], list()) * 3
    return data


@pytest.fixture(scope="function")
def data_gasoline():
    return pd.read_csv(DATA_DIR / "gasoline.csv")


@pytest.fixture(scope="function")
def data_inhaler():
    data = pd.read_csv(DATA_DIR / "inhaler.csv")
    data["rating"] = pd.Categorical(data["rating"], categories=[1, 2, 3, 4])
    return data


@pytest.fixture(scope="function")
def data_kidney():
    data = bmb.load_data("kidney")
    data["status"] = np.where(data["censored"] == 0, "none", "right")
    return data


@pytest.fixture(scope="function")
def data_multinomial(data_inhaler):
    df = data_inhaler.groupby(["treat", "carry", "rating"], as_index=False).size()
    df = pd.pivot_table(
        df, values="size", columns="rating", index=["treat", "carry"], fill_value=0
    ).reset_index()
    df.columns = ["treat", "carry", "y1", "y2", "y3", "y4"]
    return df


@pytest.fixture(scope="function")
def data_sleepstudy():
    return bmb.load_data("sleepstudy")


@pytest.fixture(scope="module")
def data_2d_multiple_groups():
    return pd.read_csv(DATA_DIR / "hsgp_2d_multiple_groups.csv")


@pytest.fixture(scope="module")
def zero_one_data():
    rng = np.random.default_rng(1234)
    x = rng.normal(size=100)
    mu = 1 / (1 + np.exp(-0.5 * x))
    y = rng.beta(mu * 10, (1 - mu) * 10)
    y[:10] = 0
    y[10:25] = 1
    return pd.DataFrame({"y": y, "x": x, "w": rng.uniform(0.5, 1.5, size=100)})

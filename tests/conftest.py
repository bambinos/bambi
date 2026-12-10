import numpy as np
import pandas as pd
import pytest
from pymc.testing import mock_sample_setup_and_teardown

from tests.helpers import DATA_DIR

mock_pymc_sample = pytest.fixture(scope="function")(mock_sample_setup_and_teardown)

RANDOM_SEED = 1229


@pytest.fixture(scope="module")
def data_1d_multiple_groups():
    return pd.read_csv(DATA_DIR / "gam_data.csv")


@pytest.fixture
def smooth_data():
    x = np.linspace(0, 5, 40)
    eps = np.random.default_rng(RANDOM_SEED).normal(scale=0.1, size=len(x))
    return pd.DataFrame({"x": x, "y": np.sin(6 * x) + eps})


@pytest.fixture
def grouped_smooth_data():
    x = np.concatenate([np.linspace(-i, i + 1, 30 + i) for i in range(3)])
    group = np.repeat(["a", "b", "c"], [30, 31, 32])
    eps = np.random.default_rng(RANDOM_SEED).normal(scale=0.05, size=len(x))
    return pd.DataFrame(
        {
            "x": x,
            "y": np.sin(3 * x) + eps,
            "group": pd.Categorical(group, categories=["c", "a", "b"], ordered=True),
        }
    ).sample(frac=1, random_state=RANDOM_SEED)


@pytest.fixture(scope="module")
def body_fat():
    return pd.read_csv(DATA_DIR / "body_fat.csv")


@pytest.fixture(scope="module")
def mtcars():
    return pd.read_csv(DATA_DIR / "mtcars.csv")


@pytest.fixture(scope="module")
def crossed_factorial_data():
    subjects = ["s1", "s2", "s3", "s4"]
    targets = ["t1", "t2", "t3", "t4"]
    data = pd.MultiIndex.from_product(
        [subjects, targets, ["gun", "nogun"]], names=["subject", "target", "object"]
    ).to_frame(index=False)
    data["race"] = np.where(data["target"].isin(["t1", "t2"]), "black", "white")

    rng = np.random.default_rng(RANDOM_SEED)
    subject_effect = data["subject"].map(dict(zip(subjects, rng.normal(0, 0.12, len(subjects)))))
    target_effect = data["target"].map(dict(zip(targets, rng.normal(0, 0.08, len(targets)))))
    gun = data["object"].eq("gun")
    black = data["race"].eq("black")
    noise = rng.normal(0, 0.1, len(data))
    data["rate"] = 2 + 0.2 * gun + 0.1 * (gun & black) + subject_effect + target_effect + noise
    data.loc[0, "rate"] = np.nan
    return data


@pytest.fixture(scope="module")
def bmi():
    return pd.DataFrame(
        {
            "age": [3.0, 5.0, 7.0, 9.0, 11.0, 12.0, 13.0, 15.0, 16.0, 17.0, 19.0, 20.0],
            "bmi": [14.2, 15.4, 16.1, 15.8, 17.9, 19.2, 18.7, 21.5, 24.2, 22.8, 31.6, 36.1],
        }
    )


@pytest.fixture(scope="module")
def sleepstudy():
    return pd.read_csv(DATA_DIR / "sleepstudy.csv")


@pytest.fixture(scope="module")
def rrr_long():
    # Participants see both stimuli, which appear in both studies.
    return pd.DataFrame(
        [
            (1, 0.0, 0.0, 24, 0, "first", 3.0),
            (1, 0.0, 0.0, 24, 0, "second", 4.0),
            (2, 1.0, 1.0, 29, 0, "first", 7.0),
            (2, 1.0, 1.0, 29, 0, "second", 6.0),
            (3, 0.0, 1.0, 35, 1, "first", 5.0),
            (3, 0.0, 1.0, 35, 1, "second", 3.5),
            (4, 1.0, 0.0, 42, 1, "first", 6.0),
            (4, 1.0, 0.0, 42, 1, "second", 8.0),
            (1, 0.0, 0.0, 24, 0, "first", np.nan),
            (2, 1.0, 1.0, np.nan, 0, "second", 5.0),
            (3, 0.0, np.nan, 35, 1, "first", 4.5),
        ],
        columns=["uid", "condition", "gender", "age", "study", "stimulus", "value"],
    )


@pytest.fixture(scope="module")
def mcycle():
    return pd.read_csv(DATA_DIR / "mcycle.csv")


@pytest.fixture(scope="module")
def weather_smooth():
    return pd.read_csv(DATA_DIR / "weather_smooth.csv")


@pytest.fixture(scope="module")
def data_2d_single_group():
    x, y = np.meshgrid(np.linspace(0, 10, 6), np.linspace(0, 8, 5))
    rng = np.random.default_rng(RANDOM_SEED)
    outcome = np.sin(x / 2) + np.cos(y / 3) + rng.normal(0, 0.2, x.shape)
    return pd.DataFrame({"x": x.ravel(), "y": y.ravel(), "outcome": outcome.ravel()})


@pytest.fixture(scope="module")
def diabetes():
    rng = np.random.default_rng(RANDOM_SEED)
    data = pd.DataFrame(
        rng.normal(size=(12, 8)), columns=["BP", "S1", "S2", "S3", "S4", "S5", "S6", "Y"]
    )
    data["S1"] *= 20
    return data.assign(AGE=np.tile([30, 50, 70], 4), BMI=np.repeat([20.0, 23.0, 27.0, 31.0], 3))


@pytest.fixture(scope="module")
def puromycin():
    return pd.read_csv(DATA_DIR / "puromycin.csv")


@pytest.fixture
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


@pytest.fixture
def data_inhaler():
    data = pd.read_csv(DATA_DIR / "inhaler.csv")
    data["rating"] = pd.Categorical(data["rating"], categories=[1, 2, 3, 4])
    return data


@pytest.fixture(scope="module")
def data_2d_multiple_groups(data_2d_single_group):
    data = data_2d_single_group
    return pd.concat(
        [
            data.assign(group="A"),
            data.assign(x=data["x"] * 0.75 + 1, outcome=data["outcome"] + 0.5, group="B"),
            data.assign(y=data["y"] * 0.5 - 1, outcome=data["outcome"] - 0.5, group="C"),
        ],
        ignore_index=True,
    )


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
def zero_one_data():
    rng = np.random.default_rng(1234)
    x = rng.normal(size=100)
    mu = 1 / (1 + np.exp(-0.5 * x))
    y = rng.beta(mu * 10, (1 - mu) * 10)
    y[:10] = 0
    y[10:25] = 1
    return pd.DataFrame({"y": y, "x": x, "w": rng.uniform(0.5, 1.5, size=100)})


@pytest.fixture
def binomial_counts(data_n100):
    successes = data_n100["n1"]
    trials = successes + data_n100["n2"] + 1
    return data_n100.assign(successes=successes, trials=trials)


@pytest.fixture
def binomial_dose_by_site():
    return pd.DataFrame(
        {
            "dose": [-2.0, -2.0, 0.0, 0.0, 2.0, 2.0],
            "site": ["a", "b"] * 3,
            "successes": [1, 2, 3, 4, 6, 7],
            "trials": [6, 7, 7, 8, 8, 9],
        }
    )


@pytest.fixture
def positive_response(data_n100):
    return data_n100.assign(y1=np.exp(data_n100["y1"]))


@pytest.fixture
def nonnegative_response(positive_response):
    y = positive_response["y1"].where(positive_response["b1"] == 1, 0.0)
    return positive_response.assign(y1=y)


@pytest.fixture(scope="module")
def bounded_beta_data(zero_one_data):
    rng = np.random.default_rng(42)
    return zero_one_data.assign(z=rng.normal(size=len(zero_one_data)))


@pytest.fixture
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


@pytest.fixture
def event_times_with_cure(positive_response):
    time = positive_response["y1"].where(positive_response["b1"] == 1, np.inf)
    return positive_response.assign(y1=time)


@pytest.fixture
def proportion_response(data_n100):
    y = 1 / (1 + np.exp(-data_n100["y1"]))
    return data_n100.assign(y1=y)


@pytest.fixture
def right_censored_times(positive_response):
    time = positive_response["y1"]
    follow_up = 1.5
    status = np.where(time > follow_up, "right", "none")
    return positive_response.assign(y1=time.clip(upper=follow_up), status=status)


@pytest.fixture
def decay_data(data_n100):
    time = np.linspace(0, 5, len(data_n100))
    z = data_n100["y2"].to_numpy()
    noise = 0.3 * data_n100["y1"].to_numpy()
    y = 1 + 0.5 * z + 4 * np.exp(-0.8 * time) + noise
    return pd.DataFrame({"x": time, "z": z, "y": y})


@pytest.fixture
def angular_response(data_n100):
    angles = np.pi * np.tanh(data_n100["y1"])
    return data_n100.assign(y1=angles)


@pytest.fixture
def ordinal_data(data_n100):
    y = pd.Categorical(data_n100["cat4"], categories=["P", "M", "O", "N"], ordered=True)
    return pd.DataFrame(
        {
            "y": y,
            "x": data_n100["y2"],
            "z": data_n100["y3"],
            "g": pd.Categorical(np.arange(len(y)) % 4),
            "site": data_n100["cat5"],
        }
    )


@pytest.fixture
def categorical_data(data_n100):
    response = pd.Categorical(data_n100["cat4"], categories=["P", "M", "O", "N"], ordered=True)
    site = data_n100["cat5"]
    item = data_n100.groupby("cat5").cumcount() % 5
    return pd.DataFrame(
        {
            "y": response,
            "x": data_n100["y2"],
            "z": data_n100["y3"],
            "f": data_n100["b1"],
            "g": pd.Categorical(np.arange(len(response)) % 4),
            "site": site,
            "item": pd.Categorical(item),
        }
    )


@pytest.fixture
def bivariate_normal_data():
    rng = np.random.default_rng(42)
    deviation = np.linspace(-2, 2, 8)
    x = 20.0 + deviation
    rho = np.tanh(0.5 * deviation)
    y1 = rng.normal(size=len(x))
    noise = rng.normal(size=len(x))
    y2 = rho * y1 + np.sqrt(1 - rho**2) * noise
    return pd.DataFrame(
        {
            "y1": y1,
            "y2": y2,
            "x": x,
            "group": ["a", "b", "c", "a", "b", "c", "a", "b"],
            "condition": ["low", "middle", "high", "middle", "high", "low", "high", "low"],
        }
    )


@pytest.fixture
def data_multinomial(data_inhaler):
    df = data_inhaler.groupby(["treat", "carry", "rating"], as_index=False).size()
    df = pd.pivot_table(
        df, values="size", columns="rating", index=["treat", "carry"], fill_value=0
    ).reset_index()
    df.columns = ["treat", "carry", "y1", "y2", "y3", "y4"]
    return df


@pytest.fixture
def hsgp_data():
    return pd.DataFrame(
        {
            "x": np.arange(12, dtype=float),
            "x2": np.arange(12, dtype=float),
            "y": np.tile([1.0, 3.0, 2.0, 4.0], 3),
            "outcome": np.linspace(0, 1, 12),
            "fac": np.repeat(["a", "b", "c"], 4),
            "group": np.repeat(["a", "b", "c"], 4),
        }
    )


@pytest.fixture
def data_diabetes(diabetes):
    data = diabetes.copy()
    data["age_grp"] = 0
    data.loc[data["AGE"] > 40, "age_grp"] = 1
    data.loc[data["AGE"] > 60, "age_grp"] = 2
    return data


@pytest.fixture
def common_data():
    return pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "z": [2.0, 4.0, 1.0, 3.0, 6.0, 5.0],
            "c": ["a", "a", "b", "b", "c", "c"],
            "d": ["u", "v", "u", "v", "u", "v"],
        }
    )


@pytest.fixture
def group_data():
    return pd.DataFrame(
        {
            "x": np.arange(1, 13, dtype=float),
            "z": [2.0, 4.0, 1.0, 3.0, 6.0, 5.0, 3.0, 1.0, 4.0, 2.0, 5.0, 6.0],
            "c": ["a"] * 4 + ["b"] * 4 + ["c"] * 4,
            "d": ["u", "u", "v", "v"] * 3,
            "g": ["a", "b"] * 6,
        }
    )


@pytest.fixture
def response_data():
    return pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0],
            "status": ["none", "right", "left"],
            "weights": [1.0, 2.0, 0.5],
            "y1": [1, 2, 1],
            "y2": [3, 2, 3],
            "n": [4, 4, 4],
            "event": ["event", "right", "event"],
            "cause": ["cause_b", "none", "cause_a"],
        }
    )


@pytest.fixture(scope="module")
def r2_data():
    size = 20
    rng = np.random.default_rng(1061)
    x = rng.normal(size=size)
    return pd.DataFrame(
        {
            "x": x,
            "y": 1 + 2 * x + rng.normal(size=size),
            "count": rng.poisson(np.exp(0.5 + 0.5 * x)),
            "binary": rng.binomial(1, 1 / (1 + np.exp(-1.5 * x))),
            "trials": rng.integers(5, 15, size=size),
            "category": rng.choice(list("abc"), size=size),
            "status": rng.choice(["none", "right"], size=size),
        }
    ).assign(successes=lambda df: rng.binomial(df["trials"], 0.4))


@pytest.fixture
def data_beetle():
    return pd.DataFrame(
        {
            "x": np.array([1.6907, 1.7242, 1.7552, 1.7842, 1.8113, 1.8369, 1.8610, 1.8839]),
            "n": np.array([59, 60, 62, 56, 63, 59, 62, 60]),
            "y": np.array([6, 13, 18, 28, 52, 53, 61, 60]),
        }
    )


@pytest.fixture
def competing_risks_data():
    return pd.DataFrame(
        {
            "time": [1.0, 2.0, 1.5, 3.0, 2.5, 4.0, 1.2, 2.2],
            "status": ["event", "right", "event", "right", "event", "right", "event", "event"],
            "cause": [
                "cause_a",
                "none",
                "cause_b",
                "none",
                "cause_a",
                "none",
                "cause_b",
                "cause_a",
            ],
            "x": [-1.0, -0.4, 0.0, 0.2, 0.7, 1.3, 0.5, -0.2],
            "z": [0.0, 1.0, 0.2, -0.4, 0.3, 1.1, -0.3, 0.6],
        }
    )


@pytest.fixture
def vector_counts():
    x = np.linspace(-1, 1, 6)
    data = pd.DataFrame({"x": x, "z": x**2, "y": 1 + 2 * x})
    data["y"] = pd.Categorical(
        ["middle", "last", "first"] * 2, categories=["middle", "first", "last"], ordered=True
    )
    data["c1"] = [1, 2, 0, 3, 1, 2]
    data["c2"] = [2, 0, 3, 1, 2, 1]
    data["c3"] = [1, 2, 1, 0, 1, 1]
    data["n"] = data[["c1", "c2", "c3"]].sum(axis=1)
    data["group"] = ["g", "h"] * 3
    return data

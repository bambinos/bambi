import numpy as np
import pandas as pd
import pytest

from tests.bambi.integration.conftest import data_1d_single_group as data_1d_single_group
from tests.bambi.integration.conftest import data_2d_multiple_groups as data_2d_multiple_groups
from tests.bambi.integration.conftest import data_crossed as data_crossed
from tests.bambi.integration.conftest import data_inhaler as data_inhaler
from tests.bambi.integration.conftest import data_n100 as data_n100
from tests.bambi.integration.conftest import zero_one_data as zero_one_data
from tests.conftest import data_1d_multiple_groups as data_1d_multiple_groups
from tests.conftest import grouped_smooth_data as grouped_smooth_data
from tests.helpers import DATA_DIR


@pytest.fixture
def binomial_counts(data_n100):
    successes = data_n100["n1"]
    trials = successes + data_n100["n2"] + 1
    return data_n100.assign(successes=successes, trials=trials)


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


@pytest.fixture(scope="module")
def body_fat():
    return pd.read_csv(DATA_DIR / "body_fat.csv")


@pytest.fixture(scope="module")
def mtcars():
    return pd.read_csv(DATA_DIR / "mtcars.csv")


@pytest.fixture(scope="module")
def shooter():
    data = pd.read_csv(DATA_DIR / "shooter.csv", na_values=".")
    return data.assign(rate=1000.0 / data["time"])


@pytest.fixture(scope="module")
def bmi():
    return pd.read_csv(DATA_DIR / "bmi.csv")


@pytest.fixture(scope="module")
def sleepstudy():
    return pd.read_csv(DATA_DIR / "sleepstudy.csv")


@pytest.fixture(scope="module")
def rrr_long():
    return pd.read_csv(DATA_DIR / "rrr_long.csv")


@pytest.fixture(scope="module")
def mcycle():
    return pd.read_csv(DATA_DIR / "mcycle.csv")


@pytest.fixture(scope="module")
def weather_smooth():
    return pd.read_csv(DATA_DIR / "weather_smooth.csv")


@pytest.fixture(scope="module")
def data_2d_single_group():
    return pd.read_csv(DATA_DIR / "hsgp_2d_single_group.csv")


@pytest.fixture(scope="module")
def diabetes():
    return pd.read_csv(DATA_DIR / "diabetes.txt", sep="\t")


@pytest.fixture(scope="module")
def puromycin():
    return pd.read_csv(DATA_DIR / "puromycin.csv")


@pytest.fixture(scope="module")
def orange():
    return pd.read_csv(DATA_DIR / "orange.csv")

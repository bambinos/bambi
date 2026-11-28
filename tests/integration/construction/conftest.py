import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def zero_one_data():
    rng = np.random.default_rng(1234)
    x = rng.normal(size=100)
    mu = 1 / (1 + np.exp(-0.5 * x))
    y = rng.beta(mu * 10, (1 - mu) * 10)
    y[:10] = 0
    y[10:25] = 1
    return pd.DataFrame({"y": y, "x": x, "w": rng.uniform(0.5, 1.5, size=100)})

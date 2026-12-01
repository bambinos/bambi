import numpy as np
import pandas as pd
import pytest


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

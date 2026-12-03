import numpy as np
import pandas as pd

from bambi.interpret.utils import aggregate


def test_aggregate_statistic_columns():
    """Aggregate only the estimate and interval bounds within each group."""
    # Names like "flower" used to match the substring "lower".
    key = "flower"
    data = pd.DataFrame(
        {
            key: pd.Categorical(["a", "b", "a"]),
            "estimated_size": [10, 20, 30],
            "upper_body": [4, 5, 6],
            "estimate": [2.0, 8.0, 4.0],
            "lower_2.5%": [1.0, 6.0, 3.0],
            "upper_97.5%": [3.0, 9.0, 7.0],
        }
    )

    result = aggregate(data, by=key)

    assert list(result) == [key, "estimate", "lower_2.5%", "upper_97.5%"]
    assert result[key].tolist() == ["a", "b"]
    np.testing.assert_allclose(result.iloc[:, 1:], [[3, 2, 5], [8, 6, 9]])

import pytest
import numpy as np
from bambi.backend.pymc.data import shape_common_data


def test_shape_common_data_no_coords_single_column():
    data = np.arange(5)[:, np.newaxis]

    result = shape_common_data(data, {})

    assert result.shape == (5,)
    assert np.array_equal(result, np.arange(5))
    assert result.dtype == float


def test_shape_common_data_no_coords_multi_column():
    data = np.arange(10).reshape(5, 2)

    with pytest.raises(ValueError, match="without coordinates"):
        shape_common_data(data, {})

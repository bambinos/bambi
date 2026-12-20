import pytest
import numpy as np
import pymc as pm

from bambi.backend.pymc.data import predictor_data_name, shape_common_data


def test_shape_common_data_no_coords_single_column():
    """An unlabelled single-column predictor becomes a float observation vector."""
    data = np.arange(5)[:, np.newaxis]

    result = shape_common_data(data, {})

    assert result.shape == (5,)
    assert np.array_equal(result, np.arange(5))
    assert result.dtype == float


def test_shape_common_data_no_coords_multi_column():
    """Multiple predictor columns require named non-observation coordinates."""
    data = np.arange(10).reshape(5, 2)

    with pytest.raises(ValueError, match="without coordinates"):
        shape_common_data(data, {})


def test_shape_common_data_with_multiple_coordinates():
    """A flat design matrix is reshaped using the product of named coordinate lengths."""
    data = np.arange(24).reshape(4, 6)
    result = shape_common_data(data, {"factor": ["a", "b"], "basis": range(3)})
    np.testing.assert_array_equal(result, data.reshape(4, 2, 3))
    assert result.dtype == float


def test_shape_common_data_with_single_level():
    """One-dimensional inputs can be expanded only for a single coordinate level."""
    np.testing.assert_array_equal(
        shape_common_data(np.arange(3), {"factor": ["a"]}), [[0], [1], [2]]
    )
    with pytest.raises(ValueError, match="one-dimensional.*multiple levels"):
        shape_common_data(np.arange(3), {"factor": ["a", "b"]})
    with pytest.raises(ValueError, match="does not match"):
        shape_common_data(np.ones((3, 3)), {"factor": ["a", "b"]})


def test_predictor_data_name_respects_dimensions():
    """Mutable predictor names may be reused only for compatible dimension layouts."""
    with pm.Model(coords={"__obs__": range(2), "factor": ["a", "b"]}) as model:
        pm.Data("x_data", [1.0, 2.0], dims="__obs__")
        pm.Data("x_2_data", np.ones((2, 2)), dims=("__obs__", "factor"))
    assert predictor_data_name("x", ("__obs__",), model) == "x_data"
    assert predictor_data_name("x", ("__obs__", "factor"), model) == "x_2_data"
    assert predictor_data_name("x", ("factor",), model) == "x_3_data"


def test_shape_common_data_preserves_fractional_values():
    """Predictor data retains fractional values when restoring named dimensions."""
    values = np.array([[1.5, 2.25], [3.5, 4.25]])
    result = shape_common_data(values, {"category": ["a", "b"]})

    np.testing.assert_array_equal(result, [[1.5, 2.25], [3.5, 4.25]])
    assert result.dtype == float


def test_shape_common_data_preserves_one_dimensional_inputs():
    """One-dimensional numeric predictors need no additional observation axis."""
    values = np.array([1, 2, 3])
    result = shape_common_data(values, {})

    assert result.shape == (3,)
    assert result.dtype == float
    np.testing.assert_array_equal(result, values)


def test_shape_common_data_rejects_incompatible_coordinate_cardinality():
    """A design matrix cannot be reshaped when its column count differs from the coordinates."""
    data = np.arange(12).reshape(3, 4)
    with pytest.raises(ValueError, match="does not match its coordinates"):
        shape_common_data(data, {"category": ["a", "b"], "basis": range(3)})


def test_predictor_data_name_skips_existing_incompatible_names():
    """A conflicting name is skipped even when several numbered names are occupied."""
    with pm.Model(coords={"__obs__": range(2), "category": ["a", "b"]}) as model:
        pm.Data("x_data", [1.0, 2.0], dims="__obs__")
        pm.Data("x_2_data", [3.0, 4.0], dims="__obs__")
        pm.Data("x_3_data", np.ones((2, 2)), dims=("__obs__", "category"))

    assert predictor_data_name("x", ("__obs__", "category"), model) == "x_3_data"
    assert predictor_data_name("x", ("category",), model) == "x_4_data"
    assert predictor_data_name("new", ("__obs__",), model) == "new_data"

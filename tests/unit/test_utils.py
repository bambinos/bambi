from types import SimpleNamespace

import pytest

import formulae as fm
import numpy as np
import pandas as pd
import xarray as xr

from bambi.utils import (
    as_dataset,
    clean_formula_lhs,
    extract_argument_names,
    interaction_axes,
    listify,
    prepare_new_data,
    remove_common_intercept,
    wrapify,
)


def test_interaction_axes_keep_labeled_columns_in_order():
    """Scalar predictors add no axis, but a labeled single column keeps its place."""
    scalar = SimpleNamespace(kind="numeric", value=np.ones(6))
    matrix = SimpleNamespace(kind="numeric", value=np.ones((6, 1)), columns=["linear"])
    contrast = SimpleNamespace(kind="categoric", contrast_matrix=SimpleNamespace(labels=["b", "c"]))

    axes = list(interaction_axes([scalar, matrix, contrast]))

    assert axes == [(matrix, ["linear"]), (contrast, ["b", "c"])]


@pytest.fixture
def prediction_model():
    data = pd.DataFrame({"group": pd.Categorical(["a", "b"])})
    parameter_graph = SimpleNamespace(expression_nodes={"mu": SimpleNamespace(data_names={"z"})})
    response_term = SimpleNamespace(term=SimpleNamespace(var_names={"y"}))

    def get_terms():
        return {
            "x": SimpleNamespace(var_names={"x"}),
            "x|group": SimpleNamespace(
                factor=SimpleNamespace(var_names={"group"}),
                expr=SimpleNamespace(var_names={"x"}),
            ),
        }

    return SimpleNamespace(
        data=data,
        parameter_graph=parameter_graph,
        response_term=response_term,
        get_terms=get_terms,
    )


def test_listify():
    """Test None, lists, and scalar values are normalized to lists."""
    assert listify(None) == []
    assert listify([1, 2, 3]) == [1, 2, 3]
    assert listify("giraffe") == ["giraffe"]


def test_wrapify_preserves_short_lines():
    """Test short lines and existing line breaks remain unchanged."""
    assert wrapify("", width=10) == ""
    assert wrapify("short", width=10) == "short"
    assert wrapify("short\n\nlast\n", width=10) == "short\n\nlast\n"
    assert wrapify("1234567890", width=10) == "1234567890"


def test_wrapify_long_lines():
    """Test long lines wrap with the expected indentation."""
    assert wrapify("alpha beta gamma", width=10) == "alpha beta\n    gamma\n"
    assert wrapify("    alpha beta gamma", width=14) == "    alpha beta\n        gamma\n"
    assert wrapify("short\nalpha beta gamma\nend", width=10) == "short\nalpha beta\n    gamma\nend"
    assert wrapify("abcdefghijk", width=10) == "abcdefghij\n    k\n"


def test_extract_argument_names():
    """Test argument extraction accepts only supported function calls and names."""
    assert extract_argument_names("c(y1, y2, y1)", ["c"]) == ["y1", "y2", "y1"]
    assert extract_argument_names("other(y)", ["c", "other"]) == ["y"]
    assert extract_argument_names("other(y)", ["c"]) is None
    assert extract_argument_names("c(y)", []) is None
    assert extract_argument_names("c()", ["c"]) is None
    assert extract_argument_names("c(y, 1)", ["c"]) is None
    assert extract_argument_names("c(y + z)", ["c"]) is None
    assert extract_argument_names("c(f(y))", ["c"]) is None
    assert extract_argument_names("y", ["c"]) is None
    assert extract_argument_names("y = c(z)", ["c"]) is None


def test_clean_formula_lhs():
    """Test the formula response is removed while preserving the right-hand side."""
    assert clean_formula_lhs("y ~ x + z") == " x + z"
    assert clean_formula_lhs("c(y1, y2) ~1") == "1"
    assert clean_formula_lhs("y ~ 0 + x") == " 0 + x"


def test_clean_formula_lhs_requires_tilde():
    """Test formulas without a tilde are rejected."""
    with pytest.raises(AssertionError):
        clean_formula_lhs("x + z")


@pytest.mark.parametrize("rhs", ["1", "x + z"])
def test_remove_common_intercept(rhs):
    """Test removing the common intercept updates the design matrix in place."""
    data = pd.DataFrame({"y": [1, 2, 3], "x": [2, 4, 6], "z": [3, 1, 2]})
    matrices = fm.design_matrices(f"y ~ {rhs}", data)
    expected = matrices.common.design_matrix[:, 1:].copy()

    result = remove_common_intercept(matrices)

    assert result is matrices
    assert "Intercept" not in result.common.terms
    assert "Intercept" not in result.common.slices
    np.testing.assert_array_equal(result.common.design_matrix, expected)


def test_as_dataset_preserves_dataset():
    """Test datasets are returned without copying."""
    dataset = xr.Dataset({"x": ("draw", [1, 2])})
    assert as_dataset(dataset) is dataset


def test_as_dataset_converts_datatree_group():
    """Test a DataTree group is converted to its underlying dataset."""
    dataset = xr.Dataset({"x": ("draw", [1, 2])})
    tree = xr.DataTree.from_dict({"posterior": dataset})
    xr.testing.assert_identical(as_dataset(tree["posterior"]), dataset)


def test_prepare_new_data_converts_categories_without_mutation(prediction_model):
    """Test categorical columns are converted without mutating input data."""
    data = pd.DataFrame({"x": [1, 2], "z": [3, 4], "group": ["a", None], "unused": [None, None]})
    original = data.copy(deep=True)

    result = prepare_new_data(prediction_model, data)

    expected = original.astype({"group": "category", "unused": "category"})
    pd.testing.assert_frame_equal(result, expected)
    pd.testing.assert_frame_equal(data, original)


def test_prepare_new_data_converts_training_categorical_columns(prediction_model):
    """Test training categorical predictors are converted in new data."""
    prediction_model.data = pd.DataFrame({"group": pd.Categorical([1, 2])})
    data = pd.DataFrame({"x": [1, 2], "z": [3, 4], "group": [1, 2]})
    original = data.copy(deep=True)

    result = prepare_new_data(prediction_model, data)

    pd.testing.assert_frame_equal(result, original.astype({"group": "category"}))
    pd.testing.assert_frame_equal(data, original)


@pytest.mark.parametrize("column", ["x", "z"])
def test_prepare_new_data_rejects_missing_predictors(prediction_model, column):
    """Test missing predictor values cause a validation error."""
    data = pd.DataFrame({"x": [1.0, 2.0], "z": [3.0, 4.0]})
    data[column] = np.nan

    with pytest.raises(ValueError, match="2 incomplete rows"):
        prepare_new_data(prediction_model, data)


def test_prepare_new_data_checks_response_when_requested(prediction_model):
    """Test missing responses are checked only when requested."""
    data = pd.DataFrame({"x": [1, 2], "z": [3, 4], "y": [1, np.nan]})
    pd.testing.assert_frame_equal(prepare_new_data(prediction_model, data), data)

    with pytest.raises(ValueError, match="1 incomplete rows"):
        prepare_new_data(prediction_model, data, include_response=True)


@pytest.mark.parametrize("data", [None, {"x": [1]}, [1, 2]])
def test_prepare_new_data_requires_dataframe(prediction_model, data):
    """Test prediction data must be provided as a pandas DataFrame."""
    with pytest.raises(ValueError, match="must be a pandas DataFrame"):
        prepare_new_data(prediction_model, data)


def test_prepare_new_data_rejects_empty_data(prediction_model):
    """Test prediction data without complete observations are rejected."""
    with pytest.raises(ValueError, match="does not contain any complete observation"):
        prepare_new_data(prediction_model, pd.DataFrame({"x": [], "z": []}))


def test_prepare_new_data_preserves_unseen_categories(prediction_model):
    """Test unseen categorical levels are preserved in prediction data."""
    data = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0],
            "z": [4.0, 5.0, 6.0],
            "group": ["a", "b", "new"],
        }
    )

    result = prepare_new_data(prediction_model, data)

    # Unseen levels must not be converted to missing values.
    assert result["group"].isna().sum() == 0
    assert "new" in result["group"].cat.categories

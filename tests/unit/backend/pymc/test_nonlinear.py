import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import pytest
from scipy import special

from bambi.backend.pymc.nonlinear import (
    build_new_nonlinear_data,
    build_nonlinear_predictor,
    evaluate_expression,
)
from bambi.nonlinear import NonlinearExpression
from bambi.parameters import ConditionalCoefficient


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("exp(-x) + 2 * x ** 2", lambda x: np.exp(-x) + 2 * x**2),
        ("logit(x)", special.logit),
        ("probit(x)", special.ndtri),
        ("invprobit(x)", special.ndtr),
        ("cloglog(x)", lambda x: np.log(-np.log1p(-x))),
        ("invcloglog(x)", lambda x: -np.expm1(-np.exp(x))),
    ],
)
def test_evaluate_nonlinear_expression(expression, expected):
    """The backend expression evaluator agrees with independently computed functions."""
    x = np.array([0.2, 0.5, 0.8])
    node = NonlinearExpression.parse(expression).root
    actual = evaluate_expression(node, {"x": pt.as_tensor_variable(x)}).eval()
    np.testing.assert_allclose(actual, expected(x))


def test_nonlinear_predictor_aligns_observations_and_categories():
    """Nonlinear expressions broadcast observation inputs across category coefficients."""
    parameter = ConditionalCoefficient(
        "curve",
        design=None,
        priors={},
        spec=None,
        expression=NonlinearExpression.parse("a + b * x"),
        data_names=("x",),
    )
    data = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    with pm.Model(coords={"__obs__": range(3), "category": ["a", "b"]}) as model:
        values = {
            "a": pm.Data("a", [10.0, 20.0], dims="category"),
            "b": pm.Data("b", [2.0, 3.0], dims="category"),
        }
        result, dims = build_nonlinear_predictor(parameter, values, data, model, dims=None)
    assert dims == ("__obs__", "category")
    np.testing.assert_array_equal(result.eval(), [[12, 23], [14, 26], [16, 29]])
    new_data = build_new_nonlinear_data(parameter, pd.DataFrame({"x": [4, 5]}))
    np.testing.assert_array_equal(new_data["curve__x_data"], [4.0, 5.0])
    assert new_data["curve__x_data"].dtype == float
    with pytest.raises(ValueError, match="missing nonlinear expression"):
        build_new_nonlinear_data(parameter, pd.DataFrame({"z": [4]}))


def test_nonlinear_coefficient_rejects_incompatible_input_dimensions():
    """Nonlinear coefficient inputs with unrelated named dimensions are rejected."""
    parameter = ConditionalCoefficient(
        "curve",
        design=None,
        priors={},
        spec=None,
        expression=NonlinearExpression.parse("a + b"),
    )
    with pm.Model(coords={"__obs__": range(3), "first": range(2), "second": range(2)}) as model:
        values = {
            "a": pm.Data("a", [1.0, 2.0], dims="first"),
            "b": pm.Data("b", [3.0, 4.0], dims="second"),
        }
        with pytest.raises(ValueError, match="incompatible input dimensions"):
            build_nonlinear_predictor(parameter, values, pd.DataFrame(), model, dims=None)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("+x", lambda x: x),
        ("-(x + 1)", lambda x: -(x + 1)),
        ("x / 2 - 3", lambda x: x / 2 - 3),
        ("sqrt(x)", np.sqrt),
    ],
)
def test_evaluate_nonlinear_expression_additional_operators(expression, expected):
    """Nonlinear expressions support unary operations and additional arithmetic functions."""
    x = np.array([1.0, 4.0, 9.0])
    root = NonlinearExpression.parse(expression).root
    result = evaluate_expression(root, {"x": pt.as_tensor_variable(x)}).eval()
    np.testing.assert_allclose(result, expected(x))


def test_build_new_nonlinear_data_uses_parameter_label():
    """Mutable data keys are scoped to the parameter label to avoid naming collisions."""
    from types import SimpleNamespace

    parameter = SimpleNamespace(label="rate", data_names=("x", "z"))
    result = build_new_nonlinear_data(parameter, pd.DataFrame({"x": [1, 2], "z": [3, 4]}))

    assert set(result) == {"rate__x_data", "rate__z_data"}
    np.testing.assert_array_equal(result["rate__x_data"], [1.0, 2.0])
    assert all(array.dtype == float for array in result.values())


def test_build_new_nonlinear_data_reports_all_missing_columns():
    """Missing expression inputs are reported together, rather than one by one."""
    from types import SimpleNamespace

    parameter = SimpleNamespace(label="rate", data_names=("x", "z"))
    with pytest.raises(ValueError, match=r"\['x', 'z'\]"):
        build_new_nonlinear_data(parameter, pd.DataFrame({"other": [1]}))

import pandas as pd
import pymc as pm
import pytest
from bambi.backend.pymc.nonlinear import build_nonlinear_predictor
from bambi.nonlinear import NonlinearExpression
from bambi.parameters import ConditionalCoefficient


def test_nonlinear_coefficient_rejects_incompatible_input_dimensions():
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

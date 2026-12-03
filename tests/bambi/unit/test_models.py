import numpy as np
import pandas as pd
import pytest
import bambi as bmb
from bambi.models import prepare_data
from bambi.nonlinear import NonlinearExpression


@pytest.mark.parametrize("nonlinear", [False, True])
def test_prepare_data_aligns_formulas_and_converts_categories(nonlinear):
    data = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0, 5.0],
            "x": [np.nan, 0.2, 0.3, 0.4, 0.5],
            "z": [0.0, np.nan, 0.2, 0.3, 0.4],
            "group": ["a", "b", None, "a", "b"],
            "treatment": [0, 1, 0, 1, 0],
            "unused": np.nan,
        }
    )
    original = data.copy(deep=True)
    if nonlinear:
        formula = bmb.Formula("y ~ rate*x + treatment", "rate ~ z + (1 | group)", nlpars=("rate",))
    else:
        formula = bmb.Formula("y ~ x + treatment", "sigma ~ z + (1 | group)")

    if nonlinear:
        parameters_config = {
            "mu": {
                "linear": {"formula": "treatment"},
                "nonlinear": {"expr": NonlinearExpression.parse("rate*x")},
            },
            "rate": {"linear": {"formula": "z + (1 | group)"}, "nonlinear": {"expr": None}},
        }
    else:
        parameters_config = {
            "mu": {"linear": {"formula": "x + treatment"}, "nonlinear": {"expr": None}},
            "sigma": {"linear": {"formula": "z + (1 | group)"}, "nonlinear": {"expr": None}},
        }
    prepared = prepare_data(
        data,
        formula,
        parameters_config,
        categorical="treatment",
        dropna=True,
    )

    assert prepared.index.tolist() == [3, 4]
    assert prepared.group.dtype == "category"
    assert prepared.treatment.dtype == "category"
    pd.testing.assert_frame_equal(data, original)
    with pytest.raises(ValueError, match="3 incomplete rows"):
        prepare_data(data, formula, parameters_config)

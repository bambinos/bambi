import numpy as np
import pandas as pd
import pytest

import bambi as bmb
from bambi.models import prepare_data
from bambi.nonlinear import NonlinearExpression


# Data preparation
@pytest.mark.parametrize("nonlinear", [False, True])
def test_prepare_data_aligns_formulas_and_converts_categories(nonlinear):
    """Test data preparation aligns parameter formulas and converts categorical columns."""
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
        parameters_config = {
            "mu": {
                "linear": {"formula": "treatment"},
                "nonlinear": {"expr": NonlinearExpression.parse("rate*x")},
            },
            "rate": {"linear": {"formula": "z + (1 | group)"}, "nonlinear": {"expr": None}},
        }
    else:
        formula = bmb.Formula("y ~ x + treatment", "sigma ~ z + (1 | group)")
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

    # Only rows complete across all parameter formulas are retained.
    assert prepared.index.tolist() == [3, 4]
    assert prepared.group.dtype == "category"
    assert prepared.treatment.dtype == "category"
    pd.testing.assert_frame_equal(data, original)

    with pytest.raises(ValueError, match="3 incomplete rows"):
        prepare_data(data, formula, parameters_config)


def test_prepare_data_requires_complete_rows_for_all_count_columns(response_data):
    """Test all columns of a multivariate count response are checked for missing values."""
    formula = bmb.Formula("counts(y1, y2, n=n) ~ 1")
    parameters = {"p": {"linear": {"formula": "1"}, "nonlinear": {"expr": None}}}
    data = response_data.assign(y1=[1, np.nan, 2], y2=[3, 2, np.nan], n=[np.nan, 4, 4])

    with pytest.raises(ValueError, match="does not contain any complete observation"):
        prepare_data(data, formula, parameters, dropna=True)


def test_get_covariates_includes_variables_in_nested_calls():
    """Test covariates that only appear inside nested calls or operations are found."""
    data = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "x": [1.0, 2.0, 3.0, 4.0],
            "z": [0.5, 1.0, 0.0, 2.0],
            "g": ["a", "b", "a", "b"],
        }
    )
    model = bmb.Model("y ~ np.log(x + 1) + scale(I(z**2)) + (1 | g)", data)
    assert model.get_covariates().tolist() == ["g", "x", "z"]


def test_prior_predictive_accepts_single_var_name(mocker):
    data = pd.DataFrame({"y": [1, 3, 2], "height_cm": [150, 175, 160]})
    model = bmb.Model("y ~ height_cm", data)
    model.built = True
    model.backend = mocker.Mock()

    model.prior_predictive(draws=2, var_names="height_cm", random_seed=123)
    model.prior_predictive(draws=2, random_seed=123)

    # A string selects a single variable. Omitting the argument selects all variables.
    assert model.backend.prior_predictive.call_args_list == [
        mocker.call(draws=2, var_names=["height_cm"], omit_offsets=True, random_seed=123),
        mocker.call(draws=2, var_names=None, omit_offsets=True, random_seed=123),
    ]

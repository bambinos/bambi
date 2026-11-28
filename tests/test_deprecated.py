import warnings

import numpy as np
import pandas as pd
import pytest

import bambi as bmb
from bambi.interpret import (
    comparisons,
    plot_comparisons,
    plot_predictions,
    plot_slopes,
    predictions,
    slopes,
)
from bambi.transformations import counts


@pytest.mark.parametrize(
    ("deprecated_name", "replacement_name"),
    [
        ("components", "parameters"),
        ("distributional_components", "conditional_parameters"),
        ("constant_components", "marginal_parameters"),
    ],
)
def test_deprecated_component_properties(deprecated_name, replacement_name):
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [0.0, 1.0, 2.0]})
    model = bmb.Model("y ~ x", data)

    with pytest.warns(FutureWarning, match=f"'{deprecated_name}'.*'{replacement_name}'") as record:
        value = getattr(model, deprecated_name)

    assert value == getattr(model, replacement_name)
    assert record[0].filename == __file__


def test_deprecated_response_component():
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [0.0, 1.0, 2.0]})
    model = bmb.Model("y ~ x", data)

    with pytest.warns(FutureWarning, match="'response_component'.*'response_term'") as record:
        response_component = model.response_component

    assert response_component.term is model.response_term
    assert response_component.response.term.term is model.response_term.term
    assert response_component.spec is model
    assert record[0].filename == __file__


@pytest.mark.parametrize("sample_new_groups", [None, True, False])
def test_predict_sample_new_groups_is_deprecated_and_has_no_effect(sample_new_groups, mocker):
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [0.0, 1.0, 2.0]})
    model = bmb.Model("y ~ x", data)
    backend = mocker.Mock()
    mocker.patch.object(model, "backend", backend)
    idata = object()

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        model.predict(idata, sample_new_groups=sample_new_groups)

    future_warnings = [warning for warning in record if warning.category is FutureWarning]
    assert len(future_warnings) == (sample_new_groups is not None)
    if future_warnings:
        assert "automatically" in str(future_warnings[0].message)
        assert future_warnings[0].filename == __file__
    assert "sample_new_groups" not in backend.predict.call_args.kwargs


@pytest.mark.parametrize("family", ["multinomial", "dirichlet_multinomial"])
def test_c_response_is_deprecated_alias_for_counts(family):
    data = pd.DataFrame(
        {
            "y1": [1, 2, 3],
            "y2": [3, 4, 3],
            "x": [0.0, 1.0, 2.0],
        }
    )

    with pytest.warns(FutureWarning, match="Use 'counts") as record:
        model = bmb.Model(bmb.Formula("c(y1, y2) ~ x"), data, family=family)

    assert record[0].filename == __file__
    assert model.formula.main == "counts(y1, y2) ~ x"
    assert model.response_term.is_counts is True
    assert model.response_term.name == "y1_y2"


def test_c_predictor_is_not_deprecated_for_count_families():
    data = pd.DataFrame(
        {
            "y1": [1, 2, 3],
            "y2": [3, 4, 3],
            "x1": [0.0, 1.0, 2.0],
            "x2": [2.0, 1.0, 0.0],
        }
    )

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        model = bmb.Model("counts(y1, y2) ~ c(x1, x2)", data, family="multinomial")

    assert not [warning for warning in record if warning.category is FutureWarning]
    assert "c(x1, x2)" in model.parameters["p"].common_terms


@pytest.mark.parametrize(
    ("function_name", "args"),
    [
        ("predictions", ()),
        ("plot_predictions", ()),
        ("comparisons", ("x",)),
        ("plot_comparisons", ("x",)),
        ("slopes", ("x",)),
        ("plot_slopes", ("x",)),
    ],
)
def test_interpret_sample_new_groups_is_deprecated_and_not_forwarded(function_name, args, mocker):
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [0.0, 1.0, 2.0]})
    model = bmb.Model("y ~ x", data)
    predict = mocker.patch.object(
        model, "predict", side_effect=RuntimeError("stop after prediction call")
    )
    function = getattr(bmb.interpret, function_name)

    with pytest.warns(FutureWarning, match="sample_new_groups.*automatically") as record:
        with pytest.raises(RuntimeError, match="stop after prediction call"):
            function(model, object(), *args, sample_new_groups=True)

    assert len(record) == 1
    assert record[0].filename == __file__
    assert "sample_new_groups" not in predict.call_args.kwargs


@pytest.fixture
def model():
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [0.0, 1.0, 2.0], "z": [0.0, 0.0, 1.0]})
    return bmb.Model("y ~ x + z", data)


@pytest.mark.parametrize("name", ["parameters", "conditional_parameters", "marginal_parameters"])
def test_new_model_component_names_do_not_warn(model, name):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        getattr(model, name)

    assert caught == []


def test_parameters_is_stored_components_dictionary(model):
    assert model.parameters is model.parameters


def test_internal_model_operations_do_not_warn(model, mock_pymc_sample):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        repr(model)
        model.set_alias({"x": "slope"})
        model.build()
        idata = model.fit(chains=2)
        model.predict(idata)

    assert [warning for warning in caught if warning.category is FutureWarning] == []


def test_response_term_does_not_warn(model):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        response_term = model.response_term

    assert response_term is model._response_component.term
    assert caught == []


@pytest.fixture
def fitted_model(model, mock_pymc_sample):
    return model, model.fit(chains=2)


@pytest.mark.parametrize(
    ("function", "kwargs"),
    [
        (predictions, {"conditional": "x"}),
        (plot_predictions, {"conditional": "x"}),
        (comparisons, {"contrast": "x"}),
        (plot_comparisons, {"contrast": "x", "conditional": "z"}),
        (slopes, {"wrt": "x"}),
        (plot_slopes, {"wrt": "x", "conditional": "z"}),
    ],
)
@pytest.mark.parametrize("value", [None, False, True])
def test_interpret_sample_new_groups_deprecated(fitted_model, function, kwargs, value):
    model, idata = fitted_model

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        function(model, idata, sample_new_groups=value, **kwargs)

    sample_new_groups_warnings = [
        warning for warning in caught if "sample_new_groups" in str(warning.message)
    ]
    assert len(sample_new_groups_warnings) == (value is not None)
    if sample_new_groups_warnings:
        warning = sample_new_groups_warnings[0]
        assert warning.category is FutureWarning


@pytest.fixture
def count_data():
    return pd.DataFrame(
        {
            "y1": [1, 2, 3],
            "y2": [3, 4, 3],
            "x1": [0.0, 1.0, 2.0],
            "x2": [2.0, 1.0, 0.0],
        }
    )


@pytest.mark.parametrize("family", ["multinomial", "dirichlet_multinomial"])
def test_counts_response_and_c_predictor_do_not_warn(count_data, family):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = bmb.Model("counts(y1, y2) ~ c(x1, x2)", count_data, family=family)
        model.build()

    assert [warning for warning in caught if warning.category is FutureWarning] == []
    assert model.response_term.name == "y1_y2"
    assert model.response_term.is_counts is True
    parameter = model.conditional_parameters[model.family.likelihood.parent]
    assert "c(x1, x2)" in parameter.common_terms


def test_counts_stacks_count_columns():
    y1 = np.array([1, 2])
    y2 = np.array([3, 2])
    expected = np.array([[1, 3], [2, 2]])

    assert np.array_equal(counts(y1, y2), expected)


@pytest.mark.parametrize("family", ["multinomial", "dirichlet_multinomial"])
def test_counts_response_fit_and_predict(count_data, mock_pymc_sample, family):
    model = bmb.Model("counts(y1, y2) ~ x1", count_data, family=family)
    idata = model.fit(chains=2)
    predictions = model.predict(idata, data=count_data, kind="response", inplace=False)

    assert model.response_term.name == "y1_y2"
    assert model.response_term.is_counts is True
    assert np.array_equal(model.response_term.data, count_data[["y1", "y2"]].to_numpy())
    assert "y1_y2" in predictions.predictions


@pytest.mark.parametrize("kind", ["mean", "pps"])
def test_removed_predict_kinds(model, kind):
    with pytest.raises(ValueError, match="'kind' must be one of"):
        model.predict(object(), kind=kind)

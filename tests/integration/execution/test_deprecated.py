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


@pytest.fixture
def fitted_model(model, mock_pymc_sample):
    return model, model.fit(chains=2)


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


def test_internal_model_operations_do_not_warn(model, mock_pymc_sample):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        repr(model)
        model.set_alias({"x": "slope"})
        model.build()
        idata = model.fit(chains=2)
        model.predict(idata)

    assert [warning for warning in caught if warning.category is FutureWarning] == []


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

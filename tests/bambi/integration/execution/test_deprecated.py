import warnings
import pandas as pd
import pytest
import bambi as bmb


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


def test_internal_model_operations_do_not_warn(model, mock_pymc_sample):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        repr(model)
        model.set_alias({"x": "slope"})
        model.build()
        idata = model.fit(chains=2)
        model.predict(idata)

    assert [warning for warning in caught if warning.category is FutureWarning] == []


@pytest.mark.parametrize("family", ["multinomial", "dirichlet_multinomial"])
def test_counts_response_fit_and_predict(count_data, mock_pymc_sample, family):
    model = bmb.Model("counts(y1, y2) ~ x1", count_data, family=family)
    idata = model.fit(chains=2)
    predictions = model.predict(idata, data=count_data, kind="response", inplace=False)

    assert "y1_y2" in predictions.predictions


@pytest.mark.parametrize("kind", ["mean", "pps"])
def test_removed_predict_kinds(model, kind):
    with pytest.raises(ValueError, match="'kind' must be one of"):
        model.predict(object(), kind=kind)

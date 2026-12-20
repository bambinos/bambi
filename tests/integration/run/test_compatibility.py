import warnings

import pandas as pd
import pytest
import xarray as xr

import bambi as bmb


@pytest.fixture
def model():
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [0.0, 1.0, 2.0]})
    return bmb.Model("y ~ x", data)


@pytest.mark.parametrize("sample_new_groups", [None, True, False])
def test_predict_sample_new_groups_is_deprecated_and_has_no_effect(
    model, sample_new_groups, mocker
):
    """Explicit legacy settings warn at the call site and leave prediction unchanged."""
    # See "Predictions for new groups or groups of unknown identity" in
    # https://github.com/bambinos/bambi/pull/1002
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


@pytest.mark.parametrize("kind", ["mean", "pps"])
def test_removed_predict_kinds(model, kind):
    """Reject the former names for prediction kinds."""
    with pytest.raises(ValueError, match="'kind' must be one of"):
        model.predict(object(), kind=kind)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"draws": 5}, "'draws' can only be used with 'inplace=False'"),
        ({"thin": 2}, "'thin' can only be used with 'inplace=False'"),
        ({"thin": 0, "inplace": False}, "'thin' must be a positive integer"),
        ({"draws": 5, "thin": 2, "inplace": False}, "'draws' and 'thin' cannot be used"),
        ({"draws": True, "inplace": False}, "'draws' must be a positive integer"),
        ({"draws": 21, "inplace": False}, "cannot be larger than the number of posterior draws"),
    ],
)
def test_predict_rejects_invalid_draw_selection(model, kwargs, message):
    """Reject incompatible thinning options and unavailable draw counts."""
    posterior = xr.Dataset(coords={"draw": range(20)})
    idata = xr.DataTree.from_dict({"posterior": posterior})
    with pytest.raises(ValueError, match=message):
        model.predict(idata, **kwargs)

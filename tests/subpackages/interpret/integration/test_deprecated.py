import warnings

import pandas as pd
import pytest
import xarray as xr

import bambi as bmb


@pytest.mark.parametrize(
    "function_name, args, value",
    [
        ("predictions", (), None),
        ("predictions", (), False),
        ("predictions", (), True),
        ("plot_predictions", (), True),
        ("comparisons", ("x",), True),
        ("plot_comparisons", ("x",), True),
        ("slopes", ("x",), True),
        ("plot_slopes", ("x",), True),
    ],
)
def test_sample_new_groups_is_deprecated_and_not_forwarded(function_name, args, value, mocker):
    """Warn at the call site and drop the deprecated argument before prediction."""
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [0.0, 1.0, 2.0]})
    model = bmb.Model("y ~ x", data)
    idata = xr.DataTree.from_dict({"posterior": xr.Dataset()})
    predict = mocker.patch.object(
        model, "predict", side_effect=RuntimeError("stop after prediction call")
    )
    function = getattr(bmb.interpret, function_name)

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        with pytest.raises(RuntimeError, match="stop after prediction call"):
            function(model, idata, *args, sample_new_groups=value)

    sample_new_groups_warnings = [
        warning for warning in record if "sample_new_groups" in str(warning.message)
    ]
    assert len(sample_new_groups_warnings) == (value is not None)
    if sample_new_groups_warnings:
        warning = sample_new_groups_warnings[0]
        assert warning.category is FutureWarning
        assert "automatically" in str(warning.message)
        assert warning.filename == __file__
    assert "sample_new_groups" not in predict.call_args.kwargs

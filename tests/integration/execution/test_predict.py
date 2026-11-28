import numpy as np
import pandas as pd
import pytest
import bambi as bmb
import xarray as xr
from tests.helpers import assert_ip_dlogp


def test_non_sampler_progressbars(data_random_n100, monkeypatch):
    model = bmb.Model("continuous1 ~ continuous2", data_random_n100)
    model.build()
    progressbars = {"predict": [], "log_likelihood": []}

    def capture_predict(**kwargs):
        progressbars["predict"].append(kwargs["progressbar"])

    def capture_log_likelihood(**kwargs):
        progressbars["log_likelihood"].append(kwargs["progressbar"])

    monkeypatch.setattr(model.backend, "predict", capture_predict)
    monkeypatch.setattr(model.backend, "compute_log_likelihood", capture_log_likelihood)

    model.predict(idata=None)
    model.predict(idata=None, progressbar=True)
    model.compute_log_likelihood(idata=None)
    model.compute_log_likelihood(idata=None, progressbar=True)

    assert progressbars == {"predict": [False, True], "log_likelihood": [False, True]}


def test_predict_transformed_response_side_data(data_beetle, mock_pymc_sample):
    model = bmb.Model("prop(y, n) ~ x", data_beetle, family="binomial")
    idata = model.fit(draws=4, chains=2)

    assert {"y_data", "n_data"}.issubset(model.backend.model.named_vars)

    result = model.predict(idata, kind="response", data=data_beetle.head(3), inplace=False)
    samples = result.predictions["y"]
    assert samples.shape == (2, 4, 3)
    assert (samples <= data_beetle["n"].to_numpy()[:3][None, None, :]).all()

    model = bmb.Model("p(y, 62) ~ x", data_beetle, family="binomial")
    idata = model.fit(draws=4, chains=2)
    assert "y_data" in model.backend.model.named_vars

    result = model.predict(idata, kind="response", data=data_beetle.head(3), inplace=False)
    samples = result.predictions["y"]
    assert samples.shape == (2, 4, 3)
    assert (samples <= 62).all()


def test_predict_truncated_response_scalar_bounds(mock_pymc_sample):
    data = pd.DataFrame({"x": np.linspace(-1, 1, 8), "y": np.linspace(-0.5, 0.5, 8)})
    priors = {
        "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
        "x": bmb.Prior("Normal", mu=0, sigma=1),
        "sigma": bmb.Prior("HalfNormal", sigma=1),
    }
    model = bmb.Model("truncated(y, -5, 5) ~ x", data, priors=priors)
    idata = model.fit(draws=4, chains=2)

    assert "y_data" in model.backend.model.named_vars

    result = model.predict(idata, kind="response_conditional", data=data.head(3), inplace=False)
    samples = result.predictions["y"]
    assert samples.shape == (2, 4, 3)
    assert (samples > -5).all()
    assert (samples < 5).all()


def test_out_of_sample_censored_response_predictions(mock_pymc_sample):
    data = pd.DataFrame(
        {
            "predictor": [-1.0, 0.0, 1.0],
            "y": [0.0, 0.5, 1.0],
            "status": ["left", "none", "right"],
        }
    )
    model = bmb.Model("censored(y, status) ~ predictor", data)
    idata = model.fit(draws=4, chains=2)

    response = model.response_term.label
    original_model = model.backend.model
    original_response = original_model[response]
    original_y_data = original_model["y_data"].get_value().copy()
    original_status_data = original_model["status_data"].get_value().copy()

    in_sample = model.predict(idata, kind="response", inplace=False, random_seed=1234)
    in_sample_samples = in_sample.posterior_predictive[response].to_numpy()
    assert in_sample_samples.shape == (2, 4, len(data))

    in_sample_conditional = model.predict(
        idata, kind="response_conditional", inplace=False, random_seed=1234
    )
    in_sample_conditional_samples = in_sample_conditional.posterior_predictive[response].to_numpy()
    assert (in_sample_conditional_samples[..., 0] <= data["y"].iloc[0]).all()
    assert (in_sample_conditional_samples[..., 2] >= data["y"].iloc[2]).all()

    result = model.predict(idata, data=data, kind="response", inplace=False, random_seed=1234)
    samples = result.predictions[response].to_numpy()

    assert samples.shape == (2, 4, len(data))

    conditional = model.predict(
        idata, data=data, kind="response_conditional", inplace=False, random_seed=1234
    )
    conditional_samples = conditional.predictions[response].to_numpy()
    assert (conditional_samples[..., 0] <= data["y"].iloc[0]).all()
    assert (conditional_samples[..., 2] >= data["y"].iloc[2]).all()
    assert model.backend.model is original_model
    assert model.backend.model[response] is original_response
    np.testing.assert_array_equal(model.backend.model["y_data"].get_value(), original_y_data)
    np.testing.assert_array_equal(
        model.backend.model["status_data"].get_value(), original_status_data
    )

    likelihood = model.compute_log_likelihood(idata, data=data, inplace=False)
    assert likelihood.log_likelihood[response].shape == (2, 4, len(data))

    missing_status = data.drop(columns="status")
    with pytest.raises(ValueError, match="Censored response log-likelihood requires variables"):
        model.compute_log_likelihood(idata, data=missing_status, inplace=False)


def test_out_of_sample_truncated_response_predictions(mock_pymc_sample):
    data = pd.DataFrame(
        {
            "predictor": [-1.0, 0.0, 1.0],
            "y": [-0.5, 0.0, 0.5],
            "lower": [-1.0, -1.5, -2.0],
            "upper": [1.0, 1.5, 2.0],
        }
    )
    model = bmb.Model("truncated(y, lower, upper) ~ predictor", data)
    idata = model.fit(draws=100, chains=2)

    response = model.response_term.label
    original_model = model.backend.model
    original_response = original_model[response]
    original_y_data = original_model["y_data"].get_value().copy()
    original_lower_data = original_model["lower_data"].get_value().copy()
    original_upper_data = original_model["upper_data"].get_value().copy()

    result = model.predict(idata, data=data, kind="response", inplace=False, random_seed=1234)
    samples = result.predictions[response].to_numpy()

    outside_bounds = (samples <= data["lower"].to_numpy()[None, None, :]) | (
        samples >= data["upper"].to_numpy()[None, None, :]
    )
    assert outside_bounds.any()

    conditional = model.predict(
        idata, data=data, kind="response_conditional", inplace=False, random_seed=1234
    )
    conditional_samples = conditional.predictions[response].to_numpy()
    assert (conditional_samples > data["lower"].to_numpy()[None, None, :]).all()
    assert (conditional_samples < data["upper"].to_numpy()[None, None, :]).all()

    assert model.backend.model is original_model
    assert model.backend.model[response] is original_response
    np.testing.assert_array_equal(model.backend.model["y_data"].get_value(), original_y_data)
    np.testing.assert_array_equal(
        model.backend.model["lower_data"].get_value(), original_lower_data
    )
    np.testing.assert_array_equal(
        model.backend.model["upper_data"].get_value(), original_upper_data
    )

    likelihood = model.compute_log_likelihood(idata, data=data, inplace=False)
    assert likelihood.log_likelihood[response].shape == (2, 100, len(data))

    missing_bounds = data.drop(columns="upper")
    result = model.predict(idata, data=missing_bounds, kind="response", inplace=False)
    assert result.predictions[response].shape == (2, 100, len(data))

    with pytest.raises(ValueError, match="Use kind='response' for unconditional predictions"):
        model.predict(idata, data=missing_bounds, kind="response_conditional", inplace=False)

    with pytest.raises(
        ValueError, match="Truncated response log-likelihood requires bound variables"
    ):
        model.compute_log_likelihood(idata, data=missing_bounds, inplace=False)


def test_sparse_dot_out_of_sample_prediction(mock_pymc_sample, monkeypatch):
    data = pd.DataFrame(
        {
            "y": [0.1, 0.3, -0.2, 0.5, 0.7, -0.4],
            "x": [1, 2, 3, 4, 5, 6],
            "group": ["a", "a", "b", "b", "c", "c"],
        }
    )
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", True)
    model = bmb.Model("y ~ x + (1 + x|group)", data)
    idata = model.fit(draws=4, chains=2)

    assert set(model.backend.model.named_vars) >= {
        "mu__group_specific_data",
        "mu__group_specific_indices",
        "mu__group_specific_indptr",
        "mu__group_specific_ncols",
    }
    assert "1|group_data" not in model.backend.model.named_vars
    assert "x|group_data" not in model.backend.model.named_vars

    result = model.predict(idata, data=data.head(3), kind="response", inplace=False)

    assert result.predictions["mu"].shape == (2, 4, 3)
    assert set(result.predictions_constant_data) >= {
        "mu__group_specific_data",
        "mu__group_specific_indices",
        "mu__group_specific_indptr",
        "mu__group_specific_ncols",
    }


@pytest.mark.parametrize("out_of_sample", [False, True])
def test_predict_constant_parameter(out_of_sample, mock_pymc_sample):
    data = pd.DataFrame({"y": [0.2, -0.5, 1.1, 0.7], "x": [-1.0, 0.0, 1.0, 2.0]})
    model = bmb.Model("y ~ x", data, priors={"sigma": 1})
    idata = model.fit(chains=2, draws=20)

    if out_of_sample:
        new_data = pd.DataFrame({"x": [0.5, 1.5, 1.75]})
    else:
        new_data = None

    result = model.predict(idata, data=new_data, kind="response", inplace=False, random_seed=1234)

    if out_of_sample:
        assert result.predictions["y"].shape == (2, 20, 3)
    else:
        assert result.posterior_predictive["y"].shape == (2, 20, 4)

    np.testing.assert_allclose(result.constant_data["sigma"], 1)
    assert "sigma" not in result.posterior


@pytest.mark.parametrize("kind", ["response_params", "response"])
@pytest.mark.parametrize("out_of_sample", [False, True])
@pytest.mark.parametrize(
    "draws, expected_draws",
    [
        (5, [0, 4, 8, 12, 16]),
        (np.int64(5), [0, 4, 8, 12, 16]),
        # The exact number of draws is returned, even when it does not divide the total
        (12, [0, 1, 3, 5, 6, 8, 10, 11, 13, 15, 16, 18]),
        (20, list(range(20))),
    ],
)
def test_predict_draws(kind, out_of_sample, draws, expected_draws, mock_pymc_sample):
    data = pd.DataFrame({"y": [0.2, -0.5, 1.1, 0.7], "x": [-1.0, 0.0, 1.0, 2.0]})
    model = bmb.Model("y ~ x", data)
    idata = model.fit(chains=2, draws=20)
    new_data = pd.DataFrame({"x": [0.5, 1.5, 1.75]}) if out_of_sample else None

    result = model.predict(
        idata, kind=kind, data=new_data, inplace=False, random_seed=1234, draws=draws
    )

    # The same draws are kept in each chain, in every group with a 'draw' dimension
    n_draws = len(expected_draws)
    thinned_groups = 0
    for group in result.children:
        if "draw" in result[group].dims:
            thinned_groups += 1
            np.testing.assert_array_equal(result[group]["draw"], expected_draws)
        elif group in idata.children:
            # Groups without a 'draw' dimension are not modified
            xr.testing.assert_identical(result[group].dataset, idata[group].dataset)
    assert thinned_groups > 0

    np.testing.assert_array_equal(
        result.posterior["Intercept"], idata.posterior["Intercept"].isel(draw=expected_draws)
    )
    if out_of_sample:
        assert result.predictions["mu"].shape == (2, n_draws, 3)
        if kind == "response":
            assert result.predictions["y"].shape == (2, n_draws, 3)
    else:
        assert result.posterior["mu"].shape == (2, n_draws, 4)
        if kind == "response":
            assert result.posterior_predictive["y"].shape == (2, n_draws, 4)

    # The original object is not modified
    assert idata.posterior.sizes["draw"] == 20


@pytest.mark.parametrize(
    "thin_factor, expected_draws", [(1, list(range(20))), (4, [0, 4, 8, 12, 16]), (7, [0, 7, 14])]
)
def test_predict_thin(thin_factor, expected_draws, mock_pymc_sample):
    data = pd.DataFrame({"y": [0.2, -0.5, 1.1, 0.7], "x": [-1.0, 0.0, 1.0, 2.0]})
    model = bmb.Model("y ~ x", data)
    idata = model.fit(chains=2, draws=20)

    result = model.predict(idata, kind="response", inplace=False, thin=thin_factor)

    np.testing.assert_array_equal(result.posterior["draw"], expected_draws)
    np.testing.assert_array_equal(
        result.posterior["Intercept"], idata.posterior["Intercept"].isel(draw=expected_draws)
    )
    assert result.posterior_predictive["y"].shape == (2, len(expected_draws), 4)
    assert idata.posterior.sizes["draw"] == 20


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"draws": 5}, "'draws' can only be used with 'inplace=False'"),
        ({"thin": 2}, "'thin' can only be used with 'inplace=False'"),
        ({"thin": 0, "inplace": False}, "'thin' must be a positive integer"),
        ({"draws": 5, "thin": 2, "inplace": False}, "'draws' and 'thin' cannot be used"),
        ({"draws": 0, "inplace": False}, "'draws' must be a positive integer"),
        ({"draws": 2.5, "inplace": False}, "'draws' must be a positive integer"),
        ({"draws": True, "inplace": False}, "'draws' must be a positive integer"),
        ({"draws": 21, "inplace": False}, "cannot be larger than the number of posterior draws"),
    ],
)
def test_predict_draws_errors(kwargs, match, mock_pymc_sample):
    data = pd.DataFrame({"y": [0.2, -0.5, 1.1, 0.7], "x": [-1.0, 0.0, 1.0, 2.0]})
    model = bmb.Model("y ~ x", data)
    idata = model.fit(chains=2, draws=20)

    with pytest.raises(ValueError, match=match):
        model.predict(idata, kind="response", **kwargs)


def test_predict_offset(mock_pymc_sample):
    # Simple case
    data = bmb.load_data("carclaims")
    model = bmb.Model("numclaims ~ offset(np.log(exposure))", data, family="poisson", link="log")
    model.build()
    assert_ip_dlogp(model)
    idata = model.fit(chains=2)
    model.predict(idata)
    model.predict(idata, kind="response")

    # More complex case
    rng = np.random.default_rng(121195)
    data = pd.DataFrame(
        {
            "y": rng.poisson(20, size=100),
            "x": rng.normal(size=100),
            "group": np.tile(np.arange(10), 10),
        }
    )
    data["time"] = data["y"] - rng.normal(loc=1, size=100)
    model = bmb.Model("y ~ offset(np.log(time)) + x + (1 | group)", data, family="poisson")
    model.build()
    assert_ip_dlogp(model)
    idata = model.fit(chains=2)
    model.predict(idata)
    assert "1|group_offset" not in idata.posterior
    model.predict(idata, kind="response")
    assert "1|group_offset" not in idata.posterior


def test_out_of_sample_prediction_accepts_fractional_integer_predictor(mock_pymc_sample):
    data = pd.DataFrame({"y": [1.2, 1.8, 3.1, 3.9], "x": [1, 2, 3, 4]})
    model = bmb.Model("y ~ x", data)
    idata = model.fit(draws=4, chains=2)

    prediction_data = pd.DataFrame({"x": [1.5, 2.5]})
    result = model.predict(idata, data=prediction_data, inplace=False)

    assert result.predictions["mu"].shape == (2, 4, 2)
    assert model.backend.model["x_data"].dtype == "float64"


def test_categorical_prediction_without_response_column(mock_pymc_sample):
    data = pd.DataFrame(
        {
            "choice": ["fish", "other", "invertebrate", "fish"],
            "length": [10, 12, 9, 11],
        }
    )
    model = bmb.Model("choice ~ length", data, family="categorical")
    idata = model.fit(draws=4, chains=2)

    result = model.predict(idata, data=pd.DataFrame({"length": [10.5, 11.5]}), inplace=False)

    assert result.predictions["p"].shape == (2, 4, 2, 3)


def test_binary_categorical_prediction_without_response_column(mock_pymc_sample):
    data = pd.DataFrame(
        {
            "vote": ["clinton", "trump", "clinton", "trump"],
            "age": [21, 35, 47, 61],
        }
    )
    model = bmb.Model("vote[clinton] ~ age", data, family="bernoulli")
    idata = model.fit(draws=4, chains=2)

    result = model.predict(idata, data=pd.DataFrame({"age": [30, 50]}), inplace=False)

    assert model.response_term.levels is None
    assert model.response_term.reference == "clinton"
    assert result.predictions["p"].shape == (2, 4, 2)

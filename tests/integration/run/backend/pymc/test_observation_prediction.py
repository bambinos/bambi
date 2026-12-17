"""Integration tests for family-specific observation predictions and likelihoods."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy import special, stats

import bambi as bmb


@pytest.fixture
def new_counts():
    """Provide new observations and totals for count response tests."""
    return pd.DataFrame(
        {
            "x": [-1.2, 0.1, 1.75],
            "n": [4, 7, 11],
            "c1": [1, 4, 2],
            "c2": [2, 1, 6],
            "c3": [1, 2, 3],
        }
    )


@pytest.fixture
def truncated_model_draws(mock_pymc_sample):
    data = pd.DataFrame(
        {
            "predictor": [-1.0, 0.0, 1.0, -0.5, 0.5, 1.5],
            "y": [-0.5, 0.0, 0.5, -0.25, 0.25, 0.75],
            "lower": [-1.0, -1.5, -2.0, -1.0, -1.5, -2.0],
            "upper": [1.0, 1.5, 2.0, 1.0, 1.5, 2.0],
        }
    )
    model = bmb.Model("truncated(y, lower, upper) ~ predictor", data)
    idata = model.fit(draws=100, chains=2)
    return model, idata, data


@pytest.fixture
def censored_model_draws(mock_pymc_sample):
    data = pd.DataFrame(
        {
            "predictor": [-1.0, 0.0, 1.0, -0.5, 0.5, 1.5],
            "y": [0.0, 0.5, 1.0, 0.2, 0.7, 1.2],
            "status": ["left", "none", "right", "none", "left", "right"],
        }
    )
    model = bmb.Model("censored(y, status) ~ predictor", data)
    idata = model.fit(draws=10, chains=2)
    return model, idata, data


@pytest.fixture
def competing_risks_model_draws(competing_risks_data):
    model = bmb.Model("risks(time, status, cause) ~ 1", competing_risks_data, family="exponential")
    model.build()
    posterior = xr.Dataset(
        {
            "Intercept": (
                ("chain", "draw", "cause_dim"),
                np.broadcast_to(np.log([2.0, 4.0]), (2, 5, 2)).copy(),
            )
        },
        coords={"cause_dim": ["cause_a", "cause_b"]},
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})
    new_data = competing_risks_data.iloc[[1, 2, 4]].assign(time=[1.5, 2.5, 3.5])
    return model, idata, new_data


@pytest.mark.parametrize("trials, extra", [("n", 0), ("n + 2", 2)])
def test_binomial_trials_can_also_be_a_predictor(data_beetle, trials, extra):
    """Keep the predictor and evaluated trial counts separate during prediction."""
    model = bmb.Model(f"prop(y, {trials}) ~ 0 + n", data_beetle, family="binomial")
    model.build()
    posterior = xr.Dataset({"n": (("chain", "draw"), [[0.1]])})
    idata = xr.DataTree.from_dict({"posterior": posterior})
    new_data = pd.DataFrame({"n": [7, 9]})

    result = model.predict(idata, data=new_data, inplace=False)

    constants = result.predictions_constant_data
    np.testing.assert_array_equal(constants["n_data"], new_data["n"])
    np.testing.assert_array_equal(constants["y__trials_data"], new_data["n"] + extra)
    np.testing.assert_allclose(
        result.predictions["p"].squeeze(), special.expit(0.1 * new_data["n"])
    )


@pytest.mark.parametrize("trials", ["variable", "constant"])
def test_binomial_response_prediction_respects_trials(data_beetle, mock_pymc_sample, trials):
    """Test binomial response predictions respect observation-specific or fixed trials."""
    new_data = data_beetle.head(5).copy()

    if trials == "variable":
        formula = "prop(y, n) ~ x"
        upper = new_data["n"].to_numpy()
    else:
        formula = "p(y, 62) ~ x"
        upper = 62

    model = bmb.Model(formula, data_beetle, family="binomial")
    idata = model.fit(draws=10, chains=2)

    result = model.predict(idata, kind="response", data=new_data, inplace=False)
    samples = result.predictions["y"]

    # Predicted counts must be valid for the supplied number of trials.
    assert samples.shape == (2, 10, len(new_data))
    assert np.issubdtype(samples.dtype, np.integer)
    assert ((samples >= 0) & (samples <= upper)).all()


def test_multinomial_prediction_uses_new_predictors_and_totals(vector_counts, new_counts):
    """Test multinomial probabilities, counts, and log-likelihood with new totals."""
    model = bmb.Model("counts(c1, c2, c3, n=n) ~ 0 + x", vector_counts, family="multinomial")
    model.build()

    slopes = np.array([0.6, -0.4])
    coefficients = slopes + 0.05 * np.arange(10).reshape(2, 5, 1)
    dim = "c1_c2_c3_dim_reduced"
    posterior = xr.Dataset(
        {"x": (("chain", "draw", dim), coefficients)},
        coords={dim: ["c2", "c3"]},
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})

    result = model.predict(
        idata, data=new_counts[["x", "n"]], kind="response", inplace=False, random_seed=22
    )
    likelihood = model.compute_log_likelihood(idata, data=new_counts, inplace=False)

    logits = (
        np.concatenate(
            [np.zeros((*coefficients.shape[:2], 1)), coefficients],
            axis=-1,
        )[:, :, None, :]
        * new_counts["x"].to_numpy()[None, None, :, None]
    )
    expected_p = special.softmax(logits, axis=-1)

    counts = new_counts[["c1", "c2", "c3"]].to_numpy()
    expected_logp = stats.multinomial.logpmf(counts, n=new_counts["n"], p=expected_p)

    predictions = result.predictions
    samples = predictions[model.response_term.name].to_numpy()

    # Predicted counts are nonnegative integers that sum to the supplied totals.
    assert samples.shape == (2, 5, len(new_counts), 3)
    assert np.issubdtype(samples.dtype, np.integer)
    assert (samples >= 0).all()
    np.testing.assert_array_equal(
        samples.sum(axis=-1),
        np.broadcast_to(new_counts["n"].to_numpy(), samples.shape[:-1]),
    )

    # Category probabilities match the multinomial-logit model.
    assert predictions["p"].dims == ("chain", "draw", "__obs__", "c1_c2_c3_dim")
    np.testing.assert_array_equal(predictions["p"]["c1_c2_c3_dim"], ["c1", "c2", "c3"])
    np.testing.assert_allclose(predictions["p"], expected_p)

    # Log-likelihood agrees with SciPy for the new response counts.
    np.testing.assert_allclose(likelihood.log_likelihood["c1_c2_c3"], expected_logp)


def test_dirichlet_multinomial_prediction_uses_new_predictors_and_totals(vector_counts, new_counts):
    """Test Dirichlet-multinomial concentrations, counts, and log-likelihood."""
    model = bmb.Model(
        "counts(c1, c2, c3, n=n) ~ 0 + x",
        vector_counts,
        family="dirichlet_multinomial",
    )
    model.build()

    levels = ["c1", "c2", "c3"]
    slopes = np.array([0.25, 0.6, -0.4])
    coefficients = slopes + 0.05 * np.arange(10).reshape(2, 5, 1)
    dim = "c1_c2_c3_dim"
    posterior = xr.Dataset(
        {"x": (("chain", "draw", dim), coefficients)},
        coords={dim: levels},
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})

    result = model.predict(
        idata, data=new_counts[["x", "n"]], kind="response", inplace=False, random_seed=22
    )
    likelihood = model.compute_log_likelihood(idata, data=new_counts, inplace=False)

    expected_a = np.exp(
        coefficients[:, :, None, :] * new_counts["x"].to_numpy()[None, None, :, None]
    )

    counts = new_counts[levels].to_numpy()
    expected_logp = stats.dirichlet_multinomial.logpmf(
        counts,
        alpha=expected_a,
        n=new_counts["n"].to_numpy(),
    )

    predictions = result.predictions
    samples = predictions[model.response_term.name].to_numpy()

    # Predicted counts are nonnegative integers that sum to the supplied totals.
    assert samples.shape == (2, 5, len(new_counts), 3)
    assert np.issubdtype(samples.dtype, np.integer)
    assert (samples >= 0).all()
    np.testing.assert_array_equal(
        samples.sum(axis=-1),
        np.broadcast_to(new_counts["n"].to_numpy(), samples.shape[:-1]),
    )

    # Concentration parameters match the log-linear Dirichlet-multinomial model.
    assert predictions["a"].dims == ("chain", "draw", "__obs__", "c1_c2_c3_dim")
    np.testing.assert_array_equal(predictions["a"]["c1_c2_c3_dim"], levels)
    np.testing.assert_allclose(predictions["a"], expected_a)

    # Log-likelihood agrees with SciPy for the new response counts.
    np.testing.assert_allclose(
        likelihood.log_likelihood["c1_c2_c3"],
        expected_logp,
    )


def test_poisson_prediction_and_log_likelihood_use_new_exposures():
    """Test Poisson predictions and log-likelihood use updated exposure offsets."""
    data = pd.DataFrame({"claims": [2, 4, 3], "exposure": [1.0, 2.0, 3.0]})
    model = bmb.Model("claims ~ offset(np.log(exposure))", data, family="poisson", link="log")
    model.build()
    posterior = xr.Dataset({"Intercept": (("chain", "draw"), [[np.log(2.0)]])})
    idata = xr.DataTree.from_dict({"posterior": posterior})
    new_data = pd.DataFrame({"claims": [9, 1], "exposure": [4.0, 0.5]})

    prediction = model.predict(idata, data=new_data[["exposure"]], inplace=False)
    expected = 2 * new_data["exposure"].to_numpy()
    np.testing.assert_allclose(prediction.predictions["mu"], expected[None, None, :])

    # The same updated rate determines the likelihood of the new observations.
    likelihood = model.compute_log_likelihood(idata, data=new_data, inplace=False)
    logp = stats.poisson.logpmf(new_data["claims"], expected)
    np.testing.assert_allclose(likelihood.log_likelihood["claims"], logp[None, None, :])


def test_cumulative_prediction_with_group_specific_thresholds():
    """Test cumulative probabilities and likelihood with group-specific thresholds."""
    levels = ["low", "mid", "high"]
    data = pd.DataFrame(
        {
            "y": pd.Categorical(levels * 2, categories=levels, ordered=True),
            "x": [-1.0, 0.0, 1.0, -0.5, 0.5, 1.5],
            "z": [0.0, -1.0, 1.0, 0.5, 1.5, 0.0],
            "site": ["a", "b"] * 3,
        }
    )
    formula = bmb.Formula("y ~ 0 + x", "threshold ~ 0 + z + (1 | site)")
    model = bmb.Model(
        formula,
        data,
        family="cumulative",
        link={"p": "logit", "threshold": "identity"},
        noncentered=False,
    )
    model.build()
    dims = ("chain", "draw")
    threshold_slope = np.array([0.4, -0.6])
    group_thresholds = np.array([[-0.8, 0.2], [0.3, -0.1]])
    slope = 0.5
    posterior = xr.Dataset(
        {
            "x": (dims, [[slope]]),
            "threshold_z": ((*dims, "threshold_dim"), threshold_slope[None, None, :]),
            "threshold_1|site_sigma": ((*dims, "threshold_dim"), [[[0.5, 0.6]]]),
            "threshold_1|site": (
                (*dims, "site_dim", "threshold_dim"),
                group_thresholds[None, None, :, :],
            ),
        },
        coords={"threshold_dim": ["low->mid", "mid->high"], "site_dim": ["a", "b"]},
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})
    new_data = data.iloc[[1, 0, 3]].assign(x=[0.3, -0.8, 1.2], z=[-0.3, 0.7, -1.2])

    result = model.predict(
        idata,
        data=new_data[["x", "z", "site"]],
        kind="response",
        inplace=False,
        random_seed=42,
    ).predictions

    # Thresholds combine observation-level and group-specific contributions.
    raw = np.outer(new_data["z"], threshold_slope) + group_thresholds[[1, 0, 1]]
    thresholds = np.column_stack([raw[:, 0], raw[:, 0] + np.logaddexp(0, raw[:, 1])])
    cdf = special.expit(thresholds - slope * new_data["x"].to_numpy()[:, None])
    expected = np.column_stack([cdf[:, 0], cdf[:, 1] - cdf[:, 0], 1 - cdf[:, 1]])
    np.testing.assert_allclose(result["threshold"], thresholds[None, None, :, :])
    np.testing.assert_array_equal(result["y_dim"], levels)
    np.testing.assert_allclose(result["p"], expected[None, None, :, :])
    assert result["y"].shape == (1, 1, 3)
    assert np.isin(result["y"], [0, 1, 2]).all()

    # Observed-category probabilities determine the log-likelihood.
    likelihood = model.compute_log_likelihood(idata, data=new_data, inplace=False)
    logp = np.log(expected[np.arange(len(new_data)), new_data["y"].cat.codes])
    np.testing.assert_allclose(likelihood.log_likelihood["y"], logp[None, None, :])


def test_ordered_stereotype_prediction_with_modeled_scores(ordinal_data):
    """Test modeled stereotype scores produce correct ordinal probabilities."""
    data = ordinal_data
    formula = bmb.Formula("y ~ 0 + x", "alpha ~ 0 + z", "delta ~ 0 + z")
    model = bmb.Model(
        formula, data, family="osm", link={"p": "logit", "alpha": "identity", "delta": "softmax"}
    )
    model.build()
    dims = ("chain", "draw")
    alpha_slope = np.array([0.2, -0.4, 0.7])
    delta_slope = np.array([-0.3, 0.5])
    slope = 0.6
    levels = data["y"].cat.categories
    posterior = xr.Dataset(
        {
            "x": (dims, [[slope]]),
            "alpha_z": ((*dims, "y_dim_reduced"), alpha_slope[None, None, :]),
            "delta_z": ((*dims, "delta_dim_reduced"), delta_slope[None, None, :]),
        },
        coords={"y_dim_reduced": levels[1:], "delta_dim_reduced": ["M->O", "O->N"]},
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})
    new_data = data.iloc[[2, 0]].assign(x=[-0.4, 1.2], z=[1.0, -0.8])

    result = model.predict(idata, data=new_data[["x", "z"]], inplace=False).predictions
    alpha = np.outer(new_data["z"], alpha_slope)
    # Modeled category scores and intercepts determine the expected probabilities.
    delta_logits = np.outer(new_data["z"], delta_slope)
    delta = special.softmax(np.column_stack([np.zeros(len(new_data)), delta_logits]), axis=-1)
    scores = np.column_stack(
        [np.zeros(len(new_data)), np.cumsum(delta[:, :-1], axis=-1), np.ones(len(new_data))]
    )
    intercepts = np.column_stack([np.zeros(len(new_data)), alpha])
    eta = slope * new_data["x"].to_numpy()
    logits = intercepts + eta[:, None] * scores
    expected = special.softmax(logits, axis=-1)
    np.testing.assert_allclose(result["alpha"], alpha[None, None, :, :])
    np.testing.assert_allclose(result["delta"], delta[None, None, :, :])
    np.testing.assert_array_equal(result["y_dim"], levels)
    np.testing.assert_allclose(result["p"], expected[None, None, :, :])

    # Observed-category probabilities also determine the log-likelihood.
    likelihood = model.compute_log_likelihood(idata, data=new_data, inplace=False)
    logp = np.log(expected[np.arange(len(new_data)), new_data["y"].cat.codes])
    np.testing.assert_allclose(likelihood.log_likelihood["y"], logp[None, None, :])


@pytest.mark.parametrize("family", ["ordered_beta", "zero_one_inflated_beta"])
def test_bounded_beta_predictive_includes_point_masses(zero_one_data, family):
    """Test bounded-beta predictions include both endpoints and interior values."""

    if family == "ordered_beta":
        priors = {"kappa": 5, "cut0": -0.5, "logdelta": 0}
    else:
        priors = {"kappa": 5, "zoi": 0.6, "coi": 0.5}

    model = bmb.Model("y ~ 1", zero_one_data.iloc[:3], family=family, priors=priors)
    model.build()

    draws = xr.Dataset({"Intercept": (("chain", "draw"), np.zeros((1, 64)))})
    idata = xr.DataTree.from_dict({"posterior": draws})

    result = model.predict(idata, kind="response", inplace=False, random_seed=42)

    # The response mixes point masses at zero and one with interior draws.
    values = result["posterior_predictive"]["y"].to_numpy()
    assert ((0 <= values) & (values <= 1)).all()
    assert (values == 0).any() and (values == 1).any()
    assert ((0 < values) & (values < 1)).any()


def test_vonmises_prediction_has_angular_support(angular_response, mock_pymc_sample):
    """Test von Mises response draws remain within the angular support."""
    data = angular_response
    model = bmb.Model("y1 ~ y2", data, family="vonmises")
    idata = model.fit(draws=13, chains=2, random_seed=31)

    result = model.predict(
        idata, data=data.iloc[:6], kind="response", inplace=False, random_seed=31
    )

    angles = result["predictions"]["y1"]
    assert angles.shape == (2, 13, 6)
    assert ((-np.pi <= angles) & (angles <= np.pi)).all()


def test_distributional_gamma_splines_predict_positive_parameters(positive_response):
    """Test Gamma spline predictors produce positive parameters and valid densities."""
    data = positive_response
    model = bmb.Model(
        bmb.Formula("y1 ~ cr(y2, df=4)", "alpha ~ cr(y3, df=4)"),
        data,
        family="gamma",
        link={"mu": "log", "alpha": "log"},
    )
    model.build()
    prior = model.prior_predictive(draws=15, random_seed=23)
    idata = xr.DataTree.from_dict({"posterior": prior["prior"].dataset})
    new_data = data.iloc[[1, 3, 5, 7, 9, 11]]

    predicted = model.predict(idata, data=new_data, inplace=False)["predictions"]
    density = model.compute_log_likelihood(idata, data=new_data, inplace=False)["log_likelihood"][
        "y1"
    ]

    # Both log-linked distributional parameters must be positive.
    mu, alpha = predicted["mu"].values, predicted["alpha"].values
    assert mu.shape == alpha.shape == (1, 15, len(new_data))
    assert (mu > 0).all() and (alpha > 0).all()
    np.testing.assert_allclose(density, stats.gamma.logpdf(new_data["y1"], alpha, scale=mu / alpha))


def test_truncated_response_prediction_respects_scalar_bounds(mock_pymc_sample):
    """Test conditional response predictions satisfy fixed truncation bounds."""
    data = pd.DataFrame({"x": np.linspace(-1, 1, 12), "y": np.linspace(-0.5, 0.5, 12)})
    priors = {
        "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
        "x": bmb.Prior("Normal", mu=0, sigma=1),
        "sigma": bmb.Prior("HalfNormal", sigma=1),
    }
    model = bmb.Model("truncated(y, -5, 5) ~ x", data, priors=priors)
    idata = model.fit(draws=10, chains=2)
    new_data = data.head(6)

    result = model.predict(idata, kind="response_conditional", data=new_data, inplace=False)
    samples = result.predictions["y"]

    # Conditional draws must remain within the specified truncation interval.
    assert samples.shape == (2, 10, len(new_data))
    assert ((samples > -5) & (samples < 5)).all()


def test_truncated_response_prediction_conditional_vs_unconditional(truncated_model_draws):
    """Test truncation limits apply to conditional but not unconditional predictions."""
    model, idata, data = truncated_model_draws
    response = model.response_term.label

    unconditional = model.predict(
        idata, data=data, kind="response", inplace=False, random_seed=1234
    ).predictions[response]
    conditional = model.predict(
        idata, data=data, kind="response_conditional", inplace=False, random_seed=1234
    ).predictions[response]
    lower = data["lower"].to_numpy()
    upper = data["upper"].to_numpy()

    # Only conditional draws are restricted to the observation-specific interval.
    assert unconditional.shape == conditional.shape == (2, 100, len(data))
    assert ((unconditional <= lower) | (unconditional >= upper)).any()
    assert ((conditional > lower) & (conditional < upper)).all()


def test_truncated_out_of_sample_operations_preserve_backend(truncated_model_draws):
    """Test out-of-sample truncated predictions leave the fitted backend unchanged."""
    model, idata, data = truncated_model_draws
    response = model.response_term.label
    original_model = model.backend.model
    original_response = original_model[response]
    original_data = {
        name: original_model[name].get_value().copy()
        for name in ("y_data", "y__lb_data", "y__ub_data")
    }

    model.predict(idata, data=data, kind="response", inplace=False, random_seed=1234)
    model.predict(idata, data=data, kind="response_conditional", inplace=False, random_seed=1234)
    model.compute_log_likelihood(idata, data=data, inplace=False)

    # Predictions and log-likelihood must not replace the original response or data.
    assert model.backend.model is original_model
    assert model.backend.model[response] is original_response
    for name, values in original_data.items():
        np.testing.assert_array_equal(original_model[name].get_value(), values)


def test_truncated_prediction_missing_bounds(truncated_model_draws):
    """Test unconditional predictions allow missing bounds but conditional ones reject them."""
    model, idata, data = truncated_model_draws
    response = model.response_term.label
    missing_bounds = data.drop(columns="upper")

    result = model.predict(idata, data=missing_bounds, kind="response", inplace=False)

    assert result.predictions[response].shape == (2, 100, len(data))
    with pytest.raises(ValueError, match="Use kind='response' for unconditional predictions"):
        model.predict(idata, data=missing_bounds, kind="response_conditional", inplace=False)


def test_truncated_log_likelihood_requires_bounds(truncated_model_draws):
    """Test truncated log-likelihood requires bound variables in new data."""
    model, idata, data = truncated_model_draws
    response = model.response_term.label

    result = model.compute_log_likelihood(idata, data=data, inplace=False)

    assert result.log_likelihood[response].shape == (2, 100, len(data))
    with pytest.raises(
        ValueError, match="Truncated response log-likelihood requires bound variables"
    ):
        model.compute_log_likelihood(idata, data=data.drop(columns="upper"), inplace=False)


@pytest.mark.parametrize("out_of_sample", [False, True])
@pytest.mark.parametrize("kind", ["response", "response_conditional"])
def test_censored_response_predictions(censored_model_draws, out_of_sample, kind):
    """Test censored response predictions have correct shapes and conditional limits."""
    model, idata, data = censored_model_draws

    if out_of_sample:
        result = model.predict(idata, data=data, kind=kind, inplace=False, random_seed=1234)
        samples = result.predictions[model.response_term.label]
    else:
        result = model.predict(idata, kind=kind, inplace=False, random_seed=1234)
        samples = result.posterior_predictive[model.response_term.label]

    assert samples.shape == (2, 10, len(data))

    if kind == "response_conditional":
        # Left- and right-censored observations respect their observed limits.
        left = data["status"].eq("left").to_numpy()
        right = data["status"].eq("right").to_numpy()
        assert (samples.to_numpy()[..., left] <= data.loc[left, "y"].to_numpy()).all()
        assert (samples.to_numpy()[..., right] >= data.loc[right, "y"].to_numpy()).all()


def test_censored_out_of_sample_operations_preserve_backend(censored_model_draws):
    """Test out-of-sample censored predictions do not mutate the fitted PyMC model."""
    model, idata, data = censored_model_draws
    response = model.response_term.label
    original_model = model.backend.model
    original_response = original_model[response]
    original_y_data = original_model["y_data"].get_value().copy()
    original_status_data = original_model["y__status_data"].get_value().copy()

    model.predict(idata, data=data, kind="response", inplace=False, random_seed=1234)
    model.predict(idata, data=data, kind="response_conditional", inplace=False, random_seed=1234)
    model.compute_log_likelihood(idata, data=data, inplace=False)

    # Temporary prediction data must not alter the fitted model or its containers.
    assert model.backend.model is original_model
    assert model.backend.model[response] is original_response
    np.testing.assert_array_equal(original_model["y_data"].get_value(), original_y_data)
    np.testing.assert_array_equal(
        original_model["y__status_data"].get_value(), original_status_data
    )


def test_censored_log_likelihood_requires_status(censored_model_draws):
    """Test censored log-likelihood requires the response status in new data."""
    model, idata, data = censored_model_draws
    response = model.response_term.label

    result = model.compute_log_likelihood(idata, data=data, inplace=False)

    assert result.log_likelihood[response].shape == (2, 10, len(data))
    with pytest.raises(ValueError, match="Censored response log-likelihood requires variables"):
        model.compute_log_likelihood(idata, data=data.drop(columns="status"), inplace=False)


def test_constrained_prediction_obeys_bounds_and_seed(mock_pymc_sample):
    """Test constrained response predictions respect bounds and are reproducible."""
    data = pd.DataFrame({"y": [-0.1, 0.0, 0.1, -0.05, 0.05], "x": np.linspace(-1, 1, 5)})
    model = bmb.Model("constrained(y, -0.2, 0.2) ~ x", data, priors={"sigma": 1})
    idata = model.fit(draws=20, chains=2)
    kwargs = {"data": data[["x"]], "kind": "response", "inplace": False, "random_seed": 42}

    first = model.predict(idata, **kwargs).predictions["y"]
    second = model.predict(idata, **kwargs).predictions["y"]

    # Fixed seeds reproduce draws that always lie inside the constraint interval.
    assert first.shape == (2, 20, len(data))
    np.testing.assert_array_equal(first, second)
    assert ((first > -0.2) & (first < 0.2)).all()


def test_competing_risks_predicts_time_and_cause(competing_risks_model_draws):
    """Test competing-risks predictions contain positive times and valid causes."""
    model, idata, new_data = competing_risks_model_draws

    result = model.predict(
        idata, data=new_data[["x"]], kind="time_and_cause", inplace=False, random_seed=42
    )
    predictions = result.predictions

    assert predictions["time_time"].shape == (2, 5, len(new_data))
    assert (predictions["time_time"] > 0).all()
    assert np.isin(predictions["time_cause"], [1, 2]).all()


def test_competing_risks_conditional_prediction_requires_follow_up(competing_risks_model_draws):
    """Test competing-risks conditional predictions respect follow-up times."""
    model, idata, new_data = competing_risks_model_draws

    result = model.predict(
        idata, data=new_data, kind="response_conditional", inplace=False, random_seed=42
    )

    # The first observation is right-censored at time 1.5.
    assert (result.predictions["time"].isel(__obs__=0) >= 1.5).all()
    with pytest.raises(ValueError, match="Conditional competing-risks predictions require"):
        model.predict(idata, data=new_data[["x"]], kind="response_conditional", inplace=False)


def test_competing_risks_log_likelihood_requires_event_data(competing_risks_model_draws):
    """Test competing-risks log-likelihood uses event times and causes."""
    model, idata, new_data = competing_risks_model_draws

    result = model.compute_log_likelihood(idata, data=new_data, inplace=False)
    expected = -0.75 * new_data["time"].to_numpy() + [0, np.log(0.25), np.log(0.5)]

    # Known exponential cause-specific rates give an exact log-likelihood.
    np.testing.assert_allclose(
        result.log_likelihood["time"],
        np.broadcast_to(expected, (2, 5, len(new_data))),
    )
    with pytest.raises(ValueError, match="requires variables 'time', 'status', 'cause'"):
        model.compute_log_likelihood(idata, data=new_data[["x"]], inplace=False)


def test_cure_weibull_conditional_prediction_respects_follow_up(response_data):
    """Test cure-Weibull predictions respect censoring limits and allow cure times."""
    model = bmb.Model(
        "censored(y, status) ~ 1",
        response_data,
        family="cure_weibull",
        priors={"alpha": 1.5, "cure": 0.4},
    )
    model.build()
    posterior = xr.Dataset({"Intercept": (("chain", "draw"), np.zeros((2, 24)))})
    idata = xr.DataTree.from_dict({"posterior": posterior})

    result = model.predict(
        idata, data=response_data, kind="response_conditional", inplace=False, random_seed=42
    )
    predicted = result.predictions["y"]

    # Right censoring permits survival beyond follow-up, including infinite cure times.
    assert (predicted.isel(__obs__=1) >= 2).all()
    assert np.isinf(predicted.isel(__obs__=1)).any()

    # Left-censored draws remain below the observed threshold and are finite.
    assert (predicted.isel(__obs__=2) <= 3).all()
    assert np.isfinite(predicted.isel(__obs__=2)).all()

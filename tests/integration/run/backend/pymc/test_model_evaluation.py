import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy import special, stats

import bambi as bmb


def test_gaussian_log_likelihood_matches_normal_density(gaussian_draws):
    """Test Gaussian log-likelihood values and metadata against SciPy."""

    model, idata = gaussian_draws
    posterior = idata.posterior
    mu = (
        posterior["Intercept"].values[..., None]
        + posterior["x"].values[..., None] * model.data["x"].to_numpy()
    )
    sigma = posterior["sigma"].values[..., None] if "sigma" in posterior else 1
    expected = stats.norm.logpdf(model.data["y"], mu, sigma)

    result = model.compute_log_likelihood(idata, inplace=False)

    assert "log_likelihood" not in idata
    assert result.log_likelihood.attrs["modeling_interface"] == "bambi"
    assert result.log_likelihood["y"].dims == ("chain", "draw", "__obs__")
    np.testing.assert_allclose(result.log_likelihood["y"], expected)


def test_gaussian_log_likelihood_with_explicit_and_new_data(gaussian_draws):
    """Test Gaussian log-likelihood uses explicit observed responses and predictors."""

    model, idata = gaussian_draws
    posterior = idata.posterior
    new_data = model.data.iloc[[0, 2]].assign(y=[1.2, 2.3])
    mu = (
        posterior["Intercept"].values[..., None]
        + posterior["x"].values[..., None] * new_data["x"].to_numpy()
    )
    sigma = posterior["sigma"].values[..., None] if "sigma" in posterior else 1
    expected = stats.norm.logpdf(new_data["y"], mu, sigma)

    implicit = model.compute_log_likelihood(idata, inplace=False)
    explicit = model.compute_log_likelihood(idata, data=model.data.copy(), inplace=False)
    updated = model.compute_log_likelihood(idata, data=new_data, inplace=False)

    xr.testing.assert_allclose(explicit.log_likelihood["y"], implicit.log_likelihood["y"])
    np.testing.assert_allclose(updated.log_likelihood["y"], expected)


def test_gaussian_log_likelihood_inplace_replaces_existing_values(gaussian_draws):
    """Test inplace log-likelihood updates replace previous observations."""

    model, idata = gaussian_draws
    new_data = model.data.iloc[[0, 2]].assign(y=[1.2, 2.3])
    expected = model.compute_log_likelihood(idata, data=new_data, inplace=False)

    first_return = model.compute_log_likelihood(idata)
    initial_values = idata.log_likelihood["y"].copy(deep=True)
    second_return = model.compute_log_likelihood(idata, data=new_data)

    assert first_return is None
    assert second_return is None
    assert initial_values.sizes["__obs__"] == len(model.data)
    xr.testing.assert_equal(idata.log_likelihood.dataset, expected.log_likelihood.dataset)


def test_binomial_log_likelihood_uses_new_trials(data_beetle):
    """Test binomial log-likelihood uses trial counts provided with new data."""

    model = bmb.Model("prop(y, n) ~ x", data_beetle, family="binomial", center_predictors=False)
    model.build()
    dims = ("chain", "draw")
    posterior = xr.Dataset({"Intercept": (dims, [[-1.0, 0.5]]), "x": (dims, [[1.5, -0.5]])})
    idata = xr.DataTree.from_dict({"posterior": posterior})
    new_data = data_beetle.iloc[:3].assign(n=[10, 15, 20], y=[2, 8, 15])
    mu = (
        posterior["Intercept"].values[..., None]
        + posterior["x"].values[..., None] * new_data["x"].to_numpy()
    )
    expected = stats.binom.logpmf(new_data["y"], new_data["n"], special.expit(mu))

    result = model.compute_log_likelihood(idata, data=new_data, inplace=False)

    np.testing.assert_allclose(result.log_likelihood["y"], expected)


def test_weighted_gaussian_log_likelihood_uses_new_weights(gaussian_draws):
    """Test observation weights scale Gaussian log-likelihood on new data."""

    reference, idata = gaussian_draws
    fixed = {"sigma": 1} if "sigma" in idata["constant_data"] else None
    data = reference.data.assign(w=1.0)
    model = bmb.Model("weighted(y, w) ~ x", data, priors=fixed, center_predictors=False)
    model.build()
    new_data = data.iloc[:3].assign(w=[0.0, 0.5, 3.0])
    unweighted = reference.compute_log_likelihood(idata, data=new_data, inplace=False)
    expected = unweighted.log_likelihood["y"] * new_data["w"].to_numpy()

    result = model.compute_log_likelihood(idata, data=new_data, inplace=False)

    np.testing.assert_allclose(result.log_likelihood["y"], expected)


def test_scalar_weight_applies_to_new_observations(gaussian_draws):
    """Test constant weights scale out-of-sample Gaussian log-likelihood."""

    reference, idata = gaussian_draws
    fixed = {"sigma": 1} if "sigma" in idata["constant_data"] else None
    model = bmb.Model("weighted(y, 2.5) ~ x", reference.data, priors=fixed, center_predictors=False)
    model.build()
    new_data = reference.data.iloc[:2]
    unweighted = reference.compute_log_likelihood(idata, data=new_data, inplace=False)

    result = model.compute_log_likelihood(idata, data=new_data, inplace=False)

    np.testing.assert_allclose(result.log_likelihood["y"], 2.5 * unweighted.log_likelihood["y"])


@pytest.mark.parametrize(
    ("expression", "weights", "new_weights"),
    [
        pytest.param("2", [2, 2, 2], [2, 2], id="scalar"),
        pytest.param("2 * w + z", [3, 6, 9], [6, 4], id="column-expression"),
    ],
)
def test_weight_expressions_use_all_values(expression, weights, new_weights):
    """Test scalar and vector weight expressions use the correct data values."""

    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "w": [1, 2, 3], "z": [1, 2, 3]})
    model = bmb.Model(
        f"weighted(y, {expression}) ~ 1",
        data,
        priors={"sigma": 1},
    )
    model.build()
    idata = xr.DataTree.from_dict(
        {"posterior": xr.Dataset({"Intercept": (("chain", "draw"), [[0.4]])})}
    )
    new_data = pd.DataFrame({"y": [1.2, 2.2], "w": [2, 1], "z": [2, 2]})
    expected_training = stats.norm.logpdf(data["y"], 0.4) * weights
    expected_new = stats.norm.logpdf(new_data["y"], 0.4) * new_weights

    training = model.compute_log_likelihood(idata, inplace=False)
    updated = model.compute_log_likelihood(idata, data=new_data, inplace=False)

    np.testing.assert_allclose(training.log_likelihood["y"], [[expected_training]])
    np.testing.assert_allclose(updated.log_likelihood["y"], [[expected_new]])


@pytest.mark.parametrize("expression", ["2", "2 * w + z"])
def test_weight_expressions_allow_response_prediction(expression):
    """Test response prediction works for supported weight expressions."""

    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "w": [1, 2, 3], "z": [1, 2, 3]})
    model = bmb.Model(
        f"weighted(y, {expression}) ~ 1",
        data,
        priors={"sigma": 1},
    )
    model.build()
    idata = xr.DataTree.from_dict(
        {"posterior": xr.Dataset({"Intercept": (("chain", "draw"), [[0.4]])})}
    )
    new_data = data.iloc[:2].drop(columns="y")

    result = model.predict(idata, data=new_data, kind="response", inplace=False)

    assert result.predictions["y"].sizes["__obs__"] == len(new_data)


def test_missing_columns_in_weight_expression_default_to_one():
    """Test missing weight-expression columns fall back to unit weights."""

    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "w": [3, 4, 5]})
    model = bmb.Model("weighted(y, w - 2) ~ 1", data, priors={"sigma": 1})
    model.build()
    idata = xr.DataTree.from_dict(
        {"posterior": xr.Dataset({"Intercept": (("chain", "draw"), [[0.4]])})}
    )
    new_data = data.iloc[:2][["y"]]
    expected = stats.norm.logpdf(new_data["y"], 0.4)

    result = model.compute_log_likelihood(idata, data=new_data, inplace=False)

    np.testing.assert_allclose(result.log_likelihood["y"], [[expected]])


def test_truncated_log_likelihood_recomputes_expression_bounds():
    """Test truncated Gaussian log-likelihood reevaluates bounds on new data."""

    data = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0],
            "lower": [0.0, 0.5, 1.0],
            "other": [-1.0, 0.0, 0.5],
            "upper": [4.0, 4.5, 5.0],
        }
    )
    model = bmb.Model(
        "truncated(y, lb=np.maximum(lower, other), ub=np.max(upper)) ~ 1",
        data,
        priors={"sigma": 1},
        extra_namespace={"np": np},
    )
    model.build()
    idata = xr.DataTree.from_dict(
        {"posterior": xr.Dataset({"Intercept": (("chain", "draw"), [[0.4]])})}
    )
    new_data = data.iloc[:2].assign(lower=[-0.5, 0.6], other=[0.1, 0.0], upper=[3.5, 4.0])
    lower = np.maximum(new_data["lower"], new_data["other"])
    expected = stats.truncnorm.logpdf(new_data["y"], lower - 0.4, 4.0 - 0.4, loc=0.4)

    result = model.compute_log_likelihood(idata, data=new_data, inplace=False)

    np.testing.assert_allclose(result.log_likelihood["y"], [[expected]])


def test_truncated_response_prediction_respects_recomputed_bounds():
    """Test conditional response predictions respect bounds evaluated on new data."""

    data = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0],
            "lower": [0.0, 0.5, 1.0],
            "other": [-1.0, 0.0, 0.5],
            "upper": [4.0, 4.5, 5.0],
        }
    )
    model = bmb.Model(
        "truncated(y, lb=np.maximum(lower, other), ub=np.max(upper)) ~ 1",
        data,
        priors={"sigma": 1},
        extra_namespace={"np": np},
    )
    model.build()
    idata = xr.DataTree.from_dict(
        {"posterior": xr.Dataset({"Intercept": (("chain", "draw"), [[0.4]])})}
    )
    new_data = data.iloc[:2].assign(lower=[-0.5, 0.6], other=[0.1, 0.0], upper=[3.5, 4.0])
    lower = np.maximum(new_data["lower"], new_data["other"]).to_numpy()

    result = model.predict(idata, data=new_data, kind="response_conditional", inplace=False)

    response = result.predictions["y"].to_numpy()
    assert (response >= lower).all()
    assert (response <= 4.0).all()


def test_truncated_response_accepts_negative_constants():
    """Test negative constant truncation bounds are interpreted correctly."""

    data = pd.DataFrame({"y": [1.0, 2.0, 3.0]})
    model = bmb.Model("truncated(y, lb=-1, ub=4) ~ 1", data, priors={"sigma": 1})
    model.build()
    idata = xr.DataTree.from_dict(
        {"posterior": xr.Dataset({"Intercept": (("chain", "draw"), [[0.4]])})}
    )
    new_data = data.iloc[:2]
    expected = stats.truncnorm.logpdf(new_data["y"], -1.4, 3.6, loc=0.4)

    result = model.compute_log_likelihood(idata, data=new_data, inplace=False)

    np.testing.assert_allclose(result.log_likelihood["y"], [[expected]])


def test_compute_log_prior_excludes_deterministics_and_omitted_offsets(built_model_draws):
    """Test log-priors include only sampled free variables present in posterior."""

    model, idata = built_model_draws
    deterministics = {rv.name for rv in model.backend.model.deterministics}
    free_variables = {rv.name for rv in model.backend.model.free_RVs}
    posterior_variables = set(idata.posterior)

    result = model.compute_log_prior(idata, inplace=False)

    # Computing a copy leaves the supplied draws untouched.
    assert result is not idata
    assert "log_prior" not in idata

    # Omitted offsets have no posterior draws at which to evaluate their prior.
    assert set(result.log_prior.data_vars) == free_variables & posterior_variables
    assert set(result.log_prior.data_vars).isdisjoint(deterministics)
    assert free_variables - posterior_variables == {
        name for name in free_variables if name.endswith("_offset")
    }
    for value in result.log_prior.values():
        assert value.dims[:2] == ("chain", "draw")
        assert value.shape[:2] == (1, 4)
        assert np.isfinite(value.to_numpy()).all()


@pytest.mark.parametrize("existing", [False, True], ids=["create", "replace"])
def test_compute_log_prior_inplace(built_model_draws, existing):
    """Inplace evaluation creates the log-prior group or replaces its entire contents."""

    model, idata = built_model_draws
    expected = model.compute_log_prior(idata, inplace=False)
    if existing:
        idata["log_prior"] = xr.Dataset({"stale": 0})

    result = model.compute_log_prior(idata)

    assert result is None
    xr.testing.assert_identical(idata.log_prior, expected.log_prior)


def test_r2_computes_missing_response_parameter_from_posterior(sleepstudy):
    """Test Bayesian R^2 computes and stores mu when absent from posterior."""

    data = sleepstudy.query("Subject == 308 and Days < 4")
    model = bmb.Model("Reaction ~ Days", data, center_predictors=False)
    model.build()
    posterior = xr.Dataset(
        {
            "Intercept": (("chain", "draw"), [[250.0, 245.0]]),
            "Days": (("chain", "draw"), [[5.0, 10.0]]),
            "sigma": (("chain", "draw"), [[5.0, 8.0]]),
        }
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})
    expected_mu = np.array([[250, 255, 260, 265], [245, 255, 265, 275]])
    mean_variance = np.var(expected_mu, axis=1, ddof=1)
    expected_r2 = mean_variance / (mean_variance + [25, 64])

    result = model.r2_score(idata, summary=False)

    np.testing.assert_allclose(idata.posterior["mu"].isel(chain=0), expected_mu)
    np.testing.assert_allclose(result, expected_r2)

import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pymc.model.transform.conditioning import remove_value_transforms
from scipy import special, stats

import bambi as bmb


@pytest.mark.parametrize("link", ["logit", "probit"])
@pytest.mark.parametrize("x_mean", [0, 10])
def test_auxiliary_probability_prior_predictive_is_invariant_to_units(link, x_mean):
    data = pd.DataFrame({"y": [0, 1, 0, 2], "x": x_mean + np.array([-3.0, -1, 1, 3])})
    formula = bmb.Formula("y ~ 1", "psi ~ x")
    models = [
        bmb.Model(
            formula,
            frame,
            family="zero_inflated_poisson",
            link={"mu": "log", "psi": link},
        )
        for frame in (data, data.assign(x=100 * data["x"]))
    ]

    probabilities = []
    for model in models:
        model.build()
        prior = model.prior_predictive(draws=500, var_names=["psi"], random_seed=42)
        probabilities.append(prior.prior["psi"])

    xr.testing.assert_allclose(*probabilities)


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

    model = bmb.Model("prop(y, n) ~ x", data_beetle, family="binomial")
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
    model = bmb.Model("weighted(y, w) ~ x", data, priors=fixed)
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
    model = bmb.Model("weighted(y, 2.5) ~ x", reference.data, priors=fixed)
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


def test_compute_log_prior_excludes_deterministics(built_model_draws):
    """Test log-priors include only sampled free variables present in posterior."""

    model, idata = built_model_draws
    deterministics = {rv.name for rv in model.backend.model.deterministics}
    free_variables = {rv.name for rv in model.backend.model.free_RVs}
    posterior_variables = set(idata.posterior)

    result = model.compute_log_prior(idata, inplace=False)

    # Computing a copy leaves the supplied draws untouched.
    assert result is not idata
    assert "log_prior" not in idata

    assert set(result.log_prior.data_vars) == free_variables
    assert set(result.log_prior.data_vars).isdisjoint(deterministics)
    assert free_variables <= posterior_variables
    for value in result.log_prior.values():
        assert value.dims[:2] == ("chain", "draw")
        assert value.shape[:2] == (1, 4)
        assert np.isfinite(value.to_numpy()).all()


@pytest.mark.parametrize(
    ("family", "prior_name"),
    [
        ("gaussian", "Normal"),
        ("gaussian", "StudentT"),
        ("categorical", "Normal"),
    ],
)
def test_centered_intercept_value_transform(family, prior_name):
    x = np.array([10.0, 11.0, 13.0, 16.0, 18.0, 19.0])
    y = np.array([1.0, 2.0, 1.3, 2.7, 3.6, 3.1])
    if family == "categorical":
        y = pd.Categorical(["low", "mid", "high", "low", "mid", "high"])
    data = pd.DataFrame({"x": x, "y": y})
    prior_args = {"mu": 2.0, "sigma": 1.5}
    if prior_name == "StudentT":
        prior_args["nu"] = 5
    priors = {"Intercept": bmb.Prior(prior_name, **prior_args)}
    model = bmb.Model("y ~ x", data, family=family, priors=priors)
    model.build()
    backend = model.backend.model
    intercept = backend["Intercept"]
    assert intercept in backend.free_RVs
    assert "Intercept_centered" not in backend.named_vars
    transform = backend.rvs_to_transforms[intercept]
    assert transform.name == "loc"

    value_name = backend.rvs_to_values[intercept].name
    reference = remove_value_transforms(backend, vars=[intercept])
    point = reference.initial_point()
    point["x"] = np.full_like(point["x"], 0.25)
    point["Intercept"] = np.full_like(point["Intercept"], 1.5)
    shifted = point.copy()
    shifted[value_name] = shifted.pop("Intercept") + x.mean() * point["x"]
    np.testing.assert_allclose(backend.compile_logp()(shifted), reference.compile_logp()(point))

    prior = model.prior_predictive(draws=4, random_seed=42).prior.to_dataset()
    assert "Intercept_centered" not in prior.data_vars
    intercept_draws = xr.DataTree.from_dict({"posterior": prior[["Intercept"]]})
    logp = model.compute_log_prior(intercept_draws, inplace=False).log_prior["Intercept"]
    args = model.parameters[model.family.likelihood.parent].intercept_term.prior.args
    if prior_name == "StudentT":
        expected_logp = stats.t.logpdf(prior["Intercept"], args["nu"], args["mu"], args["sigma"])
    else:
        expected_logp = stats.norm.logpdf(prior["Intercept"], args["mu"], args["sigma"])
    np.testing.assert_allclose(logp, expected_logp)

    idata = xr.DataTree.from_dict({"posterior": prior})
    new_data = pd.DataFrame({"x": [50.0, 90.0], "y": y[:2]})
    actual = model.compute_log_likelihood(idata, data=new_data, inplace=False)
    x_new = new_data["x"].to_numpy()
    if family == "categorical":
        logits = (
            prior["Intercept"].values[..., None, :]
            + prior["x"].values[..., None, :] * x_new[:, None]
        )
        logits = np.concatenate([np.zeros_like(logits[..., :1]), logits], axis=-1)
        expected = special.log_softmax(logits, axis=-1)[..., [0, 1], y.codes[:2]]
    else:
        mu = prior["Intercept"].values[..., None] + prior["x"].values[..., None] * x_new
        expected = stats.norm.logpdf(new_data["y"], mu, prior["sigma"].values[..., None])
    np.testing.assert_allclose(actual.log_likelihood["y"], expected)


@pytest.mark.parametrize("center_predictors", [False, True])
def test_center_predictors_is_deprecated_and_has_no_effect(center_predictors):
    data = pd.DataFrame({"x": [10.0, 12.0, 15.0], "y": [1.0, 2.5, 1.5]})
    with pytest.warns(FutureWarning, match="'center_predictors' is deprecated and has no effect"):
        model = bmb.Model("y ~ x", data, center_predictors=center_predictors)
    model.build()

    backend = model.backend.model
    assert backend.rvs_to_transforms[backend["Intercept"]].name == "loc"


@pytest.mark.parametrize("family", ["bernoulli", "gaussian"])
def test_automatic_intercept_prior_is_on_original_scale(family):
    x = np.arange(996.0, 1005.0)
    y = np.arange(len(x)) % 2
    model = bmb.Model("y ~ x", pd.DataFrame({"x": x, "y": y}), family=family)
    model.build()

    trace = model.prior_predictive(draws=1000, var_names=["Intercept", "x"], random_seed=42)
    prior = trace.prior.to_dataset()
    parameter = model.parameters[model.family.likelihood.parent]
    args = parameter.intercept_term.prior.args
    np.testing.assert_allclose(prior["Intercept"].mean(), args["mu"], atol=0.1 * args["sigma"])
    np.testing.assert_allclose(prior["Intercept"].std(), args["sigma"], rtol=0.1)

    intercept_draws = xr.DataTree.from_dict({"posterior": prior[["Intercept"]]})
    logp = model.compute_log_prior(intercept_draws, inplace=False).log_prior["Intercept"]
    np.testing.assert_allclose(
        logp, stats.norm.logpdf(prior["Intercept"], loc=args["mu"], scale=args["sigma"])
    )

    evaluation_points = [0.0, x.mean()]
    idata = xr.DataTree.from_dict({"posterior": prior})
    predictions = model.predict(idata, data=pd.DataFrame({"x": evaluation_points}), inplace=False)
    expected = prior["Intercept"].values[..., None] + (
        prior["x"].values[..., None] * evaluation_points
    )
    if family == "bernoulli":
        expected = special.expit(expected)
    np.testing.assert_allclose(predictions.predictions[parameter.label], expected, atol=1e-12)


def test_automatic_centering_skips_unsupported_intercept_prior():
    data = pd.DataFrame({"x": [10.0, 12.0, 15.0], "y": [1.0, 2.5, 1.5]})
    priors = {"Intercept": bmb.Prior("HalfNormal", sigma=1.5)}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = bmb.Model("y ~ x", data, priors=priors)
        model.build()
    assert all("center" not in str(warning.message) for warning in caught)

    backend = model.backend.model
    assert {name for name in backend.named_vars if "Intercept" in name} == {"Intercept"}
    assert backend.rvs_to_transforms[backend["Intercept"]].name == "log"
    draws = model.prior_predictive(draws=4, random_seed=42).prior.to_dataset()
    assert (draws["Intercept"] > 0).all()
    idata = xr.DataTree.from_dict({"posterior": draws[["Intercept"]]})
    logp = model.compute_log_prior(idata, inplace=False).log_prior["Intercept"]
    np.testing.assert_allclose(logp, stats.halfnorm.logpdf(draws["Intercept"], scale=1.5))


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
    model = bmb.Model("Reaction ~ Days", data)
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


_FREE_LOCATION = bmb.Prior("Normal", mu=2, sigma=0.5)
_NESTED_LOCATION = bmb.Prior(
    "Normal", mu=_FREE_LOCATION, sigma=bmb.Prior("HalfNormal", sigma=0.5), noncentered=True
)
_NESTED_SCALE = bmb.Prior(
    "Normal", mu=3, sigma=bmb.Prior("HalfNormal", sigma=0.01), noncentered=True
)


@pytest.mark.parametrize(
    "rows, parameter_group, response_group",
    [
        pytest.param(None, "posterior", "posterior_predictive", id="in_sample"),
        pytest.param([2, 0, 1], "predictions", "predictions", id="out_of_sample"),
    ],
)
@pytest.mark.parametrize("sparse_dot", [False, True])
@pytest.mark.parametrize(
    "prior_args, prior_noncentered, model_noncentered",
    [
        pytest.param({}, None, True, id="omitted_location"),
        pytest.param({"mu": 2}, None, True, id="fixed_location"),
        pytest.param({"mu": np.array([1.0, 3.0])}, None, True, id="vector_location"),
        pytest.param({"mu": _FREE_LOCATION}, None, True, id="location_hyperprior"),
        pytest.param({"mu": _NESTED_LOCATION}, None, True, id="nested_location"),
        pytest.param({"mu": _NESTED_LOCATION}, False, True, id="centered_effect_nested_location"),
        pytest.param(
            {"mu": _NESTED_LOCATION}, True, {"mu": False}, id="noncentered_prior_override"
        ),
        pytest.param({"mu": 2}, True, False, id="noncentered_prior_fixed_location"),
        pytest.param({"mu": _FREE_LOCATION}, False, True, id="centered_prior_override"),
        pytest.param({"mu": 2, "sigma": _NESTED_SCALE}, None, True, id="nested_scale"),
    ],
)
def test_noncentered_location_with_optional_offsets(
    data_random_n100,
    mock_pymc_sample,
    monkeypatch,
    sparse_dot,
    prior_args,
    prior_noncentered,
    model_noncentered,
    rows,
    parameter_group,
    response_group,
):
    """Evaluate predictions and densities in coefficient space with or without offsets."""

    data = None if rows is None else data_random_n100.iloc[rows].copy()
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)
    args = {"sigma": bmb.Prior("HalfNormal", sigma=1), **prior_args}
    model = bmb.Model(
        "continuous1 ~ 0 + (1|binary_cat)",
        data_random_n100,
        priors={"1|binary_cat": bmb.Prior("Normal", **args, noncentered=prior_noncentered)},
        noncentered=model_noncentered,
    )
    model.set_alias({"1|binary_cat": "effect", "mu": "location", "sigma": "scale"})
    retained = model.fit(draws=4, chains=2, random_seed=12, omit_offsets=False)
    offset_names = [name for name in retained.posterior if name.endswith("_offset")]
    omitted = retained.copy(deep=True)
    omitted["posterior"] = omitted.posterior.to_dataset().drop_vars(offset_names)
    original = omitted.copy(deep=True)
    effect = retained.posterior["effect"]
    location_draws = retained.posterior.get("effect_location", args.get("mu", 0))
    scale_draws = retained.posterior["effect_scale"]
    expected_density = xr.apply_ufunc(stats.norm.logpdf, effect, location_draws, scale_draws)

    retained_prior = model.compute_log_prior(retained, inplace=False).log_prior
    omitted_prior = model.compute_log_prior(omitted, inplace=False).log_prior
    expected = model.predict(retained, data=data, kind="response", inplace=False, random_seed=42)
    actual = model.predict(omitted, data=data, kind="response", inplace=False, random_seed=42)
    expected_ll = model.compute_log_likelihood(retained, data=data, inplace=False)
    actual_ll = model.compute_log_likelihood(omitted, data=data, inplace=False)

    np.testing.assert_allclose(omitted_prior["effect"], expected_density)
    xr.testing.assert_allclose(omitted_prior, retained_prior)
    xr.testing.assert_allclose(
        actual[parameter_group]["location"], expected[parameter_group]["location"]
    )
    xr.testing.assert_allclose(
        actual[response_group]["continuous1"], expected[response_group]["continuous1"]
    )
    xr.testing.assert_allclose(actual_ll.log_likelihood, expected_ll.log_likelihood)
    xr.testing.assert_identical(omitted, original)


def _fit_noncentered_location(data, family, response, location):
    model = bmb.Model(
        f"{response} ~ 0 + (0 + categorical1|binary_cat)",
        data,
        family=family,
        priors={
            "categorical1|binary_cat": bmb.Prior(
                "Normal", mu=location, sigma=bmb.Prior("HalfNormal", sigma=1)
            )
        },
    )
    retained = model.fit(draws=3, chains=2, random_seed=12, omit_offsets=False)
    omitted = retained.copy(deep=True)
    omitted["posterior"] = (
        omitted.posterior.to_dataset()
        .drop_vars([name for name in retained.posterior if name.endswith("_offset")])
        .transpose(..., "draw", "chain")
    )
    return model, retained, omitted


@pytest.mark.parametrize(
    "family, response, parameter, location_size",
    [
        pytest.param("gaussian", "continuous1", "mu", 4, id="gaussian"),
        pytest.param("categorical", "categorical2", "p", 40, id="categorical"),
    ],
)
@pytest.mark.parametrize("sparse_dot", [False, True])
def test_noncentered_fixed_location_broadcasting(
    data_random_n100,
    mock_pymc_sample,
    monkeypatch,
    family,
    response,
    parameter,
    location_size,
    sparse_dot,
):
    """Broadcast fixed locations across the expression and response dimensions."""
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)
    location = np.arange(location_size, dtype=float)
    model, retained, omitted = _fit_noncentered_location(
        data_random_n100, family, response, location
    )

    expected = model.predict(retained, kind="response_params", inplace=False)
    actual = model.predict(omitted, kind="response_params", inplace=False)
    expected_ll = model.compute_log_likelihood(retained, inplace=False)
    actual_ll = model.compute_log_likelihood(omitted, inplace=False)

    xr.testing.assert_allclose(actual.posterior[parameter], expected.posterior[parameter])
    xr.testing.assert_allclose(actual_ll.log_likelihood, expected_ll.log_likelihood)


@pytest.mark.parametrize(
    "family, response, parameter",
    [
        pytest.param("gaussian", "continuous1", "mu", id="gaussian"),
        pytest.param("categorical", "categorical2", "p", id="categorical"),
    ],
)
@pytest.mark.parametrize("sparse_dot", [False, True])
def test_noncentered_nested_location_broadcasting(
    data_random_n100, mock_pymc_sample, monkeypatch, family, response, parameter, sparse_dot
):
    """Broadcast draws from a nested location across the coefficient dimensions."""
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)
    location = bmb.Prior(
        "Normal", mu=bmb.Prior("Normal", mu=2, sigma=1), sigma=bmb.Prior("HalfNormal", sigma=1)
    )
    model, retained, omitted = _fit_noncentered_location(
        data_random_n100, family, response, location
    )

    expected = model.predict(retained, kind="response_params", inplace=False)
    actual = model.predict(omitted, kind="response_params", inplace=False)
    expected_ll = model.compute_log_likelihood(retained, inplace=False)
    actual_ll = model.compute_log_likelihood(omitted, inplace=False)

    xr.testing.assert_allclose(actual.posterior[parameter], expected.posterior[parameter])
    xr.testing.assert_allclose(actual_ll.log_likelihood, expected_ll.log_likelihood)


def test_log_prior_subset_skips_unrelated_group_draws(data_random_n100, mock_pymc_sample):
    """Evaluate the log prior with just the draws that it depends on."""

    model = bmb.Model(
        "continuous1 ~ 1 + (1|binary_cat)",
        data_random_n100,
        priors={"1|binary_cat": bmb.Prior("Normal", mu=2, sigma=bmb.Prior("HalfNormal", sigma=1))},
    )
    trace = model.fit(draws=3, chains=2, random_seed=12)
    expected = model.compute_log_prior(trace, inplace=False)
    trace["posterior"] = trace.posterior.to_dataset()[["Intercept"]]

    result = model.compute_log_prior(trace, inplace=False)

    assert set(result.log_prior.data_vars) == {"Intercept"}
    xr.testing.assert_allclose(result.log_prior["Intercept"], expected.log_prior["Intercept"])

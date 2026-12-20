"""Integration tests for models with non-linear coefficients."""

from functools import partial

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr
from scipy import stats
from scipy.special import expit, softmax

import bambi as bmb
from bambi.families.types import DimType, ParamSpec


@pytest.fixture
def golf_model():
    data = pd.DataFrame(
        {
            "distance": np.linspace(0, 1.5, 8),
            "attempts": [20, 30, 40, 50, 60, 80, 120, 160],
            "success_rate": [0.42, 0.40, 0.38, 0.36, 0.35, 0.33, 0.31, 0.29],
        }
    )
    formula = bmb.Formula(
        "success_rate ~ p_angle * p_distance",
        "sigma ~ 0.5 * log(mu * (1 - mu) / attempts + sigma_y ** 2)",
        "p_distance ~ 1 + distance",
        nlpars=("p_angle", "p_distance", "sigma_y"),
    )
    model = bmb.Model(formula, data, center_predictors=False)
    model.build()
    return model


@pytest.fixture
def golf_draws():
    dims = ("chain", "draw")
    return xr.Dataset(
        {
            "p_angle": (
                dims,
                [
                    [0.80, 0.75, 0.70, 0.85, 0.90],
                    [0.78, 0.82, 0.73, 0.88, 0.76],
                ],
            ),
            "p_distance_Intercept": (
                dims,
                [
                    [0.55, 0.60, 0.65, 0.58, 0.62],
                    [0.57, 0.63, 0.59, 0.61, 0.56],
                ],
            ),
            "p_distance_distance": (
                dims,
                [
                    [-0.08, -0.10, -0.12, -0.09, -0.11],
                    [-0.07, -0.13, -0.10, -0.08, -0.12],
                ],
            ),
            "sigma_y": (
                dims,
                [
                    [0.03, 0.04, 0.05, 0.035, 0.045],
                    [0.04, 0.05, 0.03, 0.045, 0.035],
                ],
            ),
        }
    )


def golf_parameter_values(draws, data):
    distance = xr.DataArray(data["distance"].to_numpy(), dims="__obs__")
    attempts = xr.DataArray(data["attempts"].to_numpy(), dims="__obs__")

    p_distance = draws["p_distance_Intercept"] + draws["p_distance_distance"] * distance
    mu = draws["p_angle"] * p_distance
    sigma = np.sqrt(mu * (1 - mu) / attempts + draws["sigma_y"] ** 2)
    return mu, sigma


def test_intermediate_parameter_is_filtered_from_prior_and_posterior(mock_pymc_sample):
    """Test intermediate parameters are excluded from prior and posterior samples."""
    data = pd.DataFrame(
        {
            "y": [0.2, 0.3, 0.4, 0.5, 0.6],
            "x": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    formula = bmb.Formula("y ~ a * x", "a ~ b + 1", nlpars=("a", "b"))
    model = bmb.Model(formula, data, center_predictors=False)
    model.build()

    prior = model.backend.prior_predictive(draws=5, prior_only=True, random_seed=123)
    idata = model.fit(
        draws=5,
        chains=2,
        include_response_params=True,
        random_seed=123,
    )

    # Intermediate parameters are excluded, but the relevant response parameters remain.
    assert "a" not in prior.prior
    assert "a" not in idata.posterior
    assert {"b", "mu"} <= set(idata.posterior.data_vars)


@pytest.mark.parametrize("out_of_sample", [False, True])
def test_nonlinear_parameter_dag_prediction(golf_model, golf_draws, out_of_sample):
    """Test predictions resolve dependencies between nonlinear parameters."""
    idata = xr.DataTree.from_dict({"posterior": golf_draws})
    new_data = pd.DataFrame(
        {
            "distance": [0.25, 0.75, 1.25, 1.75],
            "attempts": [30, 60, 100, 180],
        }
    )

    if out_of_sample:
        result = golf_model.predict(idata, data=new_data, inplace=False)
        expected_mu, expected_sigma = golf_parameter_values(golf_draws, new_data)
        predictions = result["predictions"]
    else:
        result = golf_model.predict(idata, inplace=False)
        expected_mu, expected_sigma = golf_parameter_values(golf_draws, golf_model.data)
        predictions = result["posterior"]

    # Both parameters must be computed from the same nonlinear dependency graph.
    np.testing.assert_allclose(predictions["mu"], expected_mu)
    np.testing.assert_allclose(predictions["sigma"], expected_sigma)


@pytest.mark.parametrize("out_of_sample", [False, True])
def test_nonlinear_parameter_dag_log_likelihood(golf_model, golf_draws, out_of_sample):
    """Test log-likelihood resolves dependencies between nonlinear parameters."""
    idata = xr.DataTree.from_dict({"posterior": golf_draws})
    new_data = pd.DataFrame(
        {
            "distance": [0.25, 0.75, 1.25, 1.75],
            "attempts": [30, 60, 100, 180],
            "success_rate": [0.40, 0.36, 0.32, 0.28],
        }
    )

    if out_of_sample:
        result = golf_model.compute_log_likelihood(idata, data=new_data, inplace=False)
        mu, sigma = golf_parameter_values(golf_draws, new_data)
        expected = stats.norm.logpdf(new_data["success_rate"].to_numpy(), loc=mu, scale=sigma)
    else:
        result = golf_model.compute_log_likelihood(idata, inplace=False)
        mu, sigma = golf_parameter_values(golf_draws, golf_model.data)
        expected = stats.norm.logpdf(
            golf_model.data["success_rate"].to_numpy(), loc=mu, scale=sigma
        )

    # Log-likelihood must use the resolved mean and standard deviation.
    np.testing.assert_allclose(result["log_likelihood"]["success_rate"], expected)


@pytest.mark.parametrize("out_of_sample", [False, True])
def test_nonlinear_parameter_offset_prediction(out_of_sample):
    """Test nonlinear predictions include offsets in parameter submodels."""
    data = pd.DataFrame(
        {
            "x": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
            "z": [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5],
            "exposure": [0.2, 0.3, 0.5, 0.7, 1.0, 1.2, 1.5, 1.8],
            "y": [0.1, 0.8, 1.5, 2.2, 3.0, 4.0, 5.8, 7.0],
        }
    )
    formula = bmb.Formula(
        "y ~ exp(a) * x",
        "a ~ 1 + z + offset(exposure)",
        nlpars=("a",),
    )
    model = bmb.Model(formula, data, center_predictors=False)
    model.build()

    dims = ("chain", "draw")
    posterior = xr.Dataset(
        {
            "a_Intercept": (
                dims,
                [
                    [0.2, 0.3, 0.4, 0.5, 0.6],
                    [0.25, 0.35, 0.45, 0.55, 0.65],
                ],
            ),
            "a_z": (
                dims,
                [
                    [0.1, 0.2, 0.3, 0.15, 0.25],
                    [0.12, 0.22, 0.32, 0.18, 0.28],
                ],
            ),
            "sigma": (
                dims,
                [
                    [0.3, 0.4, 0.5, 0.6, 0.7],
                    [0.35, 0.45, 0.55, 0.65, 0.75],
                ],
            ),
        }
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})

    new_data = pd.DataFrame(
        {
            "x": [0.25, 0.75, 1.25, 2.75],
            "z": [-0.75, 0.25, 0.75, 1.75],
            "exposure": [0.4, 0.6, 1.1, 1.6],
        }
    )

    if out_of_sample:
        result = model.predict(idata, data=new_data, inplace=False)
        prediction_data = new_data
        predictions = result["predictions"]
    else:
        result = model.predict(idata, inplace=False)
        prediction_data = data
        predictions = result["posterior"]

    a = (
        posterior["a_Intercept"].values[..., None]
        + posterior["a_z"].values[..., None] * prediction_data["z"].to_numpy()
        + prediction_data["exposure"].to_numpy()
    )
    expected_mu = np.exp(a) * prediction_data["x"].to_numpy()

    # Predictions preserve chain, draw, and observation dimensions.
    assert predictions["mu"].dims == ("chain", "draw", "__obs__")

    # Offsets are included before applying the nonlinear transformation.
    np.testing.assert_allclose(predictions["mu"], expected_mu)


@pytest.mark.parametrize("sparse_dot", [False, True])
@pytest.mark.parametrize("include_group_specific", [False, True])
def test_mixed_predictor_group_contributions(monkeypatch, sparse_dot, include_group_specific):
    """Test nonlinear and group-specific contributions combine correctly."""
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)

    groups = ["a", "b", "c", "d"]
    data = pd.DataFrame(
        {
            "y": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5],
            "x": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
            "group": pd.Categorical(np.repeat(groups, 2), categories=groups),
        }
    )
    model = bmb.Model(
        bmb.Formula("y ~ 0 + nl(b * x) + (1 | group)", nlpars=("b",)),
        data,
        noncentered=False,
    )
    model.build()

    dims = ("chain", "draw")
    posterior = xr.Dataset(
        {
            "b": (
                dims,
                [
                    [0.2, 0.3, 0.4, 0.5, 0.6],
                    [0.25, 0.35, 0.45, 0.55, 0.65],
                ],
            ),
            "sigma": (dims, np.ones((2, 5))),
            "1|group_sigma": (dims, np.full((2, 5), 0.5)),
            "1|group": (
                ("chain", "draw", "group_dim"),
                np.random.default_rng(123).normal(size=(2, 5, 4)),
            ),
        },
        coords={"group_dim": groups},
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})

    new_data = pd.DataFrame(
        {
            "x": [0.5, 1.5, 2.5, 3.5, 1.0, 3.0],
            "group": pd.Categorical(["b", "a", "d", "c", "a", "b"], categories=groups),
        }
    )

    result = model.predict(
        idata,
        data=new_data,
        include_group_specific=include_group_specific,
        inplace=False,
    )

    expected = posterior["b"].values[..., None] * new_data["x"].to_numpy()

    if include_group_specific:
        group_effects = posterior["1|group"].sel(group_dim=new_data["group"].astype(str).to_numpy())
        expected = expected + group_effects.to_numpy()

    # Predictions preserve chain, draw, and observation dimensions.
    assert result.predictions["mu"].dims == ("chain", "draw", "__obs__")
    assert result.predictions["mu"].shape == (2, 5, len(new_data))

    # Group-specific intercepts are included only when requested.
    np.testing.assert_allclose(result.predictions["mu"], expected)


def test_nonlinear_aliases_and_covariates_survive_rebuild(decay_data):
    """Test nonlinear aliases, covariates, and priors survive model rebuilds."""
    model = bmb.Model(
        bmb.Formula("y ~ a*x", "a ~ 1 + z", nlpars=("a",)),
        decay_data,
        priors={"sigma": 1},
        center_predictors=False,
    )
    model.build()
    model.set_alias(
        {
            "mu": {"mu": "location"},
            "a": {"Intercept": "baseline", "z": "slope"},
        }
    )
    model.build()
    model.set_priors({"a": {"z": bmb.Prior("Normal", mu=0.5, sigma=0.1)}})
    model.build()

    dims = ("chain", "draw")
    posterior = xr.Dataset(
        {
            "baseline": (
                dims,
                [
                    [0.5, 0.6, 0.7, 0.8, 0.9],
                    [0.55, 0.65, 0.75, 0.85, 0.95],
                ],
            ),
            "slope": (
                dims,
                [
                    [-0.2, -0.3, -0.1, -0.4, -0.25],
                    [-0.15, -0.35, -0.2, -0.3, -0.1],
                ],
            ),
        }
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})
    new_data = decay_data.iloc[[2, 5, 1, 7]].copy()
    new_data["x"] = [0.25, 0.75, 1.25, 1.75]

    result = model.predict(idata, data=new_data, inplace=False)
    expected = (
        posterior["baseline"].values[..., None]
        + posterior["slope"].values[..., None] * new_data["z"].to_numpy()
    ) * new_data["x"].to_numpy()

    # Covariates and updated priors are preserved across rebuilds.
    assert set(model.get_covariates()) == {"x", "z"}
    assert model.parameters["mu"].nonlinear_coefficients["a"].terms["z"].prior.args["mu"] == 0.5

    # Predictions use the aliased nonlinear coefficients.
    assert result.predictions["location"].shape == (2, 5, len(new_data))
    np.testing.assert_allclose(result.predictions["location"], expected)

    # Missing covariate values are rejected during prediction.
    with pytest.raises(ValueError, match="incomplete rows"):
        model.predict(
            idata,
            data=new_data.assign(z=[0.0, np.nan, 0.5, 1.0]),
            inplace=False,
        )


def test_ordinal_nonlinear_probabilities_and_log_likelihood(vector_counts):
    """Test ordinal nonlinear predictions and log-likelihood use the correct probabilities."""
    data = vector_counts
    model = bmb.Model(
        bmb.Formula("y ~ slope*x", nlpars=("slope",)),
        data,
        family="cumulative",
        priors={"slope": 0.4},
    )
    model.build()

    thresholds = np.array(
        [
            [[-0.8, 0.7], [-0.9, 0.6], [-0.7, 0.8], [-1.0, 0.5], [-0.6, 0.9]],
            [[-0.85, 0.75], [-0.75, 0.65], [-0.95, 0.55], [-0.65, 0.85], [-0.8, 0.8]],
        ]
    )
    posterior = xr.Dataset(
        {
            "threshold": (
                ("chain", "draw", "threshold_dim"),
                thresholds,
            ),
        },
        coords={
            "threshold_dim": list(model.backend.model.coords["threshold_dim"]),
        },
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})

    new_data = data.copy()
    new_data["x"] = np.linspace(-0.4, 0.9, len(new_data))

    predictions = model.predict(idata, data=new_data, inplace=False)
    log_likelihood = model.compute_log_likelihood(idata, data=new_data, inplace=False)

    x = new_data["x"].to_numpy()
    cdf = expit(thresholds[..., None, :] - 0.4 * x[None, None, :, None])

    expected_p = np.concatenate(
        [
            cdf[..., :1],
            np.diff(cdf, axis=-1),
            1 - cdf[..., -1:],
        ],
        axis=-1,
    )

    codes = new_data["y"].cat.codes.to_numpy()
    expected_logp = np.log(
        np.take_along_axis(expected_p, codes[None, None, :, None], axis=-1)[..., 0]
    )

    # Predictions preserve the ordinal response categories and dimensions.
    probabilities = predictions.predictions["p"]
    assert probabilities.dims == ("chain", "draw", "__obs__", "y_dim")
    assert list(probabilities["y_dim"].values) == list(data["y"].cat.categories)

    # Category probabilities follow the cumulative-logit model.
    np.testing.assert_allclose(probabilities, expected_p)

    # Log-likelihood uses the probability assigned to each observed category.
    np.testing.assert_allclose(log_likelihood.log_likelihood["y"], expected_logp)


def test_nonlinear_coefficient_feeds_scalar_and_vector_likelihood_parameters():
    """Test nonlinear coefficients feed scalar and vector likelihood parameters."""

    class VectorStudentT(bmb.Family):
        RESPONSE_NDIM = 1
        PARAMETERS = {
            "mu": ParamSpec(links=["identity"], ndim=1, coefs_dim=DimType.RESPONSE),
            "nu": ParamSpec(links=["log"]),
        }

    scale = np.array([[1.0, 0.2], [0.2, 2.0]])
    likelihood = bmb.Likelihood(
        "VectorStudentT",
        params=["mu", "nu"],
        parent="mu",
        dist=partial(pm.MvStudentT, scale=scale),
    )
    family = VectorStudentT("vector_student_t", likelihood, {"mu": "identity", "nu": "log"})

    data = pd.DataFrame(
        {
            "y1": [-0.1, 0.2, 0.6, 0.3, -0.4, 0.8, 0.1, 0.5],
            "y2": [0.2, -0.5, 1.0, 0.4, 0.3, -0.2, 0.7, -0.1],
            "x": [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5],
        }
    )

    formula = bmb.Formula(
        "c(y1, y2) ~ shared * x",
        "nu ~ log(shared)",
        "shared ~ x",
        nlpars=("shared",),
    )
    model = bmb.Model(
        formula,
        data,
        family=family,
        center_predictors=False,
    )
    model.build()

    dims = ("chain", "draw")
    posterior = xr.Dataset(
        {
            "shared_Intercept": (
                dims,
                [
                    [3.0, 3.2, 3.4, 3.6, 3.8],
                    [3.1, 3.3, 3.5, 3.7, 3.9],
                ],
            ),
            "shared_x": (
                dims,
                [
                    [0.5, 0.4, 0.3, 0.2, 0.1],
                    [0.45, 0.35, 0.25, 0.15, 0.05],
                ],
            ),
        }
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})

    new_data = data.iloc[[0, 2, 4, 6]].copy()
    new_data["x"] = [-0.5, 0.25, 1.0, 1.75]

    predictions = model.predict(idata, data=new_data, inplace=False)
    log_likelihood = model.compute_log_likelihood(idata, data=new_data, inplace=False)

    x = new_data["x"].to_numpy()
    nu = (
        posterior["shared_Intercept"].values[..., None]
        + posterior["shared_x"].values[..., None] * x
    )
    mu = np.repeat((nu * x)[..., None], 2, axis=-1)

    observed = new_data[["y1", "y2"]].to_numpy()
    expected_logp = np.empty(nu.shape)

    # Can't vectorize multivariate t logpdf easily.
    for chain in range(nu.shape[0]):
        for draw in range(nu.shape[1]):
            for obs in range(len(new_data)):
                expected_logp[chain, draw, obs] = stats.multivariate_t.logpdf(
                    observed[obs],
                    loc=mu[chain, draw, obs],
                    shape=scale,
                    df=nu[chain, draw, obs],
                )

    # The nonlinear coefficient feeds both vector-valued and scalar parameters.
    assert predictions.predictions["mu"].shape == (2, 5, len(new_data), 2)
    assert predictions.predictions["nu"].dims == ("chain", "draw", "__obs__")
    np.testing.assert_allclose(predictions.predictions["mu"], mu)
    np.testing.assert_allclose(predictions.predictions["nu"], nu)

    # Log-likelihood matches the multivariate Student-t distribution.
    np.testing.assert_allclose(
        log_likelihood.log_likelihood[model.response_term.name],
        expected_logp,
    )


def test_vector_response_nonlinear_predictor_broadcasts_observation_specific_prior():
    """Test observation-specific priors broadcast across categorical probabilities."""
    data = pd.DataFrame({"y": ["first", "second", "third"] * 2})
    means = np.array([-0.8, 0.5, 1.2, -0.4, 0.1, 0.9])

    def observation_prior(name, dims):
        return pm.Normal(name, mu=means, sigma=0.5, shape=len(data), dims=dims or None)

    model = bmb.Model(
        bmb.Formula("y ~ slope", nlpars=("slope",)),
        data,
        family="categorical",
        priors={"slope": bmb.Prior("CustomPrior", dist=observation_prior)},
    )
    model.build()

    prior = model.prior_predictive(draws=10, random_seed=42)
    posterior = prior["prior"].dataset
    idata = xr.DataTree.from_dict({"posterior": posterior})

    result = model.predict(idata, inplace=False)

    slopes = posterior["slope"].to_numpy()
    logits = np.stack([np.zeros_like(slopes), slopes, slopes], axis=-1)
    expected = softmax(logits, axis=-1)

    # Probabilities preserve the observation and category dimensions.
    assert result.posterior["p"].dims == ("chain", "draw", "__obs__", "y_dim")
    assert result.posterior["p"].sizes["__obs__"] == len(data)

    # Observation-specific slopes broadcast to the categorical logits.
    np.testing.assert_allclose(result.posterior["p"], expected)

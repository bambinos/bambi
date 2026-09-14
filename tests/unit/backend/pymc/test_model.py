import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr
from formulae import design_matrices
from scipy import stats

from bambi.backend.pymc.model import PyMCModel, _posterior_samples_to_idata, _suppress_logging
from bambi.backend.pymc.parameters.conditional.build import build_conditional_parameter
from bambi.backend.pymc.parameters.conditional.state import (
    GroupSpecificGraphState,
    make_conditional_info,
)
from bambi.config import config
from bambi.defaults import get_builtin_family
from bambi.parameters import ConditionalParameter
from bambi.priors import Prior
from bambi.terms import ResponseTerm


@pytest.fixture
def posterior_and_model():
    with pm.Model(coords={"__obs__": range(2)}) as model:
        model.__bambi_attrs__ = {"offset_terms": []}
        mu = pm.Normal("mu", mu=0, sigma=2)
        sigma = pm.HalfNormal("sigma", sigma=1)
        pm.Deterministic("twice_mu", 2 * mu)
        observed = pm.Data("y_data", [0.0, 1.0], dims="__obs__")
        pm.Normal("y", mu=mu, sigma=sigma, observed=observed, dims="__obs__")
    posterior = xr.Dataset(
        {
            "mu": (("chain", "draw"), [[0.0, 1.0]]),
            "sigma": (("chain", "draw"), [[1.0, 2.0]]),
            "twice_mu": (("chain", "draw"), [[0.0, 2.0]]),
        }
    )
    return xr.DataTree.from_dict({"posterior": posterior}), model


@pytest.fixture
def backend_with_posterior(posterior_and_model):
    idata, model = posterior_and_model
    data = pd.DataFrame({"y": [0.0, 1.0]})
    response = ResponseTerm(design_matrices("y ~ 1", data).response)
    parameter = SimpleNamespace(label="twice_mu")
    spec = SimpleNamespace(
        data=data,
        response_term=response,
        family=get_builtin_family("gaussian"),
        parameters={"mu": parameter},
        conditional_parameters={"mu": parameter},
        parameter_graph=SimpleNamespace(nonlinear_coefficients={}, expression_nodes={}),
        get_terms=lambda: {},
    )
    backend = PyMCModel(spec)
    backend.model = model
    return backend, idata


@pytest.fixture(params=[False, True], ids=["dense", "sparse"])
def grouped_backend_with_posterior(request, monkeypatch):
    monkeypatch.setattr(config, "SPARSE_DOT", request.param)
    data = pd.DataFrame({"y": [0.0, 1.0, 2.0], "g": ["a", "b", "a"]})
    design = design_matrices("y ~ 1 + (1 | g)", data)
    family = get_builtin_family("gaussian")
    spec = SimpleNamespace(center_predictors=True, noncentered=True)
    parameter = ConditionalParameter(
        "mu",
        design,
        {
            "Intercept": Prior("Normal", mu=0, sigma=1),
            "group_specific": Prior("Normal", mu=0, sigma=Prior("HalfNormal", sigma=1)),
        },
        spec,
        is_parent=True,
    )
    info = make_conditional_info(parameter)
    state = GroupSpecificGraphState()
    with pm.Model(coords={"__obs__": range(len(data))}) as model:
        model.__bambi_attrs__ = {"offset_terms": []}
        mu = build_conditional_parameter(info, family, state, model, {}, data)
        observed = pm.Data("y_data", data["y"].to_numpy(), dims="__obs__")
        pm.Normal("y", mu=mu, sigma=1, observed=observed, dims="__obs__")
    spec.data = data
    spec.family = family
    spec.response_term = ResponseTerm(design.response)
    spec.parameters = {"mu": parameter}
    spec.conditional_parameters = {"mu": parameter}
    spec.parameter_graph = SimpleNamespace(nonlinear_coefficients={}, expression_nodes={})
    spec.get_terms = lambda: {}
    backend = PyMCModel(spec)
    backend.model = model
    backend._conditional_info = {"mu": info}
    backend._group_specific_state = state
    posterior = xr.Dataset(
        {
            "Intercept": (("chain", "draw"), [[0.5, 1.0]]),
            "1|g_sigma": (("chain", "draw"), [[2.0, 1.0]]),
            "1|g": (("chain", "draw", "g_dim"), [[[1.0, -1.0], [0.2, 0.4]]]),
        },
        coords={"g_dim": ["a", "b"]},
    )
    return backend, xr.DataTree.from_dict({"posterior": posterior})


def test_compute_log_prior_excludes_deterministics_and_preserves_input(posterior_and_model):
    """Log-prior evaluation excludes deterministic nodes without mutating the input."""
    idata, model = posterior_and_model
    backend = PyMCModel(None)
    backend.model = model
    result = backend.compute_log_prior(idata, inplace=False)
    assert "log_prior" not in idata
    prior = result["log_prior"].ds
    assert set(prior.data_vars) == {"mu", "sigma"}
    np.testing.assert_allclose(prior["mu"].values, [stats.norm.logpdf([0, 1], scale=2)])
    np.testing.assert_allclose(prior["sigma"].values, [stats.halfnorm.logpdf([1, 2])])
    assert prior.attrs["modeling_interface"] == "bambi"


def test_laplace_samples_are_transformed_and_keep_dimensions(posterior_and_model):
    """Laplace samples are converted from unconstrained parameters to named posterior variables."""
    _, model = posterior_and_model
    samples = np.array([[0.5, np.log(2.0)], [-1.0, np.log(0.5)]])
    idata = _posterior_samples_to_idata(samples, model, excluded_var_names=("twice_mu",))
    posterior = idata["posterior"].ds
    assert "twice_mu" not in posterior
    np.testing.assert_allclose(posterior["mu"].values, [[0.5, -1.0]])
    np.testing.assert_allclose(posterior["sigma"].values, [[2.0, 0.5]])


def test_compute_log_likelihood_preserves_input(posterior_and_model):
    """Log-likelihood evaluation leaves the original inference data unchanged."""
    idata, model = posterior_and_model
    backend = PyMCModel(None)
    backend.model = model
    result = backend.compute_log_likelihood(idata, data=None, inplace=False)
    assert "log_likelihood" not in idata
    likelihood = result["log_likelihood"].ds
    expected = stats.norm.logpdf([[0, 1], [0, 1]], loc=[[0], [1]], scale=[[1], [2]])
    np.testing.assert_allclose(likelihood["y"].values, [expected])
    assert likelihood.attrs["modeling_interface"] == "bambi"


@pytest.mark.parametrize("var_names", [None, ["Intercept", "1|g_sigma", "1|g", "1|g_offset"]])
def test_prior_predictive_excludes_parameters_and_offsets(
    grouped_backend_with_posterior, var_names
):
    """Prior-only sampling excludes deterministic parameters and requested offsets."""
    backend, _ = grouped_backend_with_posterior

    result = backend.prior_predictive(draws=4, var_names=var_names, prior_only=True, random_seed=42)

    prior = result["prior"].ds
    assert set(prior.data_vars) == {"Intercept", "1|g_sigma", "1|g"}
    assert prior.sizes["draw"] == 4
    assert prior.attrs["modeling_interface"] == "bambi"


def test_prior_predictive_includes_response_by_default(backend_with_posterior):
    """Default prior predictive sampling retains observed response draws."""
    backend, _ = backend_with_posterior
    result = backend.prior_predictive(draws=4, random_seed=42)
    assert set(result["prior"].ds.data_vars) == {"mu", "sigma", "twice_mu"}
    assert result["prior_predictive"]["y"].shape == (1, 4, 2)
    assert result["prior_predictive"].attrs["modeling_interface"] == "bambi"


def test_prior_predictive_group_specific_selection(grouped_backend_with_posterior):
    """Prior predictive sampling honors grouped contribution selection."""
    backend, _ = grouped_backend_with_posterior
    result = backend.prior_predictive(
        draws=4, prior_only=True, omit_offsets=True, omit_group_specific=True, random_seed=42
    )
    assert set(result["prior"].ds.data_vars) == {"Intercept", "1|g_sigma"}
    result = backend.prior_predictive(
        draws=4, prior_only=True, omit_offsets=False, omit_group_specific=False, random_seed=42
    )
    assert set(result["prior"].ds.data_vars) == {"Intercept", "1|g_sigma", "1|g_offset", "1|g"}


def test_prior_predictive_skips_flat_priors(caplog):
    """Variables with improper flat priors are excluded from prior simulation."""
    spec = SimpleNamespace(
        parameters={},
        parameter_graph=SimpleNamespace(nonlinear_coefficients={}),
    )
    backend = PyMCModel(spec)
    with pm.Model() as backend.model:
        backend.model.__bambi_attrs__ = {"offset_terms": []}
        pm.Flat("flat")
        pm.HalfFlat("half_flat")
        pm.Normal("Flat_name")
    with caplog.at_level(logging.INFO, logger="bambi"):
        result = backend.prior_predictive(prior_only=True, draws=4, random_seed=42)
    assert set(result["prior"].ds.data_vars) == {"Flat_name"}
    assert "flat, half_flat have flat priors" in caplog.text
    assert backend.prior_predictive(prior_only=True, var_names=["flat"]) is None


def test_predict_in_sample_thins_draws_and_preserves_input(backend_with_posterior):
    """In-sample prediction thins draws without mutating the input when requested."""
    backend, idata = backend_with_posterior
    idata["sample_stats"] = xr.Dataset({"test": (("chain", "draw"), [[3, 4]])})
    result = backend.predict(idata, kind="response", draws=1, inplace=False, random_seed=42)
    assert "posterior_predictive" not in idata
    assert idata["posterior"].sizes["draw"] == 2
    assert result["sample_stats"].sizes["draw"] == 1
    np.testing.assert_array_equal(result["posterior"]["twice_mu"].values, [[0]])
    assert result["posterior_predictive"]["y"].shape == (1, 1, 2)


def test_predict_and_log_likelihood_out_of_sample(backend_with_posterior):
    """Out-of-sample prediction and log-likelihood use the supplied observations."""
    backend, idata = backend_with_posterior
    new = pd.DataFrame({"y": [1.0, 2.0, 3.0]})
    result = backend.predict(idata, data=new, inplace=False, random_seed=42)
    assert "predictions" not in idata
    assert result["predictions"]["y"].shape == (1, 2, 3)
    likelihood = backend.compute_log_likelihood(idata, data=new, inplace=False)["log_likelihood"]
    expected = stats.norm.logpdf([[1, 2, 3], [1, 2, 3]], loc=[[0], [1]], scale=[[1], [2]])
    np.testing.assert_allclose(likelihood["y"].values, [expected])
    np.testing.assert_array_equal(backend.model["y_data"].get_value(), [0, 1])


def test_group_coefficients_for_prediction_and_log_likelihood(
    grouped_backend_with_posterior,
):
    """Evaluate predictions and log-likelihood directly from the group coefficients."""
    backend, idata = grouped_backend_with_posterior
    result = backend.predict(idata, kind="response_params", inplace=False)
    expected_mu = np.array([[1.5, -0.5, 1.5], [1.2, 1.4, 1.2]])
    np.testing.assert_allclose(result["posterior"]["mu"].values, [expected_mu])
    assert "1|g_offset" not in idata["posterior"].ds
    likelihood = backend.compute_log_likelihood(idata, data=None, inplace=False)
    np.testing.assert_allclose(
        likelihood["log_likelihood"]["y"].values,
        [stats.norm.logpdf([0, 1, 2], loc=expected_mu)],
    )
    without_groups = backend.predict(
        idata, kind="response_params", include_group_specific=False, inplace=False
    )
    np.testing.assert_allclose(
        without_groups["posterior"]["mu"].values, [[[0.5, 0.5, 0.5], [1, 1, 1]]]
    )


def test_out_of_sample_group_predictions_and_likelihood(grouped_backend_with_posterior):
    """Unseen groups are handled in predictions but rejected for log-likelihood evaluation."""
    backend, idata = grouped_backend_with_posterior
    new = pd.DataFrame({"y": [1.0, 2.0, 3.0], "g": ["b", "c", "c"]})
    result = backend.predict(idata, data=new, kind="response_params", inplace=False, random_seed=42)
    mu = result["predictions"]["mu"].values
    np.testing.assert_allclose(mu[0, :, 0], [-0.5, 1.4])
    np.testing.assert_allclose(mu[:, :, 1], mu[:, :, 2])
    without_groups = backend.predict(
        idata, data=new, kind="response_params", include_group_specific=False, inplace=False
    )
    np.testing.assert_allclose(
        without_groups["predictions"]["mu"].values, [[[0.5, 0.5, 0.5], [1, 1, 1]]]
    )
    with pytest.raises(ValueError, match="Cannot compute log likelihood for new groups"):
        backend.compute_log_likelihood(idata, data=new, inplace=False)
    np.testing.assert_array_equal(backend.model["y_data"].get_value(), [0, 1, 2])


def test_invalid_inference_method():
    """Unsupported inference methods are rejected before marking the model as fitted."""
    backend = PyMCModel(None)
    with pytest.raises(ValueError, match="not a supported inference method"):
        backend.run(inference_method="invalid")
    assert not backend.fit


def test_suppress_logging_restores_level_after_error():
    """The original PyMC logging level is restored when a protected operation fails."""
    logger = logging.getLogger("pymc")
    original_level = logger.level
    with pytest.raises(RuntimeError, match="failure"):
        with _suppress_logging():
            assert logger.level > logging.CRITICAL
            raise RuntimeError("failure")
    assert logger.level == original_level


def test_run_routes_variational_inference_without_sampling(monkeypatch):
    """Selecting VI passes the requested seed and options only to the VI runner."""
    backend = PyMCModel(None)
    calls = []
    monkeypatch.setattr(
        backend, "_check_dependencies", lambda method: calls.append(("check", method))
    )

    def run_vi(**kwargs):
        calls.append(("vi", kwargs))
        return "approximation"

    monkeypatch.setattr(backend, "_run_vi", run_vi)
    result = backend.run(inference_method="VI", random_seed=12, n=30)

    assert result == "approximation"
    assert calls == [("check", "vi"), ("vi", {"omit_offsets": True, "random_seed": 12, "n": 30})]
    assert backend.fit


def test_run_routes_laplace_options(monkeypatch):
    """Laplace inference receives the draw count and posterior inclusion flags."""
    backend = PyMCModel(None)
    monkeypatch.setattr(backend, "_check_dependencies", lambda method: None)
    calls = []

    def run_laplace(**kwargs):
        calls.append(kwargs)
        return "laplace_draws"

    monkeypatch.setattr(backend, "_run_laplace", run_laplace)
    result = backend.run(
        inference_method="laplace", draws=15, omit_offsets=False, include_response_params=True
    )

    assert result == "laplace_draws"
    assert calls == [{"draws": 15, "omit_offsets": False, "include_response_params": True}]
    assert backend.fit


def test_run_does_not_mark_failed_inference_as_fitted(monkeypatch):
    """A failed inference run leaves the backend's fitted flag unset."""
    backend = PyMCModel(None)
    monkeypatch.setattr(backend, "_check_dependencies", lambda method: None)

    def fail(**kwargs):
        raise RuntimeError("sampling failed")

    monkeypatch.setattr(backend, "_run_vi", fail)
    with pytest.raises(RuntimeError, match="sampling failed"):
        backend.run(inference_method="vi")
    assert not backend.fit


def test_run_routes_mcmc_arguments(monkeypatch):
    """MCMC dispatch preserves sampling configuration without invoking an actual sampler."""
    backend = PyMCModel(None)
    monkeypatch.setattr(backend, "_check_dependencies", lambda method: None)
    calls = []

    def run_mcmc(**kwargs):
        calls.append(kwargs)
        return "posterior"

    monkeypatch.setattr(backend, "_run_mcmc", run_mcmc)
    result = backend.run(
        draws=7,
        tune=3,
        chains=2,
        random_seed=11,
        inference_method="pymc",
        nuts={"target_accept": 0.9},
    )

    assert result == "posterior"
    assert len(calls) == 1
    assert calls[0]["draws"] == 7
    assert calls[0]["tune"] == 3
    assert calls[0]["chains"] == 2
    assert calls[0]["random_seed"] == 11
    assert calls[0]["sampler_backend"] == "pymc"
    assert calls[0]["nuts"] == {"target_accept": 0.9}
    assert backend.fit


def test_run_defaults_to_pymc_sampling(monkeypatch):
    """An unspecified inference method uses the standard MCMC dispatch path."""
    backend = PyMCModel(None)
    methods = []
    monkeypatch.setattr(backend, "_check_dependencies", methods.append)
    monkeypatch.setattr(backend, "_run_mcmc", lambda **kwargs: kwargs)

    result = backend.run(draws=5)

    assert methods == [None]
    assert result["sampler_backend"] is None
    assert result["draws"] == 5
    assert backend.fit

"""Integration tests for model fitting algorithms."""

import logging
import sys

import pytest

import numpy as np
import pandas as pd
import pymc as pm
import xarray as xr

import bambi as bmb

try:
    import blackjax  # noqa: F401
    import jax  # noqa: F401
    import numpyro  # noqa: F401

    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False


try:
    import nutpie  # noqa: F401

    NUTPIE_AVAILABLE = True
except ImportError:
    NUTPIE_AVAILABLE = False


@pytest.mark.real_sampling
def test_pymc_method(data_random_n100):
    """PyMC returns the intercept on the original scale alongside the fitted mean."""
    model = bmb.Model("continuous1 ~ continuous2", data_random_n100)

    result = model.fit(
        inference_method="pymc",
        include_response_params=True,
        chains=2,
        draws=20,
        tune=20,
        random_seed=1234,
    )
    posterior = result.posterior
    expected = posterior["Intercept"].values[..., None] + (
        posterior["continuous2"].values[..., None] * data_random_n100["continuous2"].to_numpy()
    )

    np.testing.assert_allclose(posterior["mu"], expected)
    assert result.posterior.attrs["inference_library"] == "pymc"
    assert result.posterior["continuous2"].sizes == {"chain": 2, "draw": 20}


@pytest.mark.skipif(not JAX_AVAILABLE, reason="JAX dependencies not available")
@pytest.mark.real_sampling
def test_numpyro_method(data_random_n100):
    """Test NumPyro NUTS method runs successfully with custom settings."""
    model = bmb.Model("continuous1 ~ continuous2", data_random_n100)
    result = model.fit(inference_method="numpyro", chains=2, draws=20, tune=20, random_seed=1234)
    assert result.posterior.attrs["inference_library"] == "numpyro"
    assert result.posterior["continuous2"].sizes == {"chain": 2, "draw": 20}


@pytest.mark.skipif(not JAX_AVAILABLE, reason="JAX dependencies not available")
@pytest.mark.real_sampling
def test_blackjax_method(data_random_n100):
    """Test BlackJAX NUTS method runs successfully with custom settings."""
    model = bmb.Model("continuous1 ~ continuous2", data_random_n100)
    # Both `progressbar=False` and `chain_method="vectorized"` are needed for blackjax to not fail.
    result = model.fit(
        inference_method="blackjax",
        chains=2,
        draws=20,
        tune=20,
        random_seed=1234,
        progressbar=False,
        nuts={"chain_method": "vectorized"},
    )
    assert result.posterior.attrs["inference_library"] == "blackjax"
    assert result.posterior["continuous2"].sizes == {"chain": 2, "draw": 20}


@pytest.mark.skipif(not NUTPIE_AVAILABLE, reason="nutpie not available")
@pytest.mark.real_sampling
def test_nutpie_method(data_random_n100):
    """Test nutpie NUTS method runs successfully with custom settings."""
    model = bmb.Model("continuous1 ~ continuous2", data_random_n100)
    result = model.fit(
        inference_method="nutpie",
        chains=2,
        draws=20,
        tune=20,
        random_seed=1234,
        nuts={"target_accept": 0.85},
    )
    assert result.posterior.attrs["inference_library"] == "nutpie"
    assert result.posterior["continuous2"].sizes == {"chain": 2, "draw": 20}


@pytest.mark.real_sampling
def test_vi_method(data_random_n100):
    """VI samples preserve the requested offsets and original intercept scale."""
    model = bmb.Model("continuous1 ~ continuous2 + (1|binary_cat)", data_random_n100)
    approximation = model.fit(inference_method="vi", n=200, omit_offsets=False, random_seed=1234)

    result = approximation.sample(draws=4, random_seed=1234)
    trace = approximation.sample(draws=4, random_seed=1234, return_inferencedata=False)
    predicted = model.predict(result, inplace=False)

    np.testing.assert_allclose(trace["Intercept"], result.posterior["Intercept"].values[0])
    np.testing.assert_allclose(predicted.posterior["mu"], result.posterior["mu"])
    assert result.posterior["continuous2"].shape == (1, 4)
    assert "1|binary_cat_offset" in result.posterior


@pytest.mark.real_sampling
def test_laplace_postprocesses_offsets_and_response_params(data_random_n100):
    """Test Laplace applies posterior output options after computing deterministics."""
    model = bmb.Model("continuous1 ~ continuous2 + (1|binary_cat)", data_random_n100)

    idata = model.fit(
        inference_method="laplace",
        draws=4,
        omit_offsets=True,
        include_response_params=False,
    )
    assert not any(var.endswith("_offset") for var in idata.posterior.data_vars)
    assert "mu" not in idata.posterior

    idata = model.fit(
        inference_method="laplace",
        draws=4,
        omit_offsets=False,
        include_response_params=True,
    )
    assert {var for var in idata.posterior.data_vars if var.endswith("_offset")} == {
        "1|binary_cat_offset"
    }
    assert idata.posterior["mu"].shape == (1, 4, len(data_random_n100))
    predicted = model.predict(idata, inplace=False)
    np.testing.assert_allclose(predicted.posterior["mu"], idata.posterior["mu"])


@pytest.mark.parametrize(
    "inference_method",
    [
        "invalid_method",
        # Old names that are not used anymore:
        "mcmc",
        "nuts_numpyro",
        "numpyro_nuts",
        "nuts_blackjax",
        "blackjax_nuts",
    ],
)
def test_invalid_method(data_random_n100, inference_method):
    """Test that unsupported inference methods raise ValueError."""
    model = bmb.Model("continuous1 ~ continuous2", data_random_n100)
    with pytest.raises(
        ValueError, match=f"'{inference_method}' is not a supported inference method"
    ):
        model.fit(inference_method=inference_method, draws=10, tune=10)


@pytest.mark.parametrize(
    ("settings", "target_accept"),
    [({}, 0.8), ({"nuts": {"target_accept": 0.95}}, 0.95)],
    ids=["legacy-only", "explicit-override"],
)
def test_legacy_nuts_settings(data_random_n100, monkeypatch, settings, target_accept):
    """Legacy NUTS options reach the sampler and explicit settings take precedence."""
    model = bmb.Model("continuous1 ~ continuous2", data_random_n100)
    model.build()
    captured = {}

    def mock_sample(**kwargs):
        captured.update(kwargs)
        return xr.DataTree.from_dict({"posterior": xr.Dataset()})

    monkeypatch.setattr("bambi.backend.pymc.model.pm.sample", mock_sample)

    with pytest.warns(FutureWarning, match="nuts_sampler_kwargs.*deprecated"):
        model.fit(
            chains=2,
            draws=200,
            tune=200,
            nuts_sampler_kwargs={"target_accept": 0.8, "max_treedepth": 12},
            **settings,
        )

    # Non-overlapping legacy options survive both forms of the call.
    assert captured["nuts"] == {"target_accept": target_accept, "max_treedepth": 12}


def test_init_fallback(caplog, monkeypatch, mock_pymc_sample):
    """Retry a failed automatic initialization with adapt_diag."""
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [0.0, 1.0, 2.0]})
    model = bmb.Model("y ~ x", data)
    sample = pm.sample
    initializations = []

    # Mock sample so the first initialization fails and the second succeeds.
    def sample_with_initialization_failure(**kwargs):
        initializations.append(kwargs["init"])
        if len(initializations) == 1:
            raise ValueError("Mass matrix contains zeros on the diagonal.")
        return sample(**kwargs)

    with monkeypatch.context() as patch, caplog.at_level(logging.INFO):
        patch.setattr(pm, "sample", sample_with_initialization_failure)
        result = model.fit(draws=3, chains=1, init="auto", inference_method="pymc")
        assert "The default initialization" in caplog.text

    assert initializations == ["auto", "adapt_diag"]
    assert "posterior" in result


def test_mixed_noncentering_reconstructs_omitted_offsets(sleepstudy, mock_pymc_sample):
    """Omitting noncentered offsets preserves both fitted and new-data predictions."""
    data = sleepstudy.query("Subject in [308, 309, 310] and Days < 4").copy()
    priors = {
        "Days|Subject": bmb.Prior(
            "Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1), noncentered=False
        )
    }
    model = bmb.Model("Reaction ~ Days + (Days|Subject)", data, priors=priors)
    idata = model.fit(draws=4, chains=1, omit_offsets=False, random_seed=1211)
    without_offsets = model.fit(draws=4, chains=1, omit_offsets=True, random_seed=1211)

    # The only difference between the two outputs should be the offset variables.
    offsets = {name for name in idata["posterior"] if name.endswith("_offset")}
    assert offsets == {"1|Subject_offset"}
    assert set(idata["posterior"]) ^ set(without_offsets["posterior"]) == offsets

    # In sample
    expected = model.predict(idata, inplace=False)
    actual = model.predict(without_offsets, inplace=False)
    np.testing.assert_allclose(actual["posterior"]["mu"], expected["posterior"]["mu"])

    # Out of sample
    new_data = data.iloc[[1, 6, 9]][["Days", "Subject"]]
    expected = model.predict(idata, data=new_data, inplace=False)
    actual = model.predict(without_offsets, data=new_data, inplace=False)
    np.testing.assert_allclose(actual["predictions"]["mu"], expected["predictions"]["mu"])


@pytest.mark.parametrize("omit_offsets", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_noncentered_normal_location_dense_prediction(
    data_random_n100, mock_pymc_sample, monkeypatch, omit_offsets, nested
):
    """Keep the location for known and unseen groups in dense prediction."""

    monkeypatch.setattr(bmb.config, "SPARSE_DOT", False)
    location = bmb.Prior("Normal", mu=2, sigma=1)
    if nested:
        location = bmb.Prior("Normal", mu=location, sigma=bmb.Prior("HalfNormal", sigma=1))
    prior = bmb.Prior(
        "Normal",
        mu=location,
        sigma=bmb.Prior("HalfNormal", sigma=1),
    )
    model = bmb.Model(
        "continuous1 ~ 0 + (1|binary_cat)",
        data_random_n100,
        priors={"1|binary_cat": prior},
    )
    idata = model.fit(draws=10, chains=2, random_seed=12, omit_offsets=omit_offsets)
    new_data = data_random_n100.head(2).assign(binary_cat=["a", "new_group"])
    shifted = idata.copy(deep=True)
    shifted.posterior["1|binary_cat"] += 3
    shifted.posterior["1|binary_cat_mu"] += 3
    if nested:
        shifted.posterior["1|binary_cat_mu_mu"] += 3

    result = model.predict(idata, data=new_data, random_seed=42, inplace=False)
    shifted_result = model.predict(shifted, data=new_data, random_seed=42, inplace=False)

    assert result.predictions["mu"].shape == (2, 10, 2)
    np.testing.assert_allclose(
        result.predictions["mu"].values[..., 0], idata.posterior["1|binary_cat"].values[..., 0]
    )
    np.testing.assert_allclose(shifted_result.predictions["mu"], result.predictions["mu"] + 3)


@pytest.mark.real_sampling
def test_potential_changes_slope_posterior():
    """An informative potential shifts and concentrates the posterior slope."""
    rng = np.random.default_rng(123)
    data = pd.DataFrame({"x": np.linspace(-0.01, 0.01, 24), "y": rng.normal(0, 0.2, 24)})
    # The potential is equivalent to a normal(2, 0.1^2) prior.
    # It pushes the slope to be near 2.
    # Combined with the normal(0, 1^2) prior on the slope, it's still quite close to N(2, 0.1^2),
    # still favoring posteriors concentrated around 2.
    model = bmb.Model(
        "y ~ x",
        data,
        priors={
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "x": bmb.Prior("Normal", mu=0, sigma=1),
            "sigma": 0.2,
        },
        potentials=[("x", lambda slope: -0.5 * ((slope - 2) / 0.1) ** 2)],
        center_predictors=False,
    )
    idata = model.fit(draws=500, tune=400, chains=2, random_seed=123)
    assert idata["posterior"]["x"].mean().item() == pytest.approx(2, abs=0.05)
    assert idata["posterior"]["x"].std().item() < 0.15


@pytest.mark.real_sampling
def test_recovers_exponential_decay_coefficients():
    """Recover the amplitude and rate of a simulated exponential decay."""
    rng = np.random.default_rng(123)
    time = np.linspace(0, 4, 60)
    y = 0.4 + 1.8 * np.exp(-0.7 * time) + rng.normal(0, 0.1, len(time))
    data = pd.DataFrame({"time": time, "y": y})
    formula = bmb.Formula(
        "y ~ baseline + amplitude * exp(-rate * time)", nlpars=("baseline", "amplitude", "rate")
    )
    priors = {
        "baseline": 0.4,
        "amplitude": bmb.Prior("HalfNormal", sigma=2),
        "rate": bmb.Prior("HalfNormal", sigma=1),
        "sigma": 0.1,
    }
    model = bmb.Model(formula, data, family="gaussian", link="identity", priors=priors)
    idata = model.fit(draws=1000, tune=400, chains=2, random_seed=123)
    assert idata.posterior["amplitude"].mean().item() == pytest.approx(1.8, abs=0.025)
    assert idata.posterior["rate"].mean().item() == pytest.approx(0.7, abs=0.025)


def test_fit_reports_missing_sampler_dependencies(monkeypatch, data_random_n100):
    """Identify the missing packages when the requested sampler is unavailable."""
    monkeypatch.setitem(sys.modules, "blackjax", None)
    monkeypatch.setitem(sys.modules, "jax", None)
    model = bmb.Model("continuous1 ~ continuous2", data_random_n100)

    with pytest.raises(ImportError, match=r"'blackjax' requires package\(s\): blackjax, jax"):
        model.fit(inference_method="blackjax")


def test_fit_only_registers_requested_offsets(mock_pymc_sample, sleepstudy):
    """Return requested offsets without adding them to the persistent model graph."""
    model = bmb.Model("Reaction ~ 1 + (1 | Subject)", sleepstudy)
    model.build()

    retained = model.fit(draws=4, chains=1, omit_offsets=False, random_seed=1211)
    omitted = model.fit(draws=4, chains=1, random_seed=1211)

    assert "1|Subject_offset" not in model.backend.model.named_vars
    assert "1|Subject_offset" not in omitted.posterior
    np.testing.assert_allclose(
        retained.posterior["1|Subject_offset"],
        retained.posterior["1|Subject"] / retained.posterior["1|Subject_sigma"],
    )


@pytest.mark.real_sampling
def test_fit_var_names(data_random_n100):
    """fit(var_names=...) keeps only the requested posterior variables."""
    model = bmb.Model("continuous1 ~ continuous2", data_random_n100)
    result = model.fit(chains=1, draws=20, tune=20, random_seed=1234, var_names=["continuous2"])
    assert set(result.posterior.data_vars) == {"continuous2"}


@pytest.mark.parametrize("var_names", ["mu", ["mu"]])
def test_fit_var_names_unknown(data_random_n100, var_names):
    """Unknown var_names raise instead of silently sampling everything."""
    model = bmb.Model("continuous1 ~ continuous2", data_random_n100)
    with pytest.raises(ValueError, match="not sampled by default"):
        model.fit(chains=1, draws=20, tune=20, var_names=var_names)


def test_fit_var_names_rejected_for_vi(data_random_n100):
    """var_names is MCMC-only and says so for VI."""
    model = bmb.Model("continuous1 ~ continuous2", data_random_n100)
    with pytest.raises(ValueError, match="only supported for MCMC"):
        model.fit(inference_method="vi", var_names=["continuous2"])

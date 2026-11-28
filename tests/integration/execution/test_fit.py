import logging
import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytest
from pytensor.sparse import StructuredDot
import bambi as bmb
from tests.helpers import assert_ip_dlogp, graph_contains_op, linear_data


def test_categorical_term(mock_pymc_sample):
    rng = np.random.default_rng(121195)
    data = pd.DataFrame(
        {
            "y": rng.normal(size=6),
            "x1": rng.normal(size=6),
            "x2": [1, 1, 0, 0, 1, 1],
            "g1": ["a"] * 3 + ["b"] * 3,
            "g2": ["x", "x", "z", "z", "y", "y"],
        }
    )
    model = bmb.Model("y ~ x1 + x2 + g1 + (g1|g2) + (x2|g2)", data)
    model.build()
    assert_ip_dlogp(model)
    fitted = model.fit(chains=2)
    df = az.summary(fitted)
    names = {
        "Intercept",
        "Intercept_centered",
        "x1",
        "x2",
        "g1[b]",
        "1|g2_sigma",
        "g1|g2_sigma[b]",
        "x2|g2_sigma",
        "sigma",
        "1|g2[x]",
        "1|g2[y]",
        "1|g2[z]",
        "g1|g2[x, b]",
        "g1|g2[y, b]",
        "g1|g2[z, b]",
        "x2|g2[x]",
        "x2|g2[y]",
        "x2|g2[z]",
    }
    assert set(df.index) == names


def test_omit_offsets_false(data_random_n100, mock_pymc_sample):
    model = bmb.Model("continuous1 ~ continuous2 + (continuous2|binary_cat)", data_random_n100)
    model.build()
    assert_ip_dlogp(model)
    idata = model.fit(chains=2, omit_offsets=False)
    offsets = set(var for var in idata.posterior.data_vars if var.endswith("_offset"))
    assert offsets == {"1|binary_cat_offset", "continuous2|binary_cat_offset"}


def test_omit_offsets_true(data_random_n100, mock_pymc_sample):
    model = bmb.Model("continuous1 ~ continuous2 + (continuous2|binary_cat)", data_random_n100)
    idata = model.fit(chains=2, omit_offsets=True)
    model.predict(idata)
    model.predict(idata, kind="response")
    assert_ip_dlogp(model)
    offsets = [var for var in idata.posterior.var() if var.endswith("_offset")]
    assert not offsets


def test_plot_priors(data_crossed):
    model = bmb.Model("Y ~ 0 + threecats", data_crossed)
    with pytest.raises(ValueError, match="Model is not built yet"):
        model.plot_priors()
    model.build()
    model.plot_priors()


def test_non_sampler_operations_suppress_pymc_logs(data_random_n100, mock_pymc_sample, caplog):
    model = bmb.Model("continuous1 ~ continuous2", data_random_n100)
    idata = model.fit(draws=4, chains=2)

    caplog.clear()
    caplog.set_level(logging.INFO, logger="pymc")
    model.prior_predictive(draws=4)
    model.predict(idata, kind="response")
    model.compute_log_likelihood(idata)

    assert not any(
        record.name == "pymc.sampling.forward" and record.getMessage().startswith("Sampling:")
        for record in caplog.records
    )


def test_init_fallback(caplog, monkeypatch, mock_pymc_sample):
    model = bmb.Model("y ~ x", linear_data())
    sample = pm.sample
    initializations = []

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


def test_2d_response_no_shape(mock_pymc_sample):
    """
    This tests whether a model where there's a single linear predictor and a response with
    response.ndim > 1 works well, without Bambi causing any shape problems.
    See https://github.com/bambinos/bambi/pull/629
    Updated https://github.com/bambinos/bambi/pull/632
    """

    def fn(name, p, observed, n, **kwargs):
        # Binomial responses expose successes and trials as separate inputs.
        # It's the users' responsibility to take only the observation dimension.
        kwargs["dims"] = kwargs.get("dims")[0]
        return pm.Binomial(name, p=p, n=n, observed=observed, **kwargs)

    likelihood = bmb.Likelihood("CustomBinomial", params=["p"], parent="p", dist=fn)
    link = bmb.Link("logit")
    family = bmb.Family("custom-binomial", likelihood, link)

    data = pd.DataFrame(
        {
            "x": np.array([1.6907, 1.7242, 1.7552, 1.7842, 1.8113, 1.8369, 1.8610, 1.8839]),
            "n": np.array([59, 60, 62, 56, 63, 59, 62, 60]),
            "y": np.array([6, 13, 18, 28, 52, 53, 61, 60]),
        }
    )

    model = bmb.Model("prop(y, n) ~ x", data, family=family)
    model.build()
    assert_ip_dlogp(model)
    model.fit(chains=2)


def test_sparse_dot_univariate(mock_pymc_sample, monkeypatch):
    rng = np.random.default_rng(121195)
    data = pd.DataFrame(
        {
            "y": rng.normal(size=6),
            "x1": rng.normal(size=6),
            "x2": [1, 1, 0, 0, 1, 1],
            "g1": ["a"] * 3 + ["b"] * 3,
            "g2": ["x", "x", "z", "z", "y", "y"],
        }
    )

    formula = "y ~ x1 + x2 + g1 + (g1|g2) + (x2|g2)"
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", False)
    model_dense = bmb.Model(formula, data)

    monkeypatch.setattr(bmb.config, "SPARSE_DOT", True)
    model_sparse = bmb.Model(formula, data)

    idata_sparse = model_sparse.fit(chains=2)
    # NOTE: names for dense are tested elsewhere
    names = {
        "Intercept",
        "Intercept_centered",
        "x1",
        "x2",
        "g1[b]",
        "1|g2_sigma",
        "g1|g2_sigma[b]",
        "x2|g2_sigma",
        "sigma",
        "1|g2[x]",
        "1|g2[y]",
        "1|g2[z]",
        "g1|g2[x, b]",
        "g1|g2[y, b]",
        "g1|g2[z, b]",
        "x2|g2[x]",
        "x2|g2[y]",
        "x2|g2[z]",
    }
    assert set(az.summary(idata_sparse).index) == names


def test_sparse_dot_multivariate(data_inhaler, mock_pymc_sample, monkeypatch):
    formula = "rating ~ 1 + period + treat + (1 + treat|subject)"

    monkeypatch.setattr(bmb.config, "SPARSE_DOT", False)
    model_dense = bmb.Model(formula, data_inhaler, family="categorical")

    monkeypatch.setattr(bmb.config, "SPARSE_DOT", True)
    model_sparse = bmb.Model(formula, data_inhaler, family="categorical")

    idata_dense = model_dense.fit(chains=2)
    idata_sparse = model_sparse.fit(chains=2)
    assert set(az.summary(idata_dense).index) == set(az.summary(idata_sparse).index)

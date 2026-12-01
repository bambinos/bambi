import logging
import numpy as np
import pandas as pd
import pymc as pm
import bambi as bmb
from tests.helpers import assert_ip_dlogp, linear_data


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

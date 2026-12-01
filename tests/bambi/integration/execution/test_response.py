from tests.bambi.integration.helpers import competing_risks_model
import numpy as np
import pytest


@pytest.mark.parametrize(
    "family", ["exponential", "weibull", "weibull_ph", "lognormal", "loglogistic", "gamma", "wald"]
)
def test_competing_risks_initial_log_density(family):
    model = competing_risks_model(family)
    model.build()
    assert np.isfinite(model.backend.model.compile_logp()(model.backend.model.initial_point()))

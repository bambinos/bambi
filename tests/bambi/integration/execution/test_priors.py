import pytest
import bambi as bmb
import numpy as np

import pytensor.tensor as pt


@pytest.mark.parametrize("shape", [(1,), (1, 1)])
@pytest.mark.parametrize("target", ["Intercept", "continuous2", "1|categorical1", "sigma"])
def test_singleton_prior_arguments(data_random_n100, shape, target):
    sigma = np.ones(shape)
    if target == "sigma":
        prior = bmb.Prior("HalfNormal", sigma=sigma)
    else:
        if target == "1|categorical1":
            sigma = bmb.Prior("HalfNormal", sigma=sigma)
        prior = bmb.Prior("Normal", mu=np.zeros(shape), sigma=sigma)
    model = bmb.Model(
        "continuous1 ~ continuous2 + (1|categorical1)",
        data_random_n100,
        priors={target: prior},
        noncentered=False,
        center_predictors=False,
    )
    model.build()
    pm_model = model.backend.model
    expected_shape = (4,) if target == "1|categorical1" else ()
    assert tuple(pm_model[target].shape.eval()) == expected_shape
    assert np.isfinite(pm_model.compile_logp()(pm_model.initial_point()))


def test_custom_link(data_random_n100):
    likelihood = bmb.Likelihood("Bernoulli", parent="p")
    link = bmb.Link(
        "my_logit",
        inverse_link=lambda x: pt.zeros_like(x) + 0.25,
    )
    family = bmb.Family("bernoulli", likelihood, link)
    model = bmb.Model("binary_num ~ continuous1 + continuous2", data_random_n100, family=family)
    model.build()
    assert np.allclose(model.backend.model["p"].eval(), 0.25)

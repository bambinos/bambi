import numpy as np
import pymc as pm
import pytest
from pymc.model_graph import random_variable_symbol

from bambi.backend.pymc.dist import CENTERED_DISTRIBUTIONS


@pytest.mark.parametrize(
    ("distribution", "args", "kwargs"),
    [
        (pm.AsymmetricLaplace, (), {"mu": 1, "b": 2, "q": 0.4}),
        (pm.Cauchy, (), {"alpha": 1, "beta": 2}),
        (pm.ExGaussian, (), {"mu": 1, "sigma": 2, "nu": 3}),
        (pm.Flat, (), {}),
        (pm.Gumbel, (), {"mu": 1, "beta": 2}),
        (pm.Laplace, (), {"mu": 1, "b": 2}),
        (pm.Logistic, (), {"mu": 1, "s": 2}),
        (pm.Moyal, (), {"mu": 1, "sigma": 2}),
        (pm.Normal, (1, None), {"tau": 2}),
        (pm.SkewNormal, (), {"mu": 1, "sigma": 2, "alpha": 0.5}),
        (pm.SkewStudentT, (4, 3), {"mu": 1, "sigma": 2}),
        (pm.StudentT, (5,), {"mu": 1, "lam": 2}),
    ],
)
def test_centered_distribution_preserves_original_logp(distribution, args, kwargs):
    coords = {"contrast": ["a", "b"]}
    with pm.Model(coords=coords) as model:
        slope = pm.Normal("slope", dims="contrast")
        offset = 2 * slope
        centered = CENTERED_DISTRIBUTIONS[distribution]
        intercept = centered("intercept", *args, offset=offset, dims="contrast", **kwargs)

    value = np.array([1.5, -0.5])
    slope_value = np.array([0.25, 0.5])
    point = {model.rvs_to_values[intercept].name: value + 2 * slope_value, "slope": slope_value}
    point_logp = model.compile_logp()(point)
    expected = pm.logp(distribution.dist(*args, **kwargs), value).eval()
    slope_logp = pm.logp(pm.Normal.dist(), slope_value).eval()
    np.testing.assert_allclose(point_logp, expected.sum() + slope_logp.sum())
    assert np.isfinite(model.compile_logp()(model.initial_point()))
    assert random_variable_symbol(intercept) == distribution.__name__
    if distribution is pm.Flat:
        with pytest.raises(NotImplementedError, match="Cannot sample from flat variable"):
            pm.draw(intercept, random_seed=42)
    else:
        assert pm.draw(intercept, draws=3, random_seed=42).shape == (3, 2)

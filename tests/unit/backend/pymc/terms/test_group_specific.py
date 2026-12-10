import numpy as np
import pymc as pm
import pytest

from bambi.backend.pymc.terms.group_specific import build_distribution
from bambi.priors import Prior


@pytest.mark.parametrize("noncentered", [False, True])
def test_group_distribution_with_hyperprior(noncentered):
    """Group hyperpriors retain response dimensions under both parameterizations."""
    prior = Prior("Normal", mu=0, sigma=Prior("HalfNormal", sigma=2))
    with pm.Model(coords={"group": ["a", "b"], "category": ["one", "two"]}) as model:
        model.__bambi_attrs__ = {"offset_names": set()}
        rv = build_distribution(
            prior, "effect", ("group",), (), ("category",), noncentered, {"sigma": "scale"}, model
        )
    assert model.named_vars_to_dims["effect"] == ("group", "category")
    assert model.named_vars_to_dims["effect_scale"] == ("category",)
    assert tuple(rv.shape.eval()) == (2, 2)
    if noncentered:
        assert model.__bambi_attrs__["offset_names"] == {"effect_offset"}
        effect, offset, scale = pm.draw(
            [rv, model["effect_offset"], model["effect_scale"]], draws=5, random_seed=42
        )
        np.testing.assert_allclose(effect, offset * scale[:, None, :])
    else:
        assert not model.__bambi_attrs__["offset_names"]
        assert "effect_offset" not in model


@pytest.mark.parametrize("default_noncentered", [False, True])
def test_group_distribution_without_random_hyperprior_is_centered(default_noncentered):
    """Fixed Normal parameters do not introduce an offset random variable."""
    prior = Prior("Normal", mu=0, sigma=1)
    with pm.Model(coords={"group": ["a", "b"]}) as model:
        model.__bambi_attrs__ = {"offset_names": set()}
        rv = build_distribution(
            prior, "effect", ("group",), (), (), default_noncentered, None, model
        )
    assert rv is model["effect"]
    assert "effect_offset" not in model
    assert not model.__bambi_attrs__["offset_names"]
    assert tuple(rv.shape.eval()) == (2,)


@pytest.mark.parametrize("override", [False, True])
def test_group_prior_noncentered_override(override):
    """An explicit prior-level noncentering choice overrides the global default."""
    prior = Prior("Normal", mu=0, sigma=Prior("HalfNormal", sigma=1))
    prior.noncentered = override
    with pm.Model(coords={"group": ["a", "b"]}) as model:
        model.__bambi_attrs__ = {"offset_names": set()}
        build_distribution(prior, "effect", ("group",), (), (), not override, None, model)
    assert ("effect_offset" in model.named_vars) is override
    assert ("effect_offset" in model.__bambi_attrs__["offset_names"]) is override

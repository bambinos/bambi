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


class TestNoncenteredNormalLocation:
    @pytest.fixture
    def model(self):
        model = pm.Model(coords={"group": ["a", "b"], "category": ["one", "two"]})
        model.__bambi_attrs__ = {"offset_names": set()}
        return model

    def test_omitted_location(self, model):
        """Use zero when the prior omits the location."""
        prior = Prior("Normal", sigma=Prior("HalfNormal", sigma=1))

        rv = build_distribution(prior, "effect", ("group",), (), ("category",), True, None, model)
        effect, offset, sigma = pm.draw(
            [rv, model["effect_offset"], model["effect_sigma"]], draws=7, random_seed=1
        )

        assert effect.shape == (7, 2, 2)
        np.testing.assert_allclose(effect, offset * sigma[:, None, :])

    def test_fixed_location(self, model):
        """Apply the supplied location for each group and response category."""
        location = np.array([[1.0, 2.0], [3.0, 4.0]])
        prior = Prior("Normal", mu=location, sigma=Prior("HalfNormal", sigma=1))

        rv = build_distribution(prior, "effect", ("group",), (), ("category",), True, None, model)
        effect, offset, sigma = pm.draw(
            [rv, model["effect_offset"], model["effect_sigma"]], draws=9, random_seed=2
        )

        assert effect.shape == (9, 2, 2)
        np.testing.assert_allclose(effect, location + offset * sigma[:, None, :])

    def test_location_hyperprior(self, model):
        """Share the location draw across groups for each response category."""
        location = Prior("Normal", mu=2, sigma=0.5)
        prior = Prior("Normal", mu=location, sigma=Prior("HalfNormal", sigma=1))

        rv = build_distribution(prior, "effect", ("group",), (), ("category",), True, None, model)
        effect, offset, sigma, mu = pm.draw(
            [rv, model["effect_offset"], model["effect_sigma"], model["effect_mu"]],
            draws=11,
            random_seed=3,
        )

        assert effect.shape == (11, 2, 2)
        np.testing.assert_allclose(effect, mu[:, None, :] + offset * sigma[:, None, :])


def test_noncentered_normal_requires_random_scale():
    """Reject a random Normal location with fixed scale when non-centering is enabled."""
    prior = Prior("Normal", mu=Prior("Normal", mu=2, sigma=1), sigma=1)
    model = pm.Model(coords={"group": ["a", "b"]})
    model.__bambi_attrs__ = {"offset_names": set()}

    with pytest.raises(NotImplementedError, match="non-centered parametrization"):
        build_distribution(prior, "effect", ("group",), (), (), True, None, model)

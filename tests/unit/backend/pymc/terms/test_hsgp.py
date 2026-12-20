import numpy as np
import pandas as pd
import pymc as pm
import pytest
from formulae import design_matrices

from bambi.backend.pymc.coords import coords_from_hsgp
from bambi.backend.pymc.terms.hsgp import build_covariance_function, build_hsgp_term
from bambi.backend.pymc.terms.info import HSGPTermInfo
from bambi.families.types import ParamSpec
from bambi.terms import HSGPTerm
from bambi.transformations import HSGP


def test_hsgp_covariance_and_contribution():
    """Use the requested covariance and produce one HSGP contribution per observation."""
    data = pd.DataFrame({"x": np.linspace(0, 2, 8)})
    name = "hsgp(x, m=4, c=2)"
    design = design_matrices(name, data, extra_namespace={"hsgp": HSGP})
    term = HSGPTerm(design.common.terms[name], {"sigma": 2, "ell": 1})
    info = HSGPTermInfo(term, coords_from_hsgp(term))
    with pm.Model(coords={"__obs__": range(len(data))}) as model:
        model.__bambi_attrs__ = {}
        covariance = build_covariance_function(term, model)[0]
        contribution = build_hsgp_term(info, ParamSpec(["identity"]), model)
    points = np.array([[0.0], [1.0]])
    np.testing.assert_allclose(
        covariance(points).eval(), 4 * np.exp(-0.5 * (points - points.T) ** 2)
    )
    assert model.named_vars_to_dims[name] == ("__obs__",)
    assert pm.draw(contribution, random_seed=42).shape == (8,)
    assert term.hsgp is not None


@pytest.mark.parametrize(("centered", "share_cov"), [(True, True), (False, False)])
def test_grouped_hsgp_contribution(centered, share_cov):
    """Grouped HSGPs update predictors within the corresponding basis."""
    data = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0] * 2, "g": ["a"] * 4 + ["b"] * 4})
    name = (
        f'hsgp(x, by=g, m=4, c=2, cov="Matern32", ' f"centered={centered}, share_cov={share_cov})"
    )
    design = design_matrices(name, data, extra_namespace={"hsgp": HSGP})
    term = HSGPTerm(design.common.terms[name], {"sigma": 2, "ell": 1})
    info = HSGPTermInfo(term, coords_from_hsgp(term))
    with pm.Model(coords={"__obs__": range(len(data))}) as model:
        model.__bambi_attrs__ = {}
        contribution = build_hsgp_term(info, ParamSpec(["identity"]), model)
    original = pm.draw(contribution, random_seed=42)
    assert original.shape == (8,)
    assert set(term.hsgp) == {"a", "b"}
    assert model.named_vars_to_dims[f"{name}_weights"] == (
        f"{name}_weights_dim",
        f"{name}_by",
    )
    assert (f"{name}_weights_raw" in model.named_vars) is not centered
    with model:
        pm.set_data({f"{name}_data": np.full((8, 1), 1.5)})
    updated = pm.draw(contribution, random_seed=42)
    np.testing.assert_allclose(updated[:4], np.repeat(updated[0], 4))
    np.testing.assert_allclose(updated[4:], np.repeat(updated[4], 4))
    assert not np.allclose(original, updated)

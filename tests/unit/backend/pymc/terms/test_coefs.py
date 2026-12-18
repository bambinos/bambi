import numpy as np
import pymc as pm
import pytest

from bambi.backend.pymc.terms.coefs import build_coefficient_rv
from bambi.backend.pymc.utils import loc_scale_transform
from bambi.priors import Prior


@pytest.mark.parametrize(
    ("noncentered", "random_scale", "expected_transform"),
    [(True, True, loc_scale_transform), (True, False, None), (False, True, None)],
)
def test_build_coefficient_rv(noncentered, random_scale, expected_transform):
    """Use the offset transform only when requested and a Normal parameter is estimated."""
    with pm.Model(coords={"x_dim": range(2)}) as model:
        model.__bambi_attrs__ = {"offset_terms": []}
        scale = pm.HalfNormal("scale") if random_scale else np.array(1.0)
    kwargs = {"mu": np.array(0.0), "sigma": scale}

    rv = build_coefficient_rv(Prior("Normal"), "x", kwargs, ("x_dim",), noncentered, model)

    assert model.rvs_to_transforms[rv] is expected_transform
    assert model.__bambi_attrs__["offset_terms"] == (["x"] if expected_transform else [])
    assert model.named_vars_to_dims["x"] == ("x_dim",)

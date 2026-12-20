import numpy as np
import pymc as pm
import pytest
from formulae import design_matrices

from bambi.backend.pymc.coords import coords_from_smooth
from bambi.backend.pymc.terms.info import SmoothTermInfo
from bambi.backend.pymc.terms.smooth import _broadcast_curvature, build_smooth_term
from bambi.families.types import ParamSpec
from bambi.priors import Prior
from bambi.terms import SmoothTerm
from bambi.transformations import CRSpline


def test_grouped_smooth_with_fixed_and_non_gaussian_blocks(grouped_smooth_data):
    """Grouped splines combine fixed coefficients and curvature hyperpriors."""
    name = "cr(x, df=6, by=group, shared=False)"
    design = design_matrices(name, grouped_smooth_data, extra_namespace={"cr": CRSpline})
    with pytest.warns(UserWarning, match="linear"):
        term = SmoothTerm(
            design.common.terms[name],
            {
                "linear": np.array([1.0, 2.0, 3.0]),
                "curvature": Prior(
                    "StudentT",
                    nu=3,
                    mu=0,
                    sigma=Prior("HalfNormal", sigma=Prior("HalfNormal", sigma=1)),
                ),
            },
        )
    info = SmoothTermInfo(term, coords_from_smooth(term))
    with pm.Model(coords={"__obs__": range(len(grouped_smooth_data))}) as model:
        model.__bambi_attrs__ = {}
        _, coefficients = build_smooth_term(info, ParamSpec(["identity"]), model)
    result, curvature, scale = pm.draw(
        [coefficients, model[f"{name}_curvature"], model[f"{name}_curvature_sigma"]],
        random_seed=42,
    )
    result = result.reshape(3, 6)
    np.testing.assert_array_equal(result[:, 0], [1, 2, 3])
    np.testing.assert_array_equal(result[:, 1:], curvature)
    assert scale.shape == (3,)
    assert np.all(scale > 0)
    assert f"{name}_curvature_sigma_sigma" in model


def test_broadcast_curvature_keeps_component_vector_without_groups():
    """Ungrouped curvature arrays preserve component-wise prior arguments."""
    value = np.array([1.0, 2.0, 3.0])
    result = _broadcast_curvature(value, (3,))
    np.testing.assert_array_equal(result.eval(), value)


def test_broadcast_curvature_rejects_incompatible_group_shape():
    """Curvature parameters cannot silently broadcast a wrong number of groups."""
    with pytest.raises((ValueError, TypeError, AssertionError)):
        _broadcast_curvature(np.array([1.0, 2.0, 3.0]), (2, 4)).eval()


def test_smooth_builder_rejects_vector_response_parameters(smooth_data):
    """Smooth coefficient construction rejects multivariate response dimensions."""
    from bambi.families.types import DimType

    name = "cr(x, df=6)"
    design = design_matrices(name, smooth_data, extra_namespace={"cr": CRSpline})
    term = SmoothTerm(
        design.common.terms[name],
        {
            "linear": Prior("Normal", mu=0, sigma=1),
            "curvature": Prior("Normal", mu=0, sigma=1),
        },
    )
    info = SmoothTermInfo(term, coords_from_smooth(term))
    with pm.Model(coords={"__obs__": range(len(smooth_data)), "category": ["a", "b"]}) as model:
        model.__bambi_attrs__ = {"response_coords": {"category": ["a", "b"]}}
        with pytest.raises(NotImplementedError, match="scalar response"):
            build_smooth_term(info, ParamSpec(["identity"], coefs_dim=DimType.RESPONSE), model)

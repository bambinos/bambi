from types import SimpleNamespace

import numpy as np
import pandas as pd
import pymc as pm
import pytest
from formulae import design_matrices
from scipy.special import expit

from bambi.backend.pymc.parameters.conditional.build import (
    build_additive_predictor,
    build_conditional_parameter,
)
from bambi.backend.pymc.parameters.conditional.state import (
    DenseGroupSpecificParameterGraph,
    GroupSpecificGraphState,
    SparseGroupSpecificParameterGraph,
    make_conditional_info,
)
from bambi.config import config
from bambi.defaults import get_builtin_family
from bambi.families.types import ParamSpec
from bambi.nonlinear import NonlinearExpression
from bambi.parameters import ConditionalCoefficient, ConditionalParameter
from bambi.priors import Prior


@pytest.mark.parametrize(
    ("family_name", "name", "is_parent", "inverse"),
    [("bernoulli", "p", True, expit), ("gaussian", "sigma", False, np.exp)],
)
def test_conditional_parameter_inverse_link_and_offset(family_name, name, is_parent, inverse):
    """Conditional parameters apply the inverse link after summing common terms and offsets."""
    data = pd.DataFrame({"x": [1.0, 2.0, 3.0], "exposure": [0.2, 0.4, 0.6]})
    design = design_matrices("1 + x + offset(exposure)", data)
    spec = SimpleNamespace(center_predictors=False, noncentered=True)
    prior = Prior("Normal", mu=0, sigma=1)
    parameter = ConditionalParameter(
        name, design, {"Intercept": prior, "x": prior}, spec, is_parent=is_parent
    )
    info = make_conditional_info(parameter)
    with pm.Model(coords={"__obs__": range(len(data))}) as model:
        model.__bambi_attrs__ = {"offset_names": set()}
        value = build_conditional_parameter(
            info, get_builtin_family(family_name), GroupSpecificGraphState(), model, {}, data
        )
    prefix = "" if is_parent else f"{name}_"
    result, intercept, slope = pm.draw(
        [value, model[f"{prefix}Intercept"], model[f"{prefix}x"]], draws=4, random_seed=42
    )
    linear = (
        intercept[:, None] + slope[:, None] * data["x"].to_numpy() + data["exposure"].to_numpy()
    )
    np.testing.assert_allclose(result, inverse(linear))
    assert model.named_vars_to_dims[name] == ("__obs__",)


@pytest.mark.parametrize("sparse", [False, True])
def test_additive_predictor_with_group_effects(sparse, monkeypatch):
    """Dense and sparse group effects agree with their explicit coefficient expansion."""
    monkeypatch.setattr(config, "SPARSE_DOT", sparse)
    data = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "g": ["a", "b", "a", "b"]})
    design = design_matrices("1 + x + (1 + x | g)", data)
    spec = SimpleNamespace(center_predictors=True, noncentered=True)
    prior = Prior("Normal", mu=0, sigma=1)
    group_prior = Prior("Normal", mu=0, sigma=Prior("HalfNormal", sigma=1))
    parameter = ConditionalCoefficient(
        "a", design, {"Intercept": prior, "x": prior, "group_specific": group_prior}, spec
    )
    info = make_conditional_info(parameter)
    state = GroupSpecificGraphState()
    with pm.Model(coords={"__obs__": range(len(data))}) as model:
        model.__bambi_attrs__ = {"offset_names": set()}
        predictor = build_additive_predictor(info, ParamSpec(["identity"]), state, model)
    graph_type = SparseGroupSpecificParameterGraph if sparse else DenseGroupSpecificParameterGraph
    assert isinstance(state.parameters["a"], graph_type)
    value, intercept, slope, group_intercept, group_slope = pm.draw(
        [predictor, model["a_Intercept"], model["a_x"], model["a_1|g"], model["a_x|g"]],
        draws=4,
        random_seed=42,
    )
    group_index = np.array([0, 1, 0, 1])
    expected = (
        intercept[:, None]
        + slope[:, None] * data["x"].to_numpy()
        + group_intercept[:, group_index]
        + group_slope[:, group_index] * data["x"].to_numpy()
    )
    np.testing.assert_allclose(value, expected)


def test_nonlinear_coefficient_broadcasts_additive_predictor_over_inherited_dimensions():
    """Additive predictors broadcast over dimensions inherited from nonlinear inputs."""
    data = pd.DataFrame({"x": [1.0, 2.0, 4.0]})
    parameter = ConditionalCoefficient(
        "a",
        design_matrices("0 + x", data),
        {"x": Prior("Normal", mu=0, sigma=1)},
        SimpleNamespace(center_predictors=False, noncentered=True),
        expression=NonlinearExpression.parse("location"),
    )
    coords = {"__obs__": range(len(data)), "response_dim": ["first", "second"]}
    offsets = np.array([0.2, -0.4])
    with pm.Model(coords=coords) as model:
        location = pm.Data("location", offsets, dims="response_dim")
        coefficient = build_conditional_parameter(
            make_conditional_info(parameter),
            get_builtin_family("gaussian"),
            GroupSpecificGraphState(),
            model,
            {"location": location},
            data,
        )

    actual, slope = pm.draw([coefficient, model["a_x"]], random_seed=42)

    assert model.named_vars_to_dims["a"] == ("__obs__", "response_dim")
    np.testing.assert_allclose(actual, slope * data["x"].to_numpy()[:, None] + offsets)


def test_ensure_2d_expands_vectors_but_preserves_matrices():
    """Concatenation helpers add a coefficient axis only for one-dimensional input."""
    import pytensor.tensor as pt
    from bambi.backend.pymc.parameters.conditional.build import _ensure_2d

    vector = pt.as_tensor_variable(np.array([1.0, 2.0, 3.0]))
    matrix = pt.as_tensor_variable(np.arange(6).reshape(3, 2))
    np.testing.assert_array_equal(_ensure_2d(vector).eval(), [[1], [2], [3]])
    assert _ensure_2d(matrix) is matrix

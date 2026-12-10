"""Unit tests for new-data preparation and group-specific prediction graphs."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import pytensor.tensor as pt
import scipy.sparse as sp

from bambi.backend.pymc.parameters.conditional.prediction import (
    _build_new_dense_group_specific_data,
    _build_new_non_group_specific_data,
    _build_new_sparse_group_specific_data,
    _build_sparse_group_specific_block,
    _flatten_sparse_coefficient_block,
    _get_sparse_term_coefficients,
    _new_group_specific_predictor,
    build_new_dense_conditional_parameter_data,
    build_new_sparse_conditional_parameter_data,
)
from bambi.backend.pymc.parameters.conditional.state import (
    DenseGroupSpecificFactorPlan,
    SparseGroupSpecificFactorPlan,
    make_sparse_matrix_data,
)


def _term_info(label, factor="g", is_intercept=False, expr_name="x", expression_coords=None):
    """Construct the minimum term metadata used by prediction-data builders."""
    expr = SimpleNamespace(eval_new_data=lambda data: data["x"].to_numpy())
    term = SimpleNamespace(
        label=label,
        factor_name=factor,
        is_intercept=is_intercept,
        expr=expr,
        expr_name=expr_name,
    )
    return SimpleNamespace(term=term, expression_coords=expression_coords or {})


@pytest.mark.parametrize(
    "predictor",
    [
        np.array([2.0, 3.0, 4.0, 5.0]),
        np.array([[2.0, 20.0], [3.0, 30.0], [4.0, 40.0], [5.0, 50.0]]),
    ],
)
def test_sparse_group_specific_block_encodes_factor_major_columns(predictor):
    """CSR columns group together all expression coefficients for each factor level."""
    plan = SparseGroupSpecificFactorPlan(
        "mu",
        "g",
        1,
        (),
        np.array([1, 0, 1, 0]),
        (),
        2,
        {},
    )
    result = _build_sparse_group_specific_block(predictor, plan).toarray()
    values = predictor.reshape(4, -1)
    width = values.shape[1]
    expected = np.zeros((4, 2 * width))
    for row, group in enumerate(plan.groups_index):
        expected[row, group * width : (group + 1) * width] = values[row]
    np.testing.assert_array_equal(result, expected)


def test_sparse_block_excludes_unknown_groups_and_reserves_new_levels():
    """Unknown rows have zero fitted-group contributions and new levels reserve columns."""
    plan = SparseGroupSpecificFactorPlan(
        "mu",
        "g",
        1,
        (),
        np.array([0, -1, 1, -1]),
        ("new",),
        2,
        {},
    )
    matrix = _build_sparse_group_specific_block(np.array([2.0, 3.0, 4.0, 5.0]), plan)
    assert matrix.shape == (4, 3)
    np.testing.assert_array_equal(matrix.toarray(), [[2, 0, 0], [0, 0, 0], [0, 4, 0], [0, 0, 0]])


def test_sparse_block_preserves_observation_count_without_nonzero_entries():
    """CSR design matrices remain correctly shaped when all factor levels are unknown."""
    plan = SparseGroupSpecificFactorPlan(
        "mu",
        "g",
        1,
        (),
        np.array([-1, -1]),
        (),
        2,
        {},
    )
    matrix = _build_sparse_group_specific_block(np.ones((2, 3)), plan)
    assert matrix.shape == (2, 6)
    assert matrix.nnz == 0


def test_new_sparse_data_concatenates_terms_in_conditional_order():
    """The combined CSR matrix preserves the ordered coefficient blocks across factors."""
    first = _term_info("1|g", is_intercept=True)
    second = _term_info("x|g")
    third = _term_info("1|h", factor="h", is_intercept=True)
    group_g = SparseGroupSpecificFactorPlan(
        "mu",
        "g",
        1,
        (first, second),
        np.array([0, 1, -1]),
        ("new",),
        2,
        {"1|g": np.ones(3), "x|g": np.array([2.0, 3.0, 4.0])},
    )
    group_h = SparseGroupSpecificFactorPlan(
        "mu",
        "h",
        1,
        (third,),
        np.array([1, 0, 1]),
        (),
        2,
        {"1|h": np.ones(3)},
    )
    info = SimpleNamespace(label="mu", group_specific_terms=(first, second, third))
    result, coords = _build_new_sparse_group_specific_data(info, [group_g, group_h])
    names = make_sparse_matrix_data("mu")
    matrix = sp.csr_matrix(
        (result[names.data_name], result[names.indices_name], result[names.indptr_name]),
        shape=(3, int(result[names.ncols_name])),
    )
    expected = np.array(
        [
            [1, 0, 0, 2, 0, 0, 0, 1],
            [0, 1, 0, 0, 3, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 1],
        ]
    )
    np.testing.assert_array_equal(matrix.toarray(), expected)
    assert result[names.data_name].dtype.kind == "f"
    assert len(coords[names.entry_dim]) == matrix.nnz
    assert len(coords[names.indptr_dim]) == 4


def test_dense_group_plan_uses_one_group_index_for_shared_factor_terms():
    """Dense plans evaluate group memberships once per factor, not once per slope."""
    calls = []

    def eval_index(data):
        calls.append(len(data))
        return np.array([1, -1, 0]), ("new",)

    first = _term_info("1|g", is_intercept=True)
    second = _term_info("x|g")
    first.term.term = SimpleNamespace(eval_new_data_group_index=eval_index)
    factor = SimpleNamespace(factor_name="g", factor_ndim=1, terms=(first, second), groups_n=2)
    info = SimpleNamespace(label="mu", group_specific_factors=(factor,))
    plans = _build_new_dense_group_specific_data(info, pd.DataFrame({"x": [3, 4, 5]}))
    assert calls == [3]
    assert len(plans) == 1
    assert plans[0].terms == (first, second)
    assert plans[0].groups_new == ("new",)
    np.testing.assert_array_equal(plans[0].groups_index, [1, -1, 0])


def test_new_common_and_offset_data_preserve_model_coordinate_shapes():
    """Prepare a matrix-valued common predictor and a scalar offset for new observations."""
    new_data = pd.DataFrame({"x": [1, 3], "exposure": [2.5, 4.5]})
    basis = SimpleNamespace(
        label="basis",
        term=SimpleNamespace(eval_new_data=lambda data: np.column_stack([data.x, data.x**2])),
    )
    offset = SimpleNamespace(
        label="offset(exposure)", term=SimpleNamespace(eval_new_data=lambda data: data.exposure)
    )
    info = SimpleNamespace(
        common_terms=(SimpleNamespace(term=basis, data_dims=("__obs__", "basis_dim")),),
        offset_terms=(SimpleNamespace(term=offset, data_dims=("__obs__",)),),
        smooth_terms=(),
        hsgp_terms=(),
    )
    with pm.Model(coords={"__obs__": range(3), "basis_dim": range(2)}) as model:
        pm.Data("basis_data", np.zeros((3, 2)), dims=("__obs__", "basis_dim"))
        pm.Data("offset(exposure)_data", np.zeros(3), dims="__obs__")

    updated = _build_new_non_group_specific_data(info, new_data, model)

    # Both buffers follow the new rows while the common term retains its basis columns.
    np.testing.assert_array_equal(updated["basis_data"], [[1, 1], [3, 9]])
    assert updated["basis_data"].dtype == float
    np.testing.assert_array_equal(updated["offset(exposure)_data"], [2.5, 4.5])


def test_new_grouped_hsgp_data_splits_predictors_and_group_indices():
    """Grouped HSGP inputs place their group index in a separate mutable data buffer."""
    term = SimpleNamespace(
        label="gp",
        by_levels=("a", "b"),
        term=SimpleNamespace(
            eval_new_data=lambda data: np.array([[1.0, 2.0, 0.0], [3.0, 4.0, 1.0]])
        ),
    )
    info = SimpleNamespace(term=term)
    parameter_info = SimpleNamespace(
        common_terms=(), offset_terms=(), smooth_terms=(), hsgp_terms=(info,)
    )
    result = _build_new_non_group_specific_data(parameter_info, pd.DataFrame(index=range(2)), None)
    np.testing.assert_array_equal(result["gp_data"], [[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_array_equal(result["gp_by_idx"], [0, 1])
    assert result["gp_by_idx"].dtype.kind in "iu"


def test_sparse_coefficient_flattening_keeps_response_axis():
    """Sparse coefficient reshaping collapses factor/expression axes but not response axes."""
    coefficients = pt.as_tensor_variable(np.arange(12).reshape(2, 3, 2))
    np.testing.assert_array_equal(
        _flatten_sparse_coefficient_block(coefficients, 2).eval(), np.arange(12).reshape(6, 2)
    )
    np.testing.assert_array_equal(
        _get_sparse_term_coefficients(coefficients, False).eval(), np.arange(12).reshape(6, 2)
    )
    np.testing.assert_array_equal(
        _get_sparse_term_coefficients(coefficients, True).eval(), np.arange(12)
    )


def test_new_group_predictor_uses_constant_intercept():
    """Intercept predictors remain ones even when new data lacks a predictor column."""
    info = _term_info("1|g", is_intercept=True)
    np.testing.assert_array_equal(
        _new_group_specific_predictor(info, pd.DataFrame(index=range(3))), [1, 1, 1]
    )


@pytest.mark.parametrize("n_categories", [0, 2])
def test_new_group_coefficients_keep_existing_response_axes(n_categories):
    """Population draws for unseen groups retain response dimensions and stay unregistered."""
    from bambi.backend.pymc.parameters.conditional.prediction import _create_new_group_coefficients
    from bambi.priors import Prior

    coords = {"g_dim": ["a", "b"]}
    dims = ("g_dim",)
    if n_categories:
        coords["category"] = range(n_categories)
        dims += ("category",)
    with pm.Model(coords=coords) as model:
        pm.Normal("x|g", dims=dims)
        term = SimpleNamespace(
            label="x|g", prior=Prior("Normal", mu=0, sigma=1), hyperprior_alias={}
        )
        info = SimpleNamespace(term=term)
        new_coefficients = _create_new_group_coefficients(info, 3, 1, model)

    expected_shape = (3, n_categories) if n_categories else (3,)
    assert tuple(new_coefficients.shape.eval()) == expected_shape
    assert all(rv is not new_coefficients for rv in model.free_RVs)
    assert len(model.free_RVs) == 1
    assert pm.draw(new_coefficients, random_seed=42).shape == expected_shape


def test_new_group_coefficients_reuse_existing_hyperprior():
    """Unseen-group population draws depend on the fitted term's hyperprior RV."""
    from bambi.backend.pymc.parameters.conditional.prediction import _create_new_group_coefficients
    from bambi.priors import Prior
    from pytensor.graph import ancestors

    with pm.Model(coords={"g_dim": ["a", "b"]}) as model:
        scale = pm.HalfNormal("x|g_scale", sigma=1)
        pm.Normal("x|g", sigma=scale, dims="g_dim")
        term = SimpleNamespace(
            label="x|g",
            prior=Prior("Normal", mu=0, sigma=Prior("HalfNormal", sigma=1)),
            hyperprior_alias={"sigma": "scale"},
        )
        coefficients = _create_new_group_coefficients(SimpleNamespace(term=term), 2, 1, model)

    assert scale in set(ancestors([coefficients]))
    assert tuple(coefficients.shape.eval()) == (2,)
    assert {rv.name for rv in model.free_RVs} == {"x|g", "x|g_scale"}


def test_sparse_missing_group_contribution_zeros_out_known_rows():
    """Donor coefficients contribute only to rows whose fitted factor is unknown."""
    from bambi.backend.pymc.parameters.conditional.prediction import (
        _build_sparse_missing_group_contribution,
    )

    coefficients = np.array([5.0, 9.0])
    with pm.Model() as model:
        pm.Data("x|g", coefficients)
        info = _term_info("x|g")
        plan = SparseGroupSpecificFactorPlan(
            "mu",
            "g",
            1,
            (info,),
            np.array([0, -1, 1, -1]),
            (),
            2,
            {"x|g": np.array([2.0, 3.0, 4.0, 5.0])},
        )
        value = _build_sparse_missing_group_contribution(
            info,
            plan,
            pt.as_tensor_variable([0, 1, 0, 1]),
            np.array([False, True, False, True]),
            {},
            model,
        )
    np.testing.assert_allclose(value.eval(), [0.0, 27.0, 0.0, 45.0])


def test_sparse_missing_group_intercept_ignores_new_predictor_values():
    """Intercept-only donor contributions use unit predictors and mask known groups."""
    from bambi.backend.pymc.parameters.conditional.prediction import (
        _build_sparse_missing_group_contribution,
    )

    with pm.Model() as model:
        pm.Data("1|g", [2.0, 7.0])
        info = _term_info("1|g", is_intercept=True)
        plan = SparseGroupSpecificFactorPlan(
            "mu",
            "g",
            1,
            (info,),
            np.array([-1, 0, -1]),
            (),
            2,
            {"1|g": np.ones(3)},
        )
        value = _build_sparse_missing_group_contribution(
            info,
            plan,
            pt.as_tensor_variable([1, 0, 1]),
            np.array([True, False, True]),
            {},
            model,
        )
    np.testing.assert_allclose(value.eval(), [7.0, 0.0, 7.0])


def test_sparse_missing_group_contribution_preserves_response_categories():
    """Donor masks broadcast over response categories without exchanging their axes."""
    from bambi.backend.pymc.parameters.conditional.prediction import (
        _build_sparse_missing_group_contribution,
    )

    with pm.Model() as model:
        pm.Data("x|g", [[1.0, 10.0], [2.0, 20.0]])
        info = _term_info("x|g")
        plan = SparseGroupSpecificFactorPlan(
            "mu",
            "g",
            1,
            (info,),
            np.array([-1, 0, -1]),
            (),
            2,
            {"x|g": np.array([2.0, 3.0, 4.0])},
        )
        result = _build_sparse_missing_group_contribution(
            info,
            plan,
            pt.as_tensor_variable([0, 1, 1]),
            np.array([True, False, True]),
            {},
            model,
        )
    np.testing.assert_allclose(result.eval(), [[2.0, 20.0], [0.0, 0.0], [8.0, 80.0]])


def test_ungrouped_hsgp_new_data_keeps_all_predictor_columns():
    """New HSGP data without a grouping factor remains a two-dimensional input matrix."""
    term = SimpleNamespace(
        label="gp",
        by_levels=None,
        term=SimpleNamespace(eval_new_data=lambda data: np.array([[1.0, 2.0], [3.0, 4.0]])),
    )
    info = SimpleNamespace(term=term)
    parameter_info = SimpleNamespace(
        common_terms=(), offset_terms=(), smooth_terms=(), hsgp_terms=(info,)
    )
    result = _build_new_non_group_specific_data(parameter_info, pd.DataFrame(index=range(2)), None)
    assert set(result) == {"gp_data"}
    np.testing.assert_array_equal(result["gp_data"], [[1.0, 2.0], [3.0, 4.0]])


def test_build_new_dense_conditional_parameter_data():
    """Prepare predictor data and group-specific plans for dense prediction."""
    intercept = _term_info("1|g", is_intercept=True)
    slope = _term_info("x|g")

    intercept.term.term = SimpleNamespace(
        eval_new_data_group_index=lambda data: (
            np.array([0, 1, -1]),
            ("new",),
        )
    )

    factor = SimpleNamespace(
        factor_name="g",
        factor_ndim=1,
        terms=(intercept, slope),
        groups_n=2,
    )

    parameter_info = SimpleNamespace(
        label="mu",
        common_terms=(),
        offset_terms=(),
        smooth_terms=(),
        hsgp_terms=(),
        group_specific_factors=(factor,),
    )

    new_data = pd.DataFrame({"x": [2.0, 4.0, 6.0]})

    with pm.Model(coords={"__obs__": range(3)}) as model:
        pm.Data("x_data", [1.0, 2.0, 3.0], dims="__obs__")

        data, plans = build_new_dense_conditional_parameter_data(parameter_info, new_data, model)

    assert set(data) == {"g__idx", "x_data"}

    np.testing.assert_array_equal(data["g__idx"], [0, 1, -1])
    np.testing.assert_array_equal(data["x_data"], [2.0, 4.0, 6.0])

    assert len(plans) == 1
    plan = plans[0]

    assert isinstance(plan, DenseGroupSpecificFactorPlan)
    assert plan.parameter_label == "mu"
    assert plan.factor_name == "g"
    assert plan.terms == (intercept, slope)
    assert plan.groups_n == 2
    assert plan.groups_new == ("new",)
    np.testing.assert_array_equal(plan.groups_index, [0, 1, -1])


def test_build_new_sparse_conditional_parameter_data():
    """Prepare CSR buffers, coordinates, and group plans for sparse prediction."""
    intercept = _term_info("1|g", is_intercept=True)
    slope = _term_info("x|g")

    intercept.term.term = SimpleNamespace(
        eval_new_data_group_index=lambda data: (
            np.array([0, 1, -1]),
            ("new",),
        )
    )

    factor = SimpleNamespace(
        factor_name="g",
        factor_ndim=1,
        terms=(intercept, slope),
        groups_n=2,
    )

    parameter_info = SimpleNamespace(
        label="mu",
        common_terms=(),
        offset_terms=(),
        smooth_terms=(),
        hsgp_terms=(),
        group_specific_factors=(factor,),
        group_specific_terms=(intercept, slope),
    )

    new_data = pd.DataFrame({"x": [2.0, 4.0, 6.0]})

    data, plans, coords = build_new_sparse_conditional_parameter_data(
        parameter_info, new_data, model=None
    )

    names = make_sparse_matrix_data("mu")

    assert set(data) == {
        names.data_name,
        names.indices_name,
        names.indptr_name,
        names.ncols_name,
    }

    matrix = sp.csr_matrix(
        (
            data[names.data_name],
            data[names.indices_name],
            data[names.indptr_name],
        ),
        shape=(len(new_data), int(data[names.ncols_name])),
    )

    # Columns follow term order, with one coefficient per group:
    # [1|g:a, 1|g:b, 1|g:new, x|g:a, x|g:b, x|g:new].
    expected = np.array(
        [
            [1, 0, 0, 2, 0, 0],
            [0, 1, 0, 0, 4, 0],
            [0, 0, 0, 0, 0, 0],
        ]
    )

    np.testing.assert_array_equal(matrix.toarray(), expected)

    assert len(coords[names.entry_dim]) == matrix.nnz
    assert len(coords[names.indptr_dim]) == len(new_data) + 1

    assert len(plans) == 1
    plan = plans[0]

    assert isinstance(plan, SparseGroupSpecificFactorPlan)
    assert plan.parameter_label == "mu"
    assert plan.factor_name == "g"
    assert plan.terms == (intercept, slope)
    assert plan.groups_n == 2
    assert plan.groups_new == ("new",)

    np.testing.assert_array_equal(plan.groups_index, [0, 1, -1])
    np.testing.assert_array_equal(plan.predictors["1|g"], [1, 1, 1])
    np.testing.assert_array_equal(plan.predictors["x|g"], [2, 4, 6])

"""Unit tests for conditional-parameter graph state and metadata."""

from dataclasses import FrozenInstanceError, astuple
from types import SimpleNamespace

import numpy as np
import pytest
import pytensor.tensor as pt

from bambi.backend.pymc.parameters.conditional.state import (
    ConditionalInfo,
    DenseGroupSpecificFactorPlan,
    DenseGroupSpecificParameterGraph,
    DenseGroupSpecificTermGraph,
    GroupSpecificGraphState,
    SparseGroupSpecificFactorPlan,
    SparseGroupSpecificParameterGraph,
    make_sparse_matrix_data,
)


def test_sparse_matrix_names_are_deterministic_and_parameter_specific():
    """CSR buffers for separate parameters never share a name or dimension."""
    first = make_sparse_matrix_data("mu")
    again = make_sparse_matrix_data("mu")
    second = make_sparse_matrix_data("sigma")

    assert first == again
    assert set(astuple(first)).isdisjoint(set(astuple(second)))
    assert first.data_name == "mu__group_specific_data"
    assert first.indices_name == "mu__group_specific_indices"
    assert first.indptr_name == "mu__group_specific_indptr"
    assert first.ncols_name == "mu__group_specific_ncols"
    assert first.entry_dim == "mu__group_specific_entry"
    assert first.indptr_dim == "mu__group_specific_indptr_dim"


def test_conditional_info_flattens_terms_in_factor_order():
    """Term order follows factors and then the terms within each factor."""
    terms = [SimpleNamespace(label=label) for label in ("a", "b", "c")]
    factors = [SimpleNamespace(terms=tuple(terms[:2])), SimpleNamespace(terms=(terms[2],))]
    info = ConditionalInfo(
        parameter=SimpleNamespace(label="mu"),
        common_terms=(),
        offset_terms=(),
        hsgp_terms=(),
        smooth_terms=(),
        group_specific_factors=tuple(factors),
    )
    assert info.label == "mu"
    assert info.group_specific_terms == tuple(terms)


def test_conditional_info_has_no_group_terms_without_factors():
    """An ungrouped conditional parameter exposes an empty tuple of group terms."""
    info = ConditionalInfo(
        parameter=SimpleNamespace(label="mu"),
        common_terms=(),
        offset_terms=(),
        hsgp_terms=(),
        smooth_terms=(),
        group_specific_factors=(),
    )
    assert info.group_specific_terms == ()
    with pytest.raises(FrozenInstanceError):
        info.common_terms = (1,)


def test_dense_group_specific_graph_clone_replaces_all_symbolic_nodes():
    """Dense graph clones replace contributions and lookups without altering the original."""
    contribution = pt.vector("contribution")
    lookup_a = pt.vector("lookup_a")
    lookup_b = pt.vector("lookup_b")
    clone_contribution = pt.vector("clone_contribution")
    clone_a = pt.vector("clone_a")
    clone_b = pt.vector("clone_b")
    original = DenseGroupSpecificParameterGraph(
        contribution,
        ("__obs__",),
        {"a": DenseGroupSpecificTermGraph(lookup_a), "b": DenseGroupSpecificTermGraph(lookup_b)},
    )
    cloned = original.clone(
        {contribution: clone_contribution, lookup_a: clone_a, lookup_b: clone_b}
    )

    assert cloned is not original
    assert cloned.contribution is clone_contribution
    assert cloned.contribution_dims == ("__obs__",)
    assert cloned.terms["a"].lookup is clone_a
    assert cloned.terms["b"].lookup is clone_b
    assert original.terms["a"].lookup is lookup_a
    assert cloned.terms is not original.terms


def test_sparse_group_specific_graph_clone_replaces_matrix_and_contribution():
    """Sparse graph clones preserve term labels and swap both symbolic dependencies."""
    contribution = pt.vector("contribution")
    matrix = pt.matrix("matrix")
    new_contribution = pt.vector("new_contribution")
    new_matrix = pt.matrix("new_matrix")
    graph = SparseGroupSpecificParameterGraph(contribution, ("__obs__",), ("x|g",), matrix)
    cloned = graph.clone({contribution: new_contribution, matrix: new_matrix})

    assert cloned.contribution is new_contribution
    assert cloned.matrix is new_matrix
    assert cloned.term_labels == ("x|g",)
    assert graph.matrix is matrix


def test_graph_state_clone_preserves_parameter_keys_and_is_independent():
    """Cloning a graph state creates an independent mapping with replaced variables."""
    old = pt.vector("old")
    new = pt.vector("new")
    matrix_old = pt.matrix("matrix_old")
    matrix_new = pt.matrix("matrix_new")
    state = GroupSpecificGraphState(
        {"mu": SparseGroupSpecificParameterGraph(old, ("__obs__",), ("x|g",), matrix_old)}
    )
    cloned = state.clone({old: new, matrix_old: matrix_new})

    assert cloned.parameters["mu"].contribution is new
    assert cloned.parameters["mu"].matrix is matrix_new
    assert state.parameters["mu"].contribution is old
    cloned.parameters.clear()
    assert list(state.parameters) == ["mu"]


def test_graph_state_default_mapping_is_not_shared():
    """Two newly created states must not share a mutable parameters dictionary."""
    first = GroupSpecificGraphState()
    second = GroupSpecificGraphState()
    first.parameters["mu"] = object()
    assert second.parameters == {}


def test_sparse_factor_plan_retains_dense_metadata_and_predictors():
    """Sparse prediction plans carry all group metadata plus per-term predictor arrays."""
    indices = np.array([0, -1, 1])
    predictors = {"x|g": np.array([1.0, 2.0, 3.0])}
    plan = SparseGroupSpecificFactorPlan("mu", "g", 1, (), indices, ("new",), 2, predictors)
    assert isinstance(plan, DenseGroupSpecificFactorPlan)
    assert plan.groups_index is indices
    assert plan.groups_new == ("new",)
    assert plan.predictors is predictors
    with pytest.raises(FrozenInstanceError):
        plan.groups_n = 3

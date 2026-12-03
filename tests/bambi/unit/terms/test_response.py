import textwrap

import pytest
import numpy as np
import pandas as pd

from bambi.terms import ResponseTerm
from bambi.transformations import transformations_namespace
from formulae import design_matrices


def test_categorical_response():
    data = pd.DataFrame({"y": pd.Categorical(["a", "b", "c", "a"])})
    design = design_matrices("y ~ 1", data)
    term = ResponseTerm(design.response)

    assert term.name == term.full_name == term.label == "y"
    assert term.prior is None
    assert term.alias is None
    assert term.categorical
    assert term.levels == ["a", "b", "c"]
    assert term.reference == "a"
    assert term.shape == (4, 3)
    assert term.ndim == 2
    np.testing.assert_array_equal(term.data, [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]])

    expected = textwrap.dedent("""
    ResponseTerm(
        name: y,
        prior: None,
        shape: (4, 3),
        categorical: True,
        levels: ['a', 'b', 'c'],
        reference: a
    )
    """).strip("\n")
    assert str(term) == expected
    assert repr(term) == "ResponseTerm(response=<ResponseMatrix 'y'>)"


@pytest.fixture
def response_data():
    return pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0],
            "status": ["none", "right", "left"],
            "weights": [1.0, 2.0, 0.5],
            "y1": [1, 2, 1],
            "y2": [3, 2, 3],
            "n": [4, 4, 4],
            "event": ["event", "right", "event"],
            "cause": ["cause_b", "none", "cause_a"],
        }
    )


def test_numeric_response(response_data):
    design = design_matrices("y ~ 1", response_data, extra_namespace=transformations_namespace)
    term = ResponseTerm(design.response)

    assert term.term is design.response.term.term
    assert term.name == term.label == "y"
    assert term.full_name == "y"
    assert term.prior is None
    assert not term.categorical
    assert term.reference is None
    assert term.shape == (3,)
    assert term.ndim == 1
    assert not term.is_censored
    assert not term.is_competing_risks
    assert not term.is_constrained
    assert not term.is_truncated
    assert not term.is_weighted
    assert not term.is_counts
    assert not term.is_binomial
    np.testing.assert_array_equal(term.data, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(term.eval_new_data(response_data.iloc[[0, 2]]), [1.0, 3.0])
    assert repr(term) == "ResponseTerm(response=<ResponseMatrix 'y'>)"
    assert str(term) == textwrap.dedent("""
    ResponseTerm(
        name: y,
        prior: None,
        shape: (3,),
        categorical: False
    )
    """).strip("\n")

    term.alias = "outcome"
    assert term.alias == term.label == "outcome"
    assert term.name == "y"
    assert "name: y (alias: outcome)," in str(term)
    assert repr(term) == "ResponseTerm(response=<ResponseMatrix 'y'>)"


def test_censored_response(response_data):
    design = design_matrices(
        "censored(y, status) ~ 1", response_data, extra_namespace=transformations_namespace
    )
    term = ResponseTerm(design.response)

    assert term.term is design.response.term.term
    assert term.name == term.label == "y"
    assert term.full_name == "censored(y, status)"
    assert term.prior is None
    assert not term.categorical
    assert term.reference is None
    assert term.shape == (3, 2)
    assert term.ndim == 2
    assert term.is_censored
    assert not term.is_competing_risks
    assert not term.is_constrained
    assert not term.is_truncated
    assert not term.is_weighted
    assert not term.is_counts
    assert not term.is_binomial
    np.testing.assert_array_equal(term.data, [[1, 0], [2, 1], [3, -1]])
    np.testing.assert_array_equal(term.eval_new_data(response_data.iloc[[0, 2]]), [[1, 0], [3, -1]])
    assert repr(term) == "ResponseTerm(response=<ResponseMatrix 'censored(y, status)'>)"
    assert str(term) == textwrap.dedent("""
    ResponseTerm(
        name: y,
        prior: None,
        shape: (3, 2),
        categorical: False
    )
    """).strip("\n")


def test_truncated_response(response_data):
    design = design_matrices(
        "truncated(y, 0, 4) ~ 1", response_data, extra_namespace=transformations_namespace
    )
    term = ResponseTerm(design.response)

    assert term.term is design.response.term.term
    assert term.name == term.label == "y"
    assert term.full_name == "truncated(y, 0, 4)"
    assert term.prior is None
    assert not term.categorical
    assert term.reference is None
    assert term.shape == (3, 3)
    assert term.ndim == 2
    assert not term.is_censored
    assert not term.is_competing_risks
    assert not term.is_constrained
    assert term.is_truncated
    assert not term.is_weighted
    assert not term.is_counts
    assert not term.is_binomial
    np.testing.assert_array_equal(term.data, [[1, 0, 4], [2, 0, 4], [3, 0, 4]])
    np.testing.assert_array_equal(
        term.eval_new_data(response_data.iloc[[0, 2]]), [[1, 0, 4], [3, 0, 4]]
    )
    assert repr(term) == "ResponseTerm(response=<ResponseMatrix 'truncated(y, 0, 4)'>)"
    assert str(term) == textwrap.dedent("""
    ResponseTerm(
        name: y,
        prior: None,
        shape: (3, 3),
        categorical: False
    )
    """).strip("\n")


def test_constrained_response(response_data):
    design = design_matrices(
        "constrained(y, 0, 4) ~ 1", response_data, extra_namespace=transformations_namespace
    )
    term = ResponseTerm(design.response)

    assert term.term is design.response.term.term
    assert term.name == term.label == "y"
    assert term.full_name == "constrained(y, 0, 4)"
    assert term.prior is None
    assert not term.categorical
    assert term.reference is None
    assert term.shape == (3, 3)
    assert term.ndim == 2
    assert not term.is_censored
    assert not term.is_competing_risks
    assert term.is_constrained
    assert not term.is_truncated
    assert not term.is_weighted
    assert not term.is_counts
    assert not term.is_binomial
    np.testing.assert_array_equal(term.data, [[1, 0, 4], [2, 0, 4], [3, 0, 4]])
    np.testing.assert_array_equal(
        term.eval_new_data(response_data.iloc[[0, 2]]), [[1, 0, 4], [3, 0, 4]]
    )
    assert repr(term) == "ResponseTerm(response=<ResponseMatrix 'constrained(y, 0, 4)'>)"
    assert str(term) == textwrap.dedent("""
    ResponseTerm(
        name: y,
        prior: None,
        shape: (3, 3),
        categorical: False
    )
    """).strip("\n")


def test_weighted_response(response_data):
    design = design_matrices(
        "weighted(y, weights) ~ 1", response_data, extra_namespace=transformations_namespace
    )
    term = ResponseTerm(design.response)

    assert term.term is design.response.term.term
    assert term.name == term.label == "y"
    assert term.full_name == "weighted(y, weights)"
    assert term.prior is None
    assert not term.categorical
    assert term.reference is None
    assert term.shape == (3, 2)
    assert term.ndim == 2
    assert not term.is_censored
    assert not term.is_competing_risks
    assert not term.is_constrained
    assert not term.is_truncated
    assert term.is_weighted
    assert not term.is_counts
    assert not term.is_binomial
    np.testing.assert_array_equal(term.data, [[1, 1], [2, 2], [3, 0.5]])
    np.testing.assert_array_equal(
        term.eval_new_data(response_data.iloc[[0, 2]]), [[1, 1], [3, 0.5]]
    )
    assert repr(term) == "ResponseTerm(response=<ResponseMatrix 'weighted(y, weights)'>)"
    assert str(term) == textwrap.dedent("""
    ResponseTerm(
        name: y,
        prior: None,
        shape: (3, 2),
        categorical: False
    )
    """).strip("\n")


def test_counts_response(response_data):
    design = design_matrices(
        "counts(y1, y2, n=n) ~ 1", response_data, extra_namespace=transformations_namespace
    )
    term = ResponseTerm(design.response)

    assert term.term is design.response.term.term
    assert term.name == term.label == "y1_y2"
    assert term.full_name == "counts(y1, y2, n=n)"
    assert term.prior is None
    assert not term.categorical
    assert term.reference is None
    assert term.shape == (3, 2)
    assert term.ndim == 2
    assert not term.is_censored
    assert not term.is_competing_risks
    assert not term.is_constrained
    assert not term.is_truncated
    assert not term.is_weighted
    assert term.is_counts
    assert not term.is_binomial
    np.testing.assert_array_equal(term.data, [[1, 3], [2, 2], [1, 3]])
    np.testing.assert_array_equal(term.eval_new_data(response_data.iloc[[0, 2]]), [[1, 3], [1, 3]])
    assert repr(term) == "ResponseTerm(response=<ResponseMatrix 'counts(y1, y2, n=n)'>)"
    assert str(term) == textwrap.dedent("""
    ResponseTerm(
        name: y1_y2,
        prior: None,
        shape: (3, 2),
        categorical: False
    )
    """).strip("\n")


def test_binomial_response(response_data):
    design = design_matrices(
        "prop(y1, n) ~ 1", response_data, extra_namespace=transformations_namespace
    )
    term = ResponseTerm(design.response)

    assert term.term is design.response.term.term
    assert term.name == term.label == "y1"
    assert term.full_name == "prop(y1, n)"
    assert term.prior is None
    assert not term.categorical
    assert term.reference is None
    assert term.shape == (3, 2)
    assert term.ndim == 2
    assert not term.is_censored
    assert not term.is_competing_risks
    assert not term.is_constrained
    assert not term.is_truncated
    assert not term.is_weighted
    assert not term.is_counts
    assert term.is_binomial
    np.testing.assert_array_equal(term.data, [[1, 4], [2, 4], [1, 4]])
    np.testing.assert_array_equal(term.eval_new_data(response_data.iloc[[0, 2]]), [[1, 4], [1, 4]])
    assert repr(term) == "ResponseTerm(response=<ResponseMatrix 'prop(y1, n)'>)"
    assert str(term) == textwrap.dedent("""
    ResponseTerm(
        name: y1,
        prior: None,
        shape: (3, 2),
        categorical: False
    )
    """).strip("\n")


def test_competing_risks_response(response_data):
    design = design_matrices(
        "risks(y, event, cause) ~ 1", response_data, extra_namespace=transformations_namespace
    )
    term = ResponseTerm(design.response)

    assert term.term is design.response.term.term
    assert term.name == term.label == "y"
    assert term.full_name == "risks(y, event, cause)"
    assert term.prior is None
    assert not term.categorical
    assert term.reference is None
    assert term.shape == (3, 3)
    assert term.ndim == 2
    assert not term.is_censored
    assert term.is_competing_risks
    assert not term.is_constrained
    assert not term.is_truncated
    assert not term.is_weighted
    assert not term.is_counts
    assert not term.is_binomial
    assert term.levels == ["cause_a", "cause_b"]
    np.testing.assert_array_equal(term.data, [[1, 0, 2], [2, 1, 0], [3, 0, 1]])
    np.testing.assert_array_equal(
        term.eval_new_data(response_data.iloc[[0, 2]]), [[1, 0, 2], [3, 0, 1]]
    )
    assert repr(term) == "ResponseTerm(response=<ResponseMatrix 'risks(y, event, cause)'>)"
    assert str(term) == textwrap.dedent("""
    ResponseTerm(
        name: y,
        prior: None,
        shape: (3, 3),
        categorical: False
    )
    """).strip("\n")

    with pytest.raises(ValueError, match="Unknown competing-risks cause"):
        term.eval_new_data(response_data.iloc[[0]].assign(cause="unknown"))

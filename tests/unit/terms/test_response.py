import textwrap

import numpy as np
import pandas as pd
import pytest

from formulae import design_matrices

from bambi.terms import ResponseTerm
from bambi.transformations import transformations_namespace


def test_categorical_response():
    """Test categorical response levels, encoding, and representations."""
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


def test_numeric_response(response_data):
    """Test numeric response metadata, prediction evaluation, and aliases."""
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
    """Test censored responses encode censoring indicators and observations."""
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
    """Test truncated responses retain lower and upper bounds."""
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
    """Test constrained responses retain observation bounds."""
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
    """Test weighted responses preserve observation weights."""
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


def test_concatenated_response(response_data):
    """Join all column names in the label of a concatenated response."""
    # Use three columns to check that the label includes every argument.
    formula = "c(y2, y1, y)"
    design = design_matrices(
        f"{formula} ~ 1", response_data, extra_namespace=transformations_namespace
    )

    term = ResponseTerm(design.response)

    assert term.name == term.label == "y2_y1_y"
    assert term.full_name == formula
    assert term.shape == (3, 3)


def test_counts_response(response_data):
    """Test multivariate count responses retain their component counts."""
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
    """Test binomial responses preserve successes and trial counts."""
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
    """Test competing-risk responses preserve event and cause information."""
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


@pytest.mark.parametrize(
    ("formula", "scalar_mapping", "variables"),
    [
        ("truncated(y, 0, 4)", {"lb": 0, "ub": 4}, {}),
        ("truncated(y, lb=-1.5)", {"lb": -1.5, "ub": None}, {}),
        ("truncated(y, lb=lower, ub=None)", {"ub": None}, {"lb": ("lower",)}),
        (
            "constrained(y, lb=np.min(lower), ub=np.max(upper))",
            {},
            {"lb": ("lower",), "ub": ("upper",)},
        ),
        ("weighted(y, 2.5)", {"weights": 2.5}, {}),
        ("weighted(y, 2 * weights + 1)", {}, {"weights": ("weights",)}),
        ("prop(successes, 10)", {"trials": 10}, {}),
        ("prop(successes, trials)", {}, {"trials": ("trials",)}),
        ("counts(y1, y2)", {"n": None}, {}),
        ("counts(y1, y2, n=trials)", {}, {"n": ("trials",)}),
        ("y", {}, {}),
        ("censored(y, status)", {}, {}),
    ],
)
def test_response_scalar_mapping_and_argument_variables(formula, scalar_mapping, variables):
    """Test response arguments distinguish scalars from data-dependent expressions."""
    data = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0],
            "lower": [0.0, 0.0, 1.0],
            "upper": [4.0, 5.0, 6.0],
            "weights": [1.0, 2.0, 3.0],
            "status": ["none", "right", "left"],
            "successes": [1, 2, 3],
            "trials": [4, 5, 6],
            "y1": [1, 2, 3],
            "y2": [3, 3, 3],
        }
    )
    namespace = transformations_namespace | {"np": np}
    term = ResponseTerm(design_matrices(f"{formula} ~ 1", data, extra_namespace=namespace).response)

    assert term.scalar_mapping == scalar_mapping
    assert term.argument_variables == variables


def test_response_arguments_distinguish_columns_from_environment(response_data):
    """Only data columns are required when an expression also uses the fitted environment."""
    design = design_matrices(
        "prop(y1 + 1, trials=n + extra) ~ 1", response_data, extra_namespace={"extra": 2}
    )
    term = ResponseTerm(design.response)

    assert term.component.argument_data_names("successes") == {"y1"}
    assert term.argument_variables == {"trials": ("n",)}


def test_response_argument_variables_include_both_truncation_bounds():
    data = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0],
            "lower": [0.0, 0.0, 0.0],
            "upper": [4.0, 4.0, 4.0],
        }
    )
    design = design_matrices(
        "truncated(y, lb=lower, ub=upper) ~ 1", data, extra_namespace=transformations_namespace
    )
    term = ResponseTerm(design.response)

    assert term.argument_variables == {"lb": ("lower",), "ub": ("upper",)}


def test_response_scalar_mapping_supports_explicit_omitted_bounds():
    """Test an omitted truncation bound is represented by None."""
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0]})
    design = design_matrices(
        "truncated(y, ub=4) ~ 1", data, extra_namespace=transformations_namespace
    )
    term = ResponseTerm(design.response)

    assert term.scalar_mapping == {"lb": None, "ub": 4}
    assert term.argument_variables == {}


def test_binomial_response_name_with_keyword_arguments(response_data):
    """Use the successes column as the response name regardless of argument order."""
    design = design_matrices("p(trials=n, successes=y1) ~ 1", response_data)

    term = ResponseTerm(design.response)

    assert term.name == "y1"

import textwrap

import numpy as np
import pandas as pd
import pytest

from formulae import design_matrices

from bambi.priors import Prior
from bambi.terms import GroupSpecificTerm


def test_categorical_term(group_data):
    """Test grouped categorical coefficients, indices, and representations."""
    design = design_matrices("(c | g)", group_data)
    term = GroupSpecificTerm(design.group.terms["c|g"], prior=None)

    assert term.term is design.group.terms["c|g"]
    assert term.name == term.label == "c|g"
    assert term.kind == term.expr_kind == "categoric"
    assert term.categorical
    assert not term.is_intercept
    assert term.expr_name == "c"
    assert term.factor_name == "g"
    assert term.expr.levels == ["b", "c"]
    assert term.levels == ["c[b]|g[a]", "c[c]|g[a]", "c[b]|g[b]", "c[c]|g[b]"]
    assert term.groups == ["a", "b"]
    assert term.shape == (12, 4)
    assert term.ndim == 2
    assert term.prior is None
    assert term.prefix is None
    assert term.alias is None
    assert term.noncentered
    np.testing.assert_array_equal(term.group_index, [0, 1] * 6)
    np.testing.assert_array_equal(
        term.predictor,
        [[0, 0]] * 4 + [[1, 0]] * 4 + [[0, 1]] * 4,
    )
    np.testing.assert_array_equal(
        term.data.toarray(),
        [[0, 0, 0, 0]] * 4 + [[1, 0, 0, 0], [0, 0, 1, 0]] * 2 + [[0, 1, 0, 0], [0, 0, 0, 1]] * 2,
    )
    assert term.dist_repr() == "c|g ~ None"
    assert repr(term) == textwrap.dedent("""
    GroupSpecificTerm(term=GroupSpecificTerm(
      expr= Term([Variable(c)]),
      factor= Term([Variable(g)])
    ), prior=None, prefix=None, noncentered=True)
    """).strip("\n")
    assert str(term) == textwrap.dedent("""
    GroupSpecificTerm(
        name: c|g,
        prior: None,
        shape: (12, 4),
        categorical: True,
        levels: ['c[b]|g[a]', 'c[c]|g[a]', 'c[b]|g[b]', 'c[c]|g[b]'],
        groups: ['a', 'b']
    )
    """).strip("\n")


def test_categorical_term_group_dimensions(data_diabetes):
    """Test grouped categorical design dimensions with and without an intercept."""
    n_observations = len(data_diabetes)
    n_groups = data_diabetes["BMI"].nunique()
    design = design_matrices("(C(age_grp) | BMI)", data_diabetes)
    term = GroupSpecificTerm(design.group.terms["C(age_grp)|BMI"], prior=None)

    assert term.expr.levels == ["1", "2"]
    assert term.shape == (n_observations, n_groups * 2)
    assert term.ndim == 2
    assert term.groups == sorted(data_diabetes["BMI"].unique().astype(str))

    design = design_matrices("(0 + C(age_grp) | BMI)", data_diabetes)
    term = GroupSpecificTerm(design.group.terms["C(age_grp)|BMI"], prior=None)
    assert term.expr.levels == ["0", "1", "2"]
    assert term.shape == (n_observations, n_groups * 3)


def test_numeric_term():
    """Test grouped numeric coefficients, indexing, and representations."""
    data = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "group": ["a", "b", "a", "b"]})
    design = design_matrices("(x | group)", data)
    term = GroupSpecificTerm(design.group.terms["x|group"], prior=None)

    assert term.term is design.group.terms["x|group"]
    assert term.name == term.label == "x|group"
    assert term.prior is None
    assert term.alias is None
    assert term.prefix is None
    assert term.noncentered
    assert term.expr_name == "x"
    assert term.factor_name == "group"
    assert term.expr_kind == "numeric"
    assert term.levels == ["x|group[a]", "x|group[b]"]
    assert term.ndim == 2
    np.testing.assert_array_equal(term.group_index, [0, 1, 0, 1])
    np.testing.assert_array_equal(term.grouper, [[1, 0], [0, 1], [1, 0], [0, 1]])
    assert term.dist_repr() == "x|group ~ None"
    assert repr(term) == textwrap.dedent("""
    GroupSpecificTerm(term=GroupSpecificTerm(
      expr= Term([Variable(x)]),
      factor= Term([Variable(group)])
    ), prior=None, prefix=None, noncentered=True)
    """).strip("\n")
    assert str(term) == textwrap.dedent("""
    GroupSpecificTerm(
        name: x|group,
        prior: None,
        shape: (4, 2),
        categorical: False,
        groups: ['a', 'b']
    )
    """).strip("\n")
    assert term.kind == "numeric"
    assert not term.categorical
    assert not term.is_intercept
    assert term.groups == ["a", "b"]
    assert term.shape == (4, 2)
    np.testing.assert_array_equal(term.predictor, data["x"])
    np.testing.assert_array_equal(term.data.toarray(), [[1, 0], [0, 2], [3, 0], [0, 4]])


def test_dist_repr_array_prior():
    """Test grouped-term representations with array-valued priors."""
    data = pd.DataFrame({"group": ["a", "b", "a", "b"]})
    design = design_matrices("(1 | group)", data)
    prior = Prior("Normal", mu=0, sigma=Prior("HalfNormal", sigma=1))
    term = GroupSpecificTerm(design.group.terms["1|group"], prior, prefix="sigma")

    assert term.dist_repr() == "sigma_1|group ~ Normal(mu: 0, sigma: HalfNormal(sigma: 1))"
    term.alias = "group_intercept"

    assert term.kind == "intercept"
    assert term.is_intercept
    assert not term.categorical
    assert term.groups == ["a", "b"]
    assert term.dist_repr() == "group_intercept ~ Normal(mu: 0, sigma: HalfNormal(sigma: 1))"

    term.prior = Prior("Normal", mu=0, sigma=Prior("HalfNormal", sigma=np.ones(100)))
    result = term.dist_repr(width=70)
    expected = textwrap.dedent("""
    group_intercept ~ Normal(
        mu: 0,
        sigma: HalfNormal(
            sigma: [1, 1, 1, 1, ...] (100 values)
        )
    )
    """).strip("\n")
    assert result == expected
    assert max(map(len, result.splitlines())) <= 70


def test_intercept_term():
    """Test group-specific intercept metadata and design values."""
    data = pd.DataFrame({"group": ["a", "b", "a", "b"]})
    design = design_matrices("(1 | group)", data)
    term = GroupSpecificTerm(design.group.terms["1|group"], prior=None, noncentered=False)
    term.alias = "group_intercept"

    assert term.term is design.group.terms["1|group"]
    assert term.name == "1|group"
    assert term.alias == term.label == "group_intercept"
    assert term.prior is None
    assert term.prefix is None
    assert not term.noncentered
    assert term.kind == term.expr_kind == "intercept"
    assert term.is_intercept
    assert not term.categorical
    assert term.groups == ["a", "b"]
    assert term.levels == ["1|group[a]", "1|group[b]"]
    assert term.expr_name == "Intercept"
    assert term.factor_name == "group"
    assert term.expr is design.group.terms["1|group"].expr
    assert term.factor is design.group.terms["1|group"].factor
    assert term.shape == (4, 2)
    assert term.ndim == 2
    np.testing.assert_array_equal(term.group_index, [0, 1, 0, 1])
    np.testing.assert_array_equal(term.grouper, [[1, 0], [0, 1], [1, 0], [0, 1]])
    np.testing.assert_array_equal(term.predictor, [1, 1, 1, 1])
    np.testing.assert_array_equal(term.data.toarray(), [[1, 0], [0, 1], [1, 0], [0, 1]])
    assert term.dist_repr() == "group_intercept ~ None"

    expected = textwrap.dedent("""
    GroupSpecificTerm(
        name: 1|group (alias: group_intercept),
        prior: None,
        shape: (4, 2),
        categorical: False,
        groups: ['a', 'b']
    )
    """).strip("\n")
    assert str(term) == expected
    expected = textwrap.dedent("""
    GroupSpecificTerm(term=GroupSpecificTerm(
      expr= Intercept(),
      factor= Term([Variable(group)])
    ), prior=None, prefix=None, noncentered=False)
    """).strip("\n")
    assert repr(term) == expected


def test_numeric_numeric(group_data):
    """Test group-specific interactions of numeric predictors."""
    design = design_matrices("(x:z | g)", group_data)
    term = GroupSpecificTerm(design.group.terms["x:z|g"], prior=None)

    assert term.term is design.group.terms["x:z|g"]
    assert term.name == term.label == "x:z|g"
    assert term.kind == term.expr_kind == "interaction"
    assert not term.categorical
    assert not term.is_intercept
    assert term.expr_name == "x:z"
    assert term.factor_name == "g"
    assert term.levels == ["x:z|g[a]", "x:z|g[b]"]
    assert term.groups == ["a", "b"]
    assert term.shape == (12, 2)
    assert term.ndim == 2
    assert term.prior is None
    assert term.prefix is None
    assert term.alias is None
    assert term.noncentered
    np.testing.assert_array_equal(term.group_index, [0, 1] * 6)
    np.testing.assert_array_equal(
        term.predictor, [[2], [8], [3], [12], [30], [30], [21], [8], [36], [20], [55], [72]]
    )
    np.testing.assert_array_equal(
        term.data.toarray(),
        [
            [2, 0],
            [0, 8],
            [3, 0],
            [0, 12],
            [30, 0],
            [0, 30],
            [21, 0],
            [0, 8],
            [36, 0],
            [0, 20],
            [55, 0],
            [0, 72],
        ],
    )
    assert term.dist_repr() == "x:z|g ~ None"
    assert repr(term) == textwrap.dedent("""
    GroupSpecificTerm(term=GroupSpecificTerm(
      expr= Term([Variable(x), Variable(z)]),
      factor= Term([Variable(g)])
    ), prior=None, prefix=None, noncentered=True)
    """).strip("\n")
    assert str(term) == textwrap.dedent("""
    GroupSpecificTerm(
        name: x:z|g,
        prior: None,
        shape: (12, 2),
        categorical: False,
        groups: ['a', 'b']
    )
    """).strip("\n")


def test_numeric_categorical(group_data):
    """Test group-specific interactions of numeric and categorical predictors."""
    design = design_matrices("(x:c | g)", group_data)
    term = GroupSpecificTerm(design.group.terms["x:c|g"], prior=None)

    assert term.term is design.group.terms["x:c|g"]
    assert term.name == term.label == "x:c|g"
    assert term.kind == term.expr_kind == "interaction"
    assert term.categorical
    assert not term.is_intercept
    assert term.expr_name == "x:c"
    assert term.factor_name == "g"
    assert term.levels == ["x:c[b]|g[a]", "x:c[c]|g[a]", "x:c[b]|g[b]", "x:c[c]|g[b]"]
    assert term.groups == ["a", "b"]
    assert term.shape == (12, 4)
    assert term.ndim == 2
    assert term.prior is None
    assert term.prefix is None
    assert term.alias is None
    assert term.noncentered
    np.testing.assert_array_equal(term.group_index, [0, 1] * 6)
    np.testing.assert_array_equal(
        term.predictor,
        [[0, 0]] * 4 + [[5, 0], [6, 0], [7, 0], [8, 0], [0, 9], [0, 10], [0, 11], [0, 12]],
    )
    np.testing.assert_array_equal(
        term.data.toarray(),
        [[0, 0, 0, 0]] * 4
        + [
            [5, 0, 0, 0],
            [0, 0, 6, 0],
            [7, 0, 0, 0],
            [0, 0, 8, 0],
            [0, 9, 0, 0],
            [0, 0, 0, 10],
            [0, 11, 0, 0],
            [0, 0, 0, 12],
        ],
    )
    assert term.dist_repr() == "x:c|g ~ None"
    assert repr(term) == textwrap.dedent("""
    GroupSpecificTerm(term=GroupSpecificTerm(
      expr= Term([Variable(x), Variable(c)]),
      factor= Term([Variable(g)])
    ), prior=None, prefix=None, noncentered=True)
    """).strip("\n")
    assert str(term) == textwrap.dedent("""
    GroupSpecificTerm(
        name: x:c|g,
        prior: None,
        shape: (12, 4),
        categorical: True,
        levels: ['x:c[b]|g[a]', 'x:c[c]|g[a]', 'x:c[b]|g[b]', 'x:c[c]|g[b]'],
        groups: ['a', 'b']
    )
    """).strip("\n")


def test_categorical_categorical(group_data):
    """Test group-specific interactions of categorical predictors."""
    design = design_matrices("(c:d | g)", group_data)
    term = GroupSpecificTerm(design.group.terms["c:d|g"], prior=None)

    assert term.term is design.group.terms["c:d|g"]
    assert term.name == term.label == "c:d|g"
    assert term.kind == term.expr_kind == "interaction"
    assert term.categorical
    assert not term.is_intercept
    assert term.expr_name == "c:d"
    assert term.factor_name == "g"
    assert term.levels == ["c[b]:d[v]|g[a]", "c[c]:d[v]|g[a]", "c[b]:d[v]|g[b]", "c[c]:d[v]|g[b]"]
    assert term.groups == ["a", "b"]
    assert term.shape == (12, 4)
    assert term.ndim == 2
    assert term.prior is None
    assert term.prefix is None
    assert term.alias is None
    assert term.noncentered
    np.testing.assert_array_equal(term.group_index, [0, 1] * 6)
    np.testing.assert_array_equal(
        term.predictor,
        [[0, 0]] * 6 + [[1, 0]] * 2 + [[0, 0]] * 2 + [[0, 1]] * 2,
    )
    np.testing.assert_array_equal(
        term.data.toarray(),
        [[0, 0, 0, 0]] * 6
        + [[1, 0, 0, 0], [0, 0, 1, 0]]
        + [[0, 0, 0, 0]] * 2
        + [[0, 1, 0, 0], [0, 0, 0, 1]],
    )
    assert np.any(term.data.toarray() != 0, axis=0).all()
    assert term.dist_repr() == "c:d|g ~ None"
    assert repr(term) == textwrap.dedent("""
    GroupSpecificTerm(term=GroupSpecificTerm(
      expr= Term([Variable(c), Variable(d)]),
      factor= Term([Variable(g)])
    ), prior=None, prefix=None, noncentered=True)
    """).strip("\n")
    assert str(term) == textwrap.dedent("""
    GroupSpecificTerm(
        name: c:d|g,
        prior: None,
        shape: (12, 4),
        categorical: True,
        levels: ['c[b]:d[v]|g[a]', 'c[c]:d[v]|g[a]', 'c[b]:d[v]|g[b]', 'c[c]:d[v]|g[b]'],
        groups: ['a', 'b']
    )
    """).strip("\n")


def test_prior_requires_hyperprior(group_data):
    """Test group-specific random priors require a hyperprior."""
    design = design_matrices("(1 | g)", group_data)
    with pytest.raises(ValueError, match="must have hyperpriors"):
        GroupSpecificTerm(design.group.terms["1|g"], Prior("Normal", mu=0, sigma=1))

    prior = Prior("Normal", mu=0, sigma=Prior("HalfNormal", sigma=1))
    term = GroupSpecificTerm(design.group.terms["1|g"], prior)
    assert term.prior is prior
    assert term.hyperprior_alias == {}
    term.hyperprior_alias = {"sigma": "group_scale"}
    term.hyperprior_alias = {"mu": "group_mean"}
    assert term.hyperprior_alias == {"sigma": "group_scale", "mu": "group_mean"}


def test_group_specific_term_noncentered_override(group_data):
    """Test a group-specific term retains an explicit centered parameterization."""
    design = design_matrices("(1 | g)", group_data)
    term = GroupSpecificTerm(design.group.terms["1|g"], prior=None, noncentered=False)

    assert term.noncentered is False
    assert "noncentered=False" in repr(term)


@pytest.mark.parametrize(
    "aliases",
    [{1: "scale"}, {"sigma": 1}],
)
def test_group_specific_term_rejects_invalid_hyperprior_aliases(group_data, aliases):
    """Test hyperprior alias mappings require string keys and values."""
    design = design_matrices("(1 | g)", group_data)
    term = GroupSpecificTerm(design.group.terms["1|g"], prior=None)

    with pytest.raises(AssertionError):
        term.hyperprior_alias = aliases
    assert term.hyperprior_alias == {}


def test_group_specific_term_rejects_prior_without_hyperprior_on_update(group_data):
    """Test assigning a nonhierarchical prior after initialization is rejected."""
    design = design_matrices("(1 | g)", group_data)
    term = GroupSpecificTerm(design.group.terms["1|g"], prior=None)

    with pytest.raises(ValueError, match="must have hyperpriors"):
        term.prior = Prior("Normal", mu=0, sigma=1)
    assert term.prior is None

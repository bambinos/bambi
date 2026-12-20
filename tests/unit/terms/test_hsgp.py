import textwrap

import numpy as np
import pandas as pd
import pytest
from formulae import design_matrices

from bambi.priors import Prior
from bambi.terms import HSGPTerm
from bambi.transformations import HSGP


def test_univariate_term():
    """Test univariate HSGP term attributes and prior representations."""
    data = pd.DataFrame({"x": np.linspace(0, 1, 10)})
    design = design_matrices("hsgp(x, m=5, c=1.5)", data, extra_namespace={"hsgp": HSGP})
    term = HSGPTerm(
        design.common.terms["hsgp(x, m=5, c=1.5)"],
        {"sigma": Prior("HalfNormal", sigma=1), "ell": 2},
        prefix="sigma",
    )

    assert term.term is design.common.terms["hsgp(x, m=5, c=1.5)"]
    assert term.name == term.label == "sigma_hsgp(x, m=5, c=1.5)"
    assert term.prefix == "sigma"
    assert term.alias is None
    assert term.shape == (10, 1)
    assert term.ndim == 2
    assert not term.categorical
    assert term.levels is None
    assert term.variables_n == term.groups_n == 1
    assert term.by is None
    assert term.by_levels is None
    assert term.cov == "ExpQuad"
    assert term.share_cov
    assert term.iso
    assert not term.centered
    assert not term.drop_first
    assert not term.automatic_priors
    assert not term.scale_predictors
    assert term.hsgp is None
    np.testing.assert_array_equal(term.m, [5])
    np.testing.assert_allclose(term.c, [[1.5]])
    np.testing.assert_allclose(term.L, [[0.75]])
    np.testing.assert_allclose(term.mean, [0.5])
    np.testing.assert_allclose(term.data, data[["x"]])
    np.testing.assert_allclose(term.data_centered, data[["x"]] - 0.5)
    assert term.maximum_distance == 1

    expected = textwrap.dedent("""
    sigma_hsgp(x, m=5, c=1.5)
        cov: ExpQuad
        sigma ~ HalfNormal(sigma: 1)
        ell ~ 2
    """).strip("\n")
    assert term.dist_repr() == expected
    assert repr(term) == (
        f"HSGPTerm(term={term.term!r}, "
        "prior={'sigma': Prior('HalfNormal', sigma=1.0), 'ell': 2}, prefix='sigma')"
    )

    term.prior = {"sigma": Prior("HalfNormal", sigma=np.ones(100)), "ell": 2}
    result = term.dist_repr(width=70)
    expected = textwrap.dedent("""
    sigma_hsgp(x, m=5, c=1.5)
        cov: ExpQuad
        sigma ~ HalfNormal(
            sigma: [1, 1, 1, 1, 1, 1, 1, 1, 1, ...] (100 values)
        )
        ell ~ 2
    """).strip("\n")
    assert result == expected

    expected = textwrap.dedent("""
    HSGPTerm(
        name: sigma_hsgp(x, m=5, c=1.5),
        prior: {
            'sigma': HalfNormal(
                sigma: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, ...] (100 values)
            ),
            'ell': 2
        },
        shape: (10, 1),
        categorical: False
    )
    """).strip("\n")
    assert str(term) == expected
    assert max(map(len, result.splitlines())) <= 70
    assert max(map(len, str(term).splitlines())) <= 96


def test_m_good_shape(hsgp_data):
    """Test valid basis-size specifications for HSGP terms."""
    m = 10
    design = design_matrices(
        "y ~ 0 + hsgp(x2, c=2, m=m)", hsgp_data, extra_namespace={"hsgp": HSGP}
    )
    term = HSGPTerm(design.common.terms["hsgp(x2, c=2, m=m)"], prior=None)
    assert (term.m == np.array([m])).all()

    m = 10
    design = design_matrices(
        "y ~ 0 + hsgp(x2, by=fac, c=2, m=m)", hsgp_data, extra_namespace={"hsgp": HSGP}
    )
    term = HSGPTerm(design.common.terms["hsgp(x2, by=fac, c=2, m=m)"], prior=None)
    assert (term.m == np.array([m])).all()

    m = [20, 10]
    design = design_matrices(
        "outcome ~ 0 + hsgp(x, y, c=2, m=m)", hsgp_data, extra_namespace={"hsgp": HSGP}
    )
    term = HSGPTerm(design.common.terms["hsgp(x, y, c=2, m=m)"], prior=None)
    assert (np.array(m) == term.m).all()

    m = [20, 10]
    design = design_matrices(
        "outcome ~ 0 + hsgp(x, y, by=group, c=2, m=m)", hsgp_data, extra_namespace={"hsgp": HSGP}
    )
    term = HSGPTerm(design.common.terms["hsgp(x, y, by=group, c=2, m=m)"], prior=None)
    assert (np.array(m) == term.m).all()


@pytest.mark.parametrize(
    ("term_name", "groups_n"),
    [
        ("hsgp(x, y, c=1.5, m=10)", 1),
        ("hsgp(x, y, by=group, c=1.5, m=10)", 3),
    ],
)
def test_scalar_parameters_are_recycled_in_2d_hsgp(hsgp_data, term_name, groups_n):
    """Test scalar HSGP parameters broadcast across input dimensions."""
    design = design_matrices(
        f"outcome ~ 0 + {term_name}", hsgp_data, extra_namespace={"hsgp": HSGP}
    )

    term = HSGPTerm(design.common.terms[term_name], prior=None)
    np.testing.assert_array_equal(term.m, [10, 10])
    np.testing.assert_allclose(term.c, np.full((groups_n, 2), 1.5))


def test_c_good_shape(hsgp_data):
    """Test valid HSGP boundary-factor shapes."""
    c = [[2], [1.5], [1.4]]  # (groups_n, variables_n)
    design = design_matrices(
        "y ~ 0 + hsgp(x2, by=fac, c=c, m=10)", hsgp_data, extra_namespace={"hsgp": HSGP}
    )
    term = HSGPTerm(design.common.terms["hsgp(x2, by=fac, c=c, m=10)"], prior=None)
    assert (term.c == np.array(c)).all()

    c = [2, 1.5]  # (variables_n, )
    design = design_matrices(
        "outcome ~ 0 + hsgp(x, y, by=group, c=c, m=10)", hsgp_data, extra_namespace={"hsgp": HSGP}
    )
    term = HSGPTerm(design.common.terms["hsgp(x, y, by=group, c=c, m=10)"], prior=None)
    assert term.c.shape == (3, 2)
    assert (term.c == np.tile(np.array(c), (3, 1))).all()

    c = [[2, 1.5], [1.8, 1.4], [1.6, 1.3]]  # (groups_n, variables_n)
    design = design_matrices(
        "outcome ~ 0 + hsgp(x, y, by=group, c=c, m=10)", hsgp_data, extra_namespace={"hsgp": HSGP}
    )
    term = HSGPTerm(design.common.terms["hsgp(x, y, by=group, c=c, m=10)"], prior=None)
    assert term.c.shape == (3, 2)
    assert (term.c == np.array(c)).all()


def test_L_good_shape(hsgp_data):
    """Test valid HSGP boundary-length shapes."""
    L = [[10], [12], [15]]  # (groups_n, variables_n)
    design = design_matrices(
        "y ~ 0 + hsgp(x2, by=fac, L=L, m=10)", hsgp_data, extra_namespace={"hsgp": HSGP}
    )
    term = HSGPTerm(design.common.terms["hsgp(x2, by=fac, L=L, m=10)"], prior=None)
    assert (term.L == np.array(L)).all()

    L = [10, 12]  # (variables_n, )
    design = design_matrices(
        "outcome ~ 0 + hsgp(x, y, by=group, L=L, m=10)", hsgp_data, extra_namespace={"hsgp": HSGP}
    )
    term = HSGPTerm(design.common.terms["hsgp(x, y, by=group, L=L, m=10)"], prior=None)
    assert term.L.shape == (3, 2)
    assert (term.L == np.tile(np.array(L), (3, 1))).all()

    L = [[10, 12], [15, 13], [16, 14]]  # (groups_n, variables_n)
    design = design_matrices(
        "outcome ~ 0 + hsgp(x, y, by=group, L=L, m=10)", hsgp_data, extra_namespace={"hsgp": HSGP}
    )
    term = HSGPTerm(design.common.terms["hsgp(x, y, by=group, L=L, m=10)"], prior=None)
    assert term.L.shape == (3, 2)
    assert (term.L == np.array(L)).all()


def test_bad_prior(hsgp_data):
    """Test HSGP terms reject invalid prior specifications."""
    match = "The priors for an HSGP term must be passed within a dictionary"
    priors = {"hsgp(x, m=10, c=2)": Prior("Exponential", lam=1)}
    design = design_matrices("hsgp(x, m=10, c=2)", hsgp_data, extra_namespace={"hsgp": HSGP})
    with pytest.raises(ValueError, match=match):
        HSGPTerm(design.common.terms["hsgp(x, m=10, c=2)"], priors["hsgp(x, m=10, c=2)"])


def test_multivariate_term(hsgp_data):
    """Test multivariate HSGP term attributes and dimensions."""
    name = "hsgp(x, y, m=5, c=1.5)"
    design = design_matrices(name, hsgp_data, extra_namespace={"hsgp": HSGP})
    term = HSGPTerm(design.common.terms[name], {"sigma": 1, "ell": 2})

    assert term.term is design.common.terms[name]
    assert term.name == term.label == name
    assert term.variables_n == 2
    assert term.groups_n == 1
    assert term.by is None
    assert term.by_levels is None
    assert term.shape == (12, 2)
    assert term.ndim == 2
    assert not term.categorical
    assert term.levels is None
    np.testing.assert_array_equal(term.m, [5, 5])
    np.testing.assert_allclose(term.c, [[1.5, 1.5]])
    np.testing.assert_allclose(term.mean, [5.5, 2.5])
    np.testing.assert_allclose(term.L, [[8.25, 2.25]])
    np.testing.assert_array_equal(term.data, hsgp_data[["x", "y"]])
    np.testing.assert_allclose(term.data_centered, hsgp_data[["x", "y"]] - [5.5, 2.5])
    assert term.dist_repr() == textwrap.dedent("""
    hsgp(x, y, m=5, c=1.5)
        cov: ExpQuad
        sigma ~ 1
        ell ~ 2
    """).strip("\n")
    assert repr(term) == (
        "HSGPTerm(term=Term([Call(hsgp(x, y, m=5, c=1.5))]), "
        "prior={'sigma': 1, 'ell': 2}, prefix=None)"
    )
    assert str(term) == textwrap.dedent("""
    HSGPTerm(
        name: hsgp(x, y, m=5, c=1.5),
        prior: {'sigma': 1, 'ell': 2},
        shape: (12, 2),
        categorical: False
    )
    """).strip("\n")


def test_grouped_term(hsgp_data):
    """Test grouped HSGP terms preserve group-specific configuration."""
    name = "hsgp(x, y, by=group, m=5, c=1.5, share_cov=False, iso=False)"
    design = design_matrices(name, hsgp_data, extra_namespace={"hsgp": HSGP})
    term = HSGPTerm(design.common.terms[name], {"sigma": 1, "ell": 2})

    assert term.name == term.label == name
    assert term.variables_n == 2
    assert term.groups_n == 3
    assert list(term.by_levels) == ["a", "b", "c"]
    assert not term.share_cov
    assert not term.iso
    assert term.shape == (12, 2)
    assert not term.categorical
    assert term.levels is None
    np.testing.assert_array_equal(term.m, [5, 5])
    np.testing.assert_array_equal(term.by, [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    np.testing.assert_allclose(term.c, np.full((3, 2), 1.5))
    np.testing.assert_allclose(term.mean, [[1.5, 2.5], [5.5, 2.5], [9.5, 2.5]])
    np.testing.assert_allclose(term.L, np.full((3, 2), 2.25))
    np.testing.assert_array_equal(term.data, hsgp_data[["x", "y"]])
    np.testing.assert_allclose(
        term.data_centered,
        np.tile([[-1.5, -1.5], [-0.5, 0.5], [0.5, -0.5], [1.5, 1.5]], (3, 1)),
    )
    assert term.dist_repr() == textwrap.dedent("""
    hsgp(x, y, by=group, m=5, c=1.5, share_cov=False, iso=False)
        cov: ExpQuad
        sigma ~ 1
        ell ~ 2
    """).strip("\n")
    assert repr(term) == (
        "HSGPTerm(term=Term([Call(hsgp(x, y, by=group, m=5, c=1.5, share_cov=False, iso=False))]), "
        "prior={'sigma': 1, 'ell': 2}, prefix=None)"
    )
    assert str(term) == textwrap.dedent("""
    HSGPTerm(
        name: hsgp(x, y, by=group, m=5, c=1.5, share_cov=False, iso=False),
        prior: {'sigma': 1, 'ell': 2},
        shape: (12, 2),
        categorical: False
    )
    """).strip("\n")


def test_automatic_prior_scaling(hsgp_data):
    """Test HSGP predictor scaling follows automatic-prior settings."""
    name = "hsgp(x, m=5, c=1.5)"
    design = design_matrices(name, hsgp_data, extra_namespace={"hsgp": HSGP})
    term = HSGPTerm(design.common.terms[name], prior=None)

    assert term.prior is None
    assert term.automatic_priors
    assert term.scale is None
    assert term.scale_predictors

    name = "hsgp(x, m=5, c=1.5, scale=False)"
    design = design_matrices(name, hsgp_data, extra_namespace={"hsgp": HSGP})
    term = HSGPTerm(design.common.terms[name], prior=None)
    assert not term.scale_predictors


@pytest.mark.parametrize("value", [1, ["Normal"], "Normal"])
def test_hsgp_term_requires_prior_dictionary(hsgp_data, value):
    """Test HSGP priors must be specified using a dictionary."""
    name = "hsgp(x, m=5, c=1.5)"
    design = design_matrices(name, hsgp_data, extra_namespace={"hsgp": HSGP})

    with pytest.raises(ValueError, match="must be passed within a dictionary"):
        HSGPTerm(design.common.terms[name], prior=value)


@pytest.mark.parametrize("value", ["Normal", [1, 2]])
def test_hsgp_term_rejects_invalid_prior_values(hsgp_data, value):
    """Test covariance prior entries must be priors or numeric constants."""
    name = "hsgp(x, m=5, c=1.5)"
    design = design_matrices(name, hsgp_data, extra_namespace={"hsgp": HSGP})

    with pytest.raises(AssertionError, match="Prior must be one of"):
        HSGPTerm(design.common.terms[name], prior={"sigma": value})


@pytest.mark.parametrize(
    ("scale", "expected"),
    [(None, False), (True, True), (False, False)],
)
def test_hsgp_explicit_priors_control_predictor_scaling(hsgp_data, scale, expected):
    """Test an explicit scaling flag overrides the custom-prior default."""
    name = f"hsgp(x, m=5, c=1.5, scale={scale})"
    design = design_matrices(name, hsgp_data, extra_namespace={"hsgp": HSGP})
    term = HSGPTerm(design.common.terms[name], prior={"sigma": 1, "ell": 2})

    assert not term.automatic_priors
    assert term.scale_predictors is expected

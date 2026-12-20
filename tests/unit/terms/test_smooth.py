import textwrap

import numpy as np
import pytest

from formulae import design_matrices

from bambi.priors import Prior
from bambi.terms import SmoothTerm
from bambi.transformations import CCSpline, CRSpline, TPSpline


def test_cubic_regression_term(smooth_data):
    """Test centered cubic spline components, priors, and representations."""
    design = design_matrices("cr(x, df=6)", smooth_data, extra_namespace={"cr": CRSpline})
    term = SmoothTerm(
        design.common.terms["cr(x, df=6)"],
        {
            "curvature": Prior("Normal", mu=0, sigma=Prior("HalfNormal", sigma=1)),
            "linear": Prior("Normal", mu=0, sigma=2),
        },
        prefix="sigma",
    )

    assert term.term is design.common.terms["cr(x, df=6)"]
    assert term.name == term.label == "sigma_cr(x, df=6)"
    assert term.prefix == "sigma"
    assert term.alias is None
    assert term.kind == "numeric"
    assert not term.categorical
    assert term.levels is None
    assert term.shape == (40, 6)
    assert term.ndim == 2
    assert term.basis == "cr"
    assert term.by_name is None
    assert term.by_levels is None
    assert term.basis_dimension == 6
    assert term.null_space_dimension == 1
    assert term.unpenalized_prior_keys == ("linear",)
    assert term.prior_keys == ["linear", "curvature"]
    assert not term.has_intercept
    np.testing.assert_array_equal(term.data, design.common.design_matrix[:, 1:])

    expected = textwrap.dedent("""
    sigma_cr(x, df=6)
        linear ~ Normal(mu: 0, sigma: 2)
        curvature ~ Normal(mu: 0, sigma: HalfNormal(sigma: 1))
    """).strip("\n")
    assert term.dist_repr() == expected
    assert repr(term) == (
        f"SmoothTerm(term={term.term!r}, "
        "prior={'linear': Prior('Normal', mu=0.0, sigma=2.0), "
        "'curvature': Prior('Normal', mu=0.0, sigma=Prior('HalfNormal', sigma=1.0))}, "
        "prefix='sigma')"
    )

    term.prior = {
        "linear": Prior("Normal", mu=np.zeros(100), sigma=1),
        "curvature": Prior("Normal", mu=0, sigma=Prior("HalfNormal", sigma=np.ones((16, 3)))),
    }
    result = term.dist_repr(width=70)
    expected = textwrap.dedent("""
    sigma_cr(x, df=6)
        linear ~ Normal(
            mu: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...] (100 values),
            sigma: 1
        )
        curvature ~ Normal(
            mu: 0,
            sigma: HalfNormal(
                sigma: [[1, 1, 1], ...] (16 × 3)
            )
        )
    """).strip("\n")
    assert result == expected

    expected = textwrap.dedent("""
    SmoothTerm(
        name: sigma_cr(x, df=6),
        prior: {
            'linear': Normal(
                mu: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...] (100 values),
                sigma: 1
            ),
            'curvature': Normal(
                mu: 0,
                sigma: HalfNormal(
                    sigma: [[1, 1, 1], [1, 1, 1], [1, ...], ...] (16 × 3)
                )
            )
        },
        shape: (40, 6),
        categorical: False
    )
    """).strip("\n")
    assert str(term) == expected
    assert max(map(len, result.splitlines())) <= 70
    assert max(map(len, str(term).splitlines())) <= 96


def test_uncentered_cubic_regression_term(smooth_data):
    """Test uncentered cubic splines retain their constant component."""
    design = design_matrices(
        "0 + cr(x, df=6, center=False)", smooth_data, extra_namespace={"cr": CRSpline}
    )
    term = SmoothTerm(
        design.common.terms["cr(x, df=6, center=False)"],
        {
            "curvature": Prior("Normal", mu=0, sigma=Prior("HalfNormal", sigma=1)),
            "linear": Prior("Normal", mu=0, sigma=2),
            "constant": Prior("Normal", mu=0, sigma=3),
        },
    )

    expected = textwrap.dedent("""
    cr(x, df=6, center=False)
        constant ~ Normal(mu: 0, sigma: 3)
        linear ~ Normal(mu: 0, sigma: 2)
        curvature ~ Normal(mu: 0, sigma: HalfNormal(sigma: 1))
    """).strip("\n")
    assert term.dist_repr() == expected
    assert term.basis == "cr"
    assert term.null_space_dimension == 2
    assert term.unpenalized_prior_keys == ("constant", "linear")
    assert term.prior_keys == ["constant", "linear", "curvature"]
    assert term.has_intercept
    assert term.shape == (40, 6)
    assert list(term.prior) == ["constant", "linear", "curvature"]
    assert repr(term) == (
        "SmoothTerm(term=Term([Call(cr(x, df=6, center=False))]), "
        "prior={'constant': Prior('Normal', mu=0.0, sigma=3.0), "
        "'linear': Prior('Normal', mu=0.0, sigma=2.0), "
        "'curvature': Prior('Normal', mu=0.0, sigma=Prior('HalfNormal', sigma=1.0))}, "
        "prefix=None)"
    )
    assert str(term) == textwrap.dedent("""
    SmoothTerm(
        name: cr(x, df=6, center=False),
        prior: {
            'constant': Normal(mu: 0, sigma: 3),
            'linear': Normal(mu: 0, sigma: 2),
            'curvature': Normal(mu: 0, sigma: HalfNormal(sigma: 1))
        },
        shape: (40, 6),
        categorical: False
    )
    """).strip("\n")


def test_cyclic_cubic_term(smooth_data):
    """Test cyclic cubic spline components and prior structure."""
    design = design_matrices("cc(x, period=5, df=6)", smooth_data, extra_namespace={"cc": CCSpline})
    term = SmoothTerm(
        design.common.terms["cc(x, period=5, df=6)"],
        {"curvature": Prior("Normal", mu=0, sigma=Prior("HalfNormal", sigma=1))},
    )

    expected = textwrap.dedent("""
    cc(x, period=5, df=6)
        curvature ~ Normal(mu: 0, sigma: HalfNormal(sigma: 1))
    """).strip("\n")
    assert term.dist_repr() == expected
    assert term.basis == "cc"
    assert term.null_space_dimension == 0
    assert term.unpenalized_prior_keys == ()
    assert term.prior_keys == ["curvature"]
    assert not term.has_intercept
    assert term.shape == (40, 6)
    assert term.by_name is None
    assert term.by_levels is None
    assert repr(term) == (
        "SmoothTerm(term=Term([Call(cc(x, period=5, df=6))]), "
        "prior={'curvature': Prior('Normal', mu=0.0, sigma=Prior('HalfNormal', sigma=1.0))}, "
        "prefix=None)"
    )
    assert str(term) == textwrap.dedent("""
    SmoothTerm(
        name: cc(x, period=5, df=6),
        prior: {'curvature': Normal(mu: 0, sigma: HalfNormal(sigma: 1))},
        shape: (40, 6),
        categorical: False
    )
    """).strip("\n")


def test_thin_plate_term(smooth_data):
    """Test thin-plate spline components and prior structure."""
    design = design_matrices("tp(x, df=6)", smooth_data, extra_namespace={"tp": TPSpline})
    priors = {
        "linear": Prior("Normal", mu=0, sigma=1),
        "curvature": Prior("Normal", mu=0, sigma=Prior("HalfNormal", sigma=1)),
    }
    term = SmoothTerm(design.common.terms["tp(x, df=6)"], priors)

    assert term.name == term.label == "tp(x, df=6)"
    assert term.basis == "tp"
    assert term.kind == "numeric"
    assert not term.categorical
    assert term.levels is None
    assert term.shape == (40, 6)
    assert term.ndim == 2
    assert term.basis_dimension == 6
    assert term.null_space_dimension == 1
    assert term.unpenalized_prior_keys == ("linear",)
    assert term.prior_keys == ["linear", "curvature"]
    assert term.by_name is None
    assert term.by_levels is None
    assert not term.has_intercept
    assert list(term.prior) == ["linear", "curvature"]
    np.testing.assert_array_equal(term.data, design.common.design_matrix[:, 1:])
    assert term.dist_repr() == textwrap.dedent("""
    tp(x, df=6)
        linear ~ Normal(mu: 0, sigma: 1)
        curvature ~ Normal(mu: 0, sigma: HalfNormal(sigma: 1))
    """).strip("\n")
    assert repr(term) == (
        "SmoothTerm(term=Term([Call(tp(x, df=6))]), "
        "prior={'linear': Prior('Normal', mu=0.0, sigma=1.0), "
        "'curvature': Prior('Normal', mu=0.0, sigma=Prior('HalfNormal', sigma=1.0))}, "
        "prefix=None)"
    )
    assert str(term) == textwrap.dedent("""
    SmoothTerm(
        name: tp(x, df=6),
        prior: {
            'linear': Normal(mu: 0, sigma: 1),
            'curvature': Normal(mu: 0, sigma: HalfNormal(sigma: 1))
        },
        shape: (40, 6),
        categorical: False
    )
    """).strip("\n")


def test_grouped_smooth_term(grouped_smooth_data):
    """Test grouped smooth terms expose their group and basis metadata."""
    name = "cr(x, df=6, by=group, shared=True)"
    design = design_matrices(name, grouped_smooth_data, extra_namespace={"cr": CRSpline})
    term = SmoothTerm(
        design.common.terms[name],
        {
            "linear": Prior("Normal", mu=0, sigma=1),
            "curvature": Prior("Normal", mu=0, sigma=Prior("HalfNormal", sigma=1)),
        },
    )

    assert term.name == term.label == name
    assert term.basis == "cr"
    assert term.kind == "numeric"
    assert not term.categorical
    assert term.levels is None
    assert term.shape == (93, 18)
    assert term.ndim == 2
    assert term.basis_dimension == 6
    assert term.null_space_dimension == 1
    assert term.by_name == "group"
    assert list(term.by_levels) == ["c", "a", "b"]
    assert term.shared
    assert not term.has_intercept
    assert term.prior_keys == ["linear", "curvature"]
    np.testing.assert_array_equal(term.data, design.common.design_matrix[:, 1:])
    assert term.dist_repr() == textwrap.dedent("""
    cr(x, df=6, by=group, shared=True)
        linear ~ Normal(mu: 0, sigma: 1)
        curvature ~ Normal(mu: 0, sigma: HalfNormal(sigma: 1))
    """).strip("\n")
    assert repr(term) == (
        "SmoothTerm(term=Term([Call(cr(x, df=6, by=group, shared=True))]), "
        "prior={'linear': Prior('Normal', mu=0.0, sigma=1.0), "
        "'curvature': Prior('Normal', mu=0.0, sigma=Prior('HalfNormal', sigma=1.0))}, "
        "prefix=None)"
    )
    assert str(term) == textwrap.dedent("""
    SmoothTerm(
        name: cr(x, df=6, by=group, shared=True),
        prior: {
            'linear': Normal(mu: 0, sigma: 1),
            'curvature': Normal(mu: 0, sigma: HalfNormal(sigma: 1))
        },
        shape: (93, 18),
        categorical: False
    )
    """).strip("\n")


@pytest.mark.parametrize(
    "center, missing",
    [(True, "linear"), (True, "curvature"), (False, "constant"), (False, "linear")],
)
def test_incomplete_priors_rejected(smooth_data, center, missing):
    """Test smooth terms reject missing prior components."""
    name = f"cr(x, df=6, center={center})"
    priors = {
        "linear": Prior("Normal", mu=0, sigma=1),
        "curvature": Prior("Normal", mu=0, sigma=Prior("HalfNormal", sigma=1)),
    }
    if not center:
        priors["constant"] = Prior("Normal", mu=0, sigma=1)
    del priors[missing]

    with pytest.raises(ValueError, match="must specify exactly"):
        design = design_matrices(f"0 + {name}", smooth_data, extra_namespace={"cr": CRSpline})
        SmoothTerm(design.common.terms[name], priors)


@pytest.mark.parametrize("block", ["linear", "curvature"])
def test_normal_smooth_requires_mu_and_sigma(smooth_data, block):
    """Test Normal smooth priors require location and scale arguments."""
    name = "cr(x, df=6)"
    priors = {
        "linear": Prior("StudentT", nu=4, mu=0, sigma=1),
        "curvature": Prior("StudentT", nu=4, mu=0, sigma=1),
    }
    priors[block] = Prior("Normal", mu=0, tau=1)

    with pytest.raises(ValueError, match="require 'mu' and 'sigma'"):
        design = design_matrices(name, smooth_data, extra_namespace={"cr": CRSpline})
        SmoothTerm(design.common.terms[name], priors)


@pytest.mark.parametrize("value", [None, "Normal", {"mu": 0}, ["a", "b"]])
def test_non_numeric_smooth_constant_rejected(smooth_data, value):
    """Test smooth priors reject nonnumeric fixed component values."""
    name = "cr(x, df=6)"
    priors = {"linear": value, "curvature": Prior("Normal", mu=0, sigma=1)}

    with pytest.raises(ValueError, match="must be a Prior or a numeric constant"):
        design = design_matrices(name, smooth_data, extra_namespace={"cr": CRSpline})
        SmoothTerm(design.common.terms[name], priors)


def test_gaussian_curvature_random_mean_rejected(smooth_data):
    """Test Gaussian curvature priors reject random location parameters."""
    name = "cr(x, df=6)"
    priors = {
        "linear": Prior("Normal", mu=0, sigma=1),
        "curvature": Prior("Normal", mu=Prior("Normal", mu=0, sigma=1), sigma=1),
    }

    with pytest.raises(ValueError, match="mean of the curvature prior must be a numeric constant"):
        design = design_matrices(name, smooth_data, extra_namespace={"cr": CRSpline})
        SmoothTerm(design.common.terms[name], priors)


@pytest.mark.parametrize("distribution", ["Normal", "StudentT"])
@pytest.mark.parametrize("block", ["constant", "linear"])
@pytest.mark.parametrize("argument", ["mu", "sigma"])
def test_unpenalized_hyperpriors_rejected(smooth_data, distribution, block, argument):
    """Test unpenalized smooth components reject hierarchical priors."""
    name = "cr(x, df=6, center=False)"
    priors = {
        "constant": Prior("Normal", mu=0, sigma=1),
        "linear": Prior("Normal", mu=0, sigma=1),
        "curvature": Prior("Normal", mu=0, sigma=Prior("HalfNormal", sigma=1)),
    }
    kwargs = {"nu": 4} if distribution == "StudentT" else {}
    priors[block] = Prior(distribution, mu=0, sigma=1, **kwargs)
    priors[block].update(**{argument: Prior("HalfNormal", sigma=1)})

    with pytest.raises(ValueError, match=f"'{block}'.*random variable arguments"):
        design = design_matrices(f"0 + {name}", smooth_data, extra_namespace={"cr": CRSpline})
        SmoothTerm(design.common.terms[name], priors)


def test_smooth_prior_rejects_non_dictionary(smooth_data):
    """Test smooth prior configurations must be dictionaries."""
    name = "cr(x, df=6)"
    design = design_matrices(name, smooth_data, extra_namespace={"cr": CRSpline})

    with pytest.raises(ValueError, match="must be a dictionary"):
        SmoothTerm(design.common.terms[name], Prior("Normal", mu=0, sigma=1))


def test_smooth_prior_rejects_unknown_component(smooth_data):
    """Test smooth prior configurations reject unexpected component names."""
    name = "cr(x, df=6)"
    design = design_matrices(name, smooth_data, extra_namespace={"cr": CRSpline})
    priors = {
        "linear": Prior("Normal", mu=0, sigma=1),
        "curvature": Prior("Normal", mu=0, sigma=Prior("HalfNormal", sigma=1)),
        "unknown": Prior("Normal", mu=0, sigma=1),
    }

    with pytest.raises(ValueError, match="must specify exactly the keys"):
        SmoothTerm(design.common.terms[name], priors)


def test_smooth_prior_reorders_components_to_basis_order(smooth_data):
    """Test prior dictionary order follows the smooth basis, not insertion order."""
    name = "cr(x, df=6, center=False)"
    design = design_matrices(f"0 + {name}", smooth_data, extra_namespace={"cr": CRSpline})
    priors = {
        "curvature": Prior("StudentT", nu=4, mu=0, sigma=1),
        "linear": Prior("Normal", mu=0, sigma=1),
        "constant": Prior("Normal", mu=0, sigma=1),
    }

    term = SmoothTerm(design.common.terms[name], priors)

    assert list(term.prior) == ["constant", "linear", "curvature"]
    assert list(priors) == ["curvature", "linear", "constant"]

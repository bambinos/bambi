import textwrap

import pytest
import bambi as bmb
import numpy as np


def test_prior_class():
    prior = bmb.Prior("CheeseWhiz", holes=0, taste=-10)
    assert prior.name == "CheeseWhiz"
    assert isinstance(prior.args, dict)
    assert prior.args["taste"] == -10
    prior.update(taste=-100, return_to_store=1)
    assert prior.args["return_to_store"] == 1
    assert prior.args["taste"] == -100


@pytest.mark.parametrize("shape", [(1,), (1, 1), (1, 3), (3, 1)])
@pytest.mark.parametrize("update", [False, True])
def test_prior_preserves_array_axes(shape, update):
    value = np.arange(np.prod(shape)).reshape(shape)
    prior = bmb.Prior("Normal", mu=0 if update else value, sigma=1)
    if update:
        prior.update(mu=value)
    np.testing.assert_array_equal(prior.args["mu"], value)
    assert prior.args["mu"].shape == shape


def test_prior_str():
    # Tests __str__ method
    prior1 = bmb.Prior("Normal", mu=0, sigma=1)
    prior2 = bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1))
    assert str(prior1) == "Normal(mu: 0, sigma: 1)"
    assert str(prior2) == "Normal(mu: 0, sigma: HalfNormal(sigma: 1))"


def test_prior_eq():
    # Tests __eq__ method
    prior1 = bmb.Prior("Normal", mu=0, sigma=1)
    prior2 = bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1))
    assert prior1 == prior1
    assert prior2 == prior2
    assert prior1 != prior2
    assert prior1 != "bmb.Prior"


def test_prior_noncentered_field():
    # Default is None
    prior_default = bmb.Prior("Normal", mu=0, sigma=1)
    assert prior_default.noncentered is None

    # Explicit True / False are stored as-is
    prior_true = bmb.Prior("Normal", mu=0, sigma=1, noncentered=True)
    prior_false = bmb.Prior("Normal", mu=0, sigma=1, noncentered=False)
    assert prior_true.noncentered is True
    assert prior_false.noncentered is False

    # Equality reflects the new field
    assert prior_true == bmb.Prior("Normal", mu=0, sigma=1, noncentered=True)
    assert prior_true != prior_false
    assert prior_default != prior_true
    assert prior_default != prior_false

    # Append the field only when explicitly set.
    assert str(prior_default) == "Normal(mu: 0, sigma: 1)"
    assert str(prior_true) == "Normal(mu: 0, sigma: 1, noncentered: True)"
    assert str(prior_false) == "Normal(mu: 0, sigma: 1, noncentered: False)"


def test_prior_repr():
    prior = bmb.Prior("Normal", mu=0, sigma=1)
    assert repr(prior) == "Prior('Normal', mu=0.0, sigma=1.0)"
    reconstructed = eval(repr(prior), {"Prior": bmb.Prior})
    assert reconstructed == prior


def test_prior_repr_nested_prior_and_options():
    prior = bmb.Prior(
        "Normal",
        auto_scale=False,
        noncentered=False,
        mu=0,
        sigma=bmb.Prior("HalfNormal", sigma=1),
    )
    assert repr(prior) == (
        "Prior('Normal', auto_scale=False, noncentered=False, mu=0.0, "
        "sigma=Prior('HalfNormal', sigma=1.0))"
    )
    reconstructed = eval(repr(prior), {"Prior": bmb.Prior})
    assert reconstructed == prior


def test_prior_repr_small_vectors():
    prior = bmb.Prior("Normal", mu=np.arange(5), sigma=1.23456789)
    with np.printoptions(threshold=1, precision=0):
        representation = repr(prior)

    assert representation == "Prior('Normal', mu=[0.0, 1.0, 2.0, 3.0, 4.0], sigma=1.23456789)"
    reconstructed = eval(representation, {"Prior": bmb.Prior})
    np.testing.assert_array_equal(reconstructed.args["mu"], prior.args["mu"])
    np.testing.assert_array_equal(reconstructed.args["sigma"], prior.args["sigma"])

    prior.update(mu=np.empty(0))
    assert repr(prior) == "Prior('Normal', mu=[], sigma=1.23456789)"


def test_prior_repr_array_shapes():
    prior = bmb.Prior("Normal", mu=np.arange(6), sigma=1)
    assert repr(prior) == "Prior('Normal', mu=<array of shape (6,)>, sigma=1.0)"

    prior.update(mu=np.arange(120).reshape(40, 3))
    assert repr(prior) == "Prior('Normal', mu=<array of shape (40, 3)>, sigma=1.0)"

    prior.update(mu=np.ones((1, 1)))
    assert repr(prior) == "Prior('Normal', mu=<array of shape (1, 1)>, sigma=1.0)"

    prior.update(mu=np.empty((2, 0, 3)))
    assert repr(prior) == "Prior('Normal', mu=<array of shape (2, 0, 3)>, sigma=1.0)"


def test_prior_repr_uses_subclass_name():
    class CustomPrior(bmb.Prior):
        pass

    prior = CustomPrior("Normal", mu=0, sigma=1)
    assert repr(prior) == "CustomPrior('Normal', mu=0.0, sigma=1.0)"
    reconstructed = eval(repr(prior), {"CustomPrior": CustomPrior})
    assert type(reconstructed) is CustomPrior
    assert reconstructed == prior


def test_prior_repr_custom_distribution():
    def custom_distribution(name, **kwargs):
        pass

    prior = bmb.Prior("Custom", dist=custom_distribution, mu=0)
    assert repr(prior) == "Prior('Custom', dist=custom_distribution, mu=0.0)"
    reconstructed = eval(
        repr(prior), {"Prior": bmb.Prior, "custom_distribution": custom_distribution}
    )
    assert reconstructed == prior


def test_prior_significant_digits():
    prior = bmb.Prior("Normal", mu=0.0000000123456, sigma=1234567)
    assert str(prior) == "Normal(mu: 1.23e-08, sigma: 1.23e+06)"
    prior.update(mu=1.23456, sigma=0.0123456)
    assert str(prior) == "Normal(mu: 1.23, sigma: 0.0123)"
    prior.update(mu=np.inf, sigma=np.nan)
    assert str(prior) == "Normal(mu: inf, sigma: nan)"


def test_prior_fits_available_width():
    prior = bmb.Prior("Normal", mu=np.arange(3), sigma=1)
    expected = "Normal(mu: [0, 1, 2], sigma: 1)"

    assert prior.dist_repr(width=len(expected)) == expected
    multiline = prior.dist_repr(width=len(expected) - 1)
    expected = textwrap.dedent("""
    Normal(
        mu: [0, 1, 2],
        sigma: 1
    )
    """).strip("\n")
    assert multiline == expected


def test_prior_uses_parameter_lines_before_truncating():
    prior = bmb.Prior("Normal", mu=np.arange(8), sigma=np.arange(1, 9))
    result = prior.dist_repr(width=60)

    expected = textwrap.dedent("""
    Normal(
        mu: [0, 1, 2, 3, 4, 5, 6, 7],
        sigma: [1, 2, 3, 4, 5, 6, 7, 8]
    )
    """).strip("\n")
    assert result == expected


def test_prior_truncates_vectors_without_mutation():
    values = np.arange(100, dtype=float)
    prior = bmb.Prior("Normal", mu=values, sigma=1)
    original = prior.args["mu"].copy()
    result = prior.dist_repr(width=60)

    expected = textwrap.dedent("""
    Normal(
        mu: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, ...] (100 values),
        sigma: 1
    )
    """).strip("\n")
    assert result == expected
    assert max(map(len, result.splitlines())) <= 60
    np.testing.assert_array_equal(prior.args["mu"], original)


def test_prior_truncates_matrices_and_higher_dimensions():
    prior = bmb.Prior("Normal", mu=np.arange(48).reshape(16, 3), sigma=1)
    result = prior.dist_repr(width=60)

    expected = textwrap.dedent("""
    Normal(
        mu: [[0, 1, 2], [3, 4, 5], [6, 7, 8], ...] (16 × 3),
        sigma: 1
    )
    """).strip("\n")
    assert result == expected
    assert max(map(len, result.splitlines())) <= 60

    prior.update(mu=np.arange(48).reshape(4, 4, 3))
    result = prior.dist_repr(width=60)
    expected = textwrap.dedent("""
    Normal(
        mu: [[[0, 1, 2], [3, 4, 5], ...], ...] (4 × 4 × 3),
        sigma: 1
    )
    """).strip("\n")
    assert result == expected
    assert max(map(len, result.splitlines())) <= 60


def test_prior_nested_arrays_and_noncentered():
    prior = bmb.Prior(
        "Normal",
        mu=0,
        sigma=bmb.Prior("HalfNormal", sigma=np.arange(1, 101)),
        noncentered=True,
    )
    result = prior.dist_repr(width=60)

    expected = textwrap.dedent("""
    Normal(
        mu: 0,
        sigma: HalfNormal(
            sigma: [1, 2, 3, 4, 5, 6, ...] (100 values)
        ),
        noncentered: True
    )
    """).strip("\n")
    assert result == expected
    assert max(map(len, result.splitlines())) <= 60
    assert max(map(len, str(prior).splitlines())) <= 96


def test_prior_indentation_is_added_by_caller():
    prior = bmb.Prior("Normal", mu=np.zeros(100), sigma=bmb.Prior("HalfNormal", sigma=1))
    result = prior.dist_repr(width=88)

    expected = textwrap.dedent("""
    Normal(
        mu: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...] (100 values),
        sigma: HalfNormal(sigma: 1)
    )
    """).strip("\n")
    assert result == expected
    indented = textwrap.indent(textwrap.indent(result, "    "), "    ")
    expected = """\
        Normal(
            mu: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...] (100 values),
            sigma: HalfNormal(sigma: 1)
        )"""
    assert indented == expected
    assert max(map(len, indented.splitlines())) <= 96


def test_prior_format_ignores_numpy_print_options():
    prior = bmb.Prior("Normal", mu=np.arange(4), sigma=1)
    expected = "Normal(mu: [0, 1, 2, 3], sigma: 1)"

    with np.printoptions(threshold=1, precision=0, linewidth=10):
        assert str(prior) == expected


def test_prior_empty_arrays():
    prior = bmb.Prior("Normal", mu=np.empty(0), sigma=1)
    assert str(prior) == "Normal(mu: [], sigma: 1)"
    prior.update(mu=np.empty((2, 0)))
    assert str(prior) == "Normal(mu: [[], []], sigma: 1)"


def test_prior_formats_named_arguments():
    import pytensor.tensor as pt

    prior = bmb.Prior("Normal", mu=pt.scalar("location"), sigma=1)
    assert str(prior) == "Normal(mu: location, sigma: 1)"

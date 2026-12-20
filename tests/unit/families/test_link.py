import numpy as np
import pytest

import bambi as bmb


@pytest.mark.parametrize("name", ["logit", "probit", "cloglog"])
def test_probability_link_round_trip(name):
    """Test probability link round trip."""
    link = bmb.Link(name)
    probabilities = np.array([0.01, 0.2, 0.5, 0.9, 0.99])

    np.testing.assert_allclose(link.inverse_link(link.link(probabilities)), probabilities)


@pytest.mark.parametrize("name", ["logit", "probit", "cloglog"])
def test_inverse_probability_link_stays_inside_open_interval(name):
    """Test inverse probability link stays inside open interval."""
    link = bmb.Link(name)

    with np.errstate(over="ignore"):
        probabilities = link.inverse_link(np.array([-1000.0, 0.0, 1000.0]))

    assert 0 < probabilities[0] < probabilities[1] < probabilities[2] < 1


@pytest.mark.parametrize("name", ["logit", "probit"])
def test_forward_probability_link_at_endpoints(name):
    """Test forward probability link at endpoints."""
    transformed = bmb.Link(name).link(np.array([0.0, 0.5, 1.0]))

    assert np.isfinite(transformed).all()
    assert transformed[0] < 0 == transformed[1] < transformed[2]


def test_softplus_round_trip_at_extreme_values():
    """Test softplus round trip at extreme values."""
    link = bmb.Link("logexpm1")
    positive_values = np.array([1e-100, 0.5, 1000.0])

    with np.errstate(over="raise", divide="raise", invalid="raise"):
        restored = link.inverse_link(link.link(positive_values))

    np.testing.assert_allclose(restored, positive_values, atol=0)


def test_softmax_normalizes_along_requested_axis():
    """Test softmax normalizes along requested axis."""
    logits = np.array([[1000.0, -1000.0], [1000.0, -999.0], [1000.0, -1000.0]])

    probabilities = bmb.Link("softmax").inverse_link(logits, axis=0)

    np.testing.assert_allclose(probabilities.sum(axis=0), [1, 1])
    np.testing.assert_allclose(probabilities[:, 0], [1 / 3] * 3)
    assert probabilities[1, 1] > probabilities[0, 1] == probabilities[2, 1]


def test_link_repr():
    """Test representations of a registered link."""
    link = bmb.Link("log")

    assert repr(link) == "Link('log')"
    expected = "\n".join(
        [
            "Link(",
            "    name: log,",
            f"    link: {link.link},",
            f"    inverse_link: {link.inverse_link}",
            ")",
        ]
    )
    assert str(link) == expected
    reconstructed = eval(repr(link), {"Link": bmb.Link})
    assert reconstructed.link is link.link
    assert reconstructed.inverse_link is link.inverse_link


def test_custom_link_repr():
    """Test representations of a custom link."""

    def forward(x):
        return x

    def inverse(x):
        return x

    link = bmb.Link("custom", link=forward, inverse_link=inverse)

    assert repr(link) == "Link('custom', link=forward, inverse_link=inverse)"
    reconstructed = eval(repr(link), {"Link": bmb.Link, "forward": forward, "inverse": inverse})
    assert reconstructed.link is forward
    assert reconstructed.inverse_link is inverse

    link = bmb.Link("custom", inverse_link=inverse)
    assert repr(link) == "Link('custom', inverse_link=inverse)"


def test_link_repr_uses_subclass_name():
    """Test subclass representations use the concrete class name."""

    class CustomLink(bmb.Link):
        pass

    link = CustomLink("identity")

    assert repr(link) == "CustomLink('identity')"
    reconstructed = eval(repr(link), {"CustomLink": CustomLink})
    assert type(reconstructed) is CustomLink


@pytest.mark.parametrize("name", ["identity", "log", "inverse", "inverse_squared", "logexpm1"])
def test_numeric_link_round_trip(name):
    """Test numerical links invert on their valid domains."""
    link = bmb.Link(name)
    values = np.array([0.25, 1.0, 3.0])

    np.testing.assert_allclose(link.inverse_link(link.link(values)), values)


def test_link_rejects_unknown_name_without_inverse():
    """Test custom links require an inverse function."""
    with pytest.raises(ValueError, match="inverse_link.*unspecified"):
        bmb.Link("unregistered")


def test_custom_link_may_omit_forward_function():
    """Test a custom link only requires its inverse for construction."""
    inverse = lambda values: np.exp(values)

    link = bmb.Link("custom", inverse_link=inverse)

    assert link.link is None
    assert link.inverse_link is inverse


def test_registered_link_uses_builtin_functions():
    """Test registered names ignore supplied functions in favor of built-ins."""
    wrong = lambda values: values + 1

    link = bmb.Link("identity", link=wrong, inverse_link=wrong)

    values = np.array([0.1, 1.0, 5.0])
    np.testing.assert_array_equal(link.link(values), values)
    np.testing.assert_array_equal(link.inverse_link(values), values)


def test_softmax_forward_link_is_unavailable():
    """Test softmax only provides the inverse link transformation."""
    link = bmb.Link("softmax")

    with pytest.raises(NotImplementedError, match="link not implemented"):
        link.link(np.array([0.2, 0.8]))


def test_probability_links_do_not_modify_interior_probabilities():
    """Test probability links preserve interior values through inversion."""
    probabilities = np.array([0.1, 0.5, 0.9])

    for name in ("logit", "probit", "cloglog"):
        link = bmb.Link(name)
        np.testing.assert_allclose(link.inverse_link(link.link(probabilities)), probabilities)


def test_softmax_normalizes_default_last_axis():
    """Test softmax operates on the final axis when no axis is specified."""
    logits = np.array([[0.0, 1.0, 2.0], [-2.0, 0.0, 2.0]])

    result = bmb.Link("softmax").inverse_link(logits)

    np.testing.assert_allclose(result.sum(axis=-1), 1.0)
    assert np.all(result > 0)

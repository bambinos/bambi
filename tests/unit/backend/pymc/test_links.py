import numpy as np
import pytest
import pytensor.tensor as pt
from scipy import special

from bambi.backend.pymc.links import cloglog, identity, inverse_squared, logit, probit


@pytest.mark.parametrize(
    ("link", "expected", "atol"),
    [
        (logit, special.expit, 1e-15),
        # PyTensor evaluates sqrt(2) as float32 in the backend probit.
        (probit, special.ndtr, 5e-9),
        (cloglog, lambda x: -np.expm1(-np.exp(x)), 1e-15),
    ],
)
def test_probability_links(link, expected, atol):
    """Inverse probability links agree with their SciPy reference implementations."""
    x = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
    np.testing.assert_allclose(link(x).eval(), expected(x), rtol=1e-12, atol=atol)


@pytest.mark.parametrize("link", [logit, probit, cloglog])
def test_probability_links_at_extremes(link):
    """Inverse probability links clamp saturated outputs to the open unit interval."""
    x = np.array([-1000.0, 100.0])
    eps = np.finfo(np.float64).eps
    np.testing.assert_array_equal(link(x).eval(), [eps, 1 - eps])


def test_identity():
    """The identity inverse link leaves the input tensor unchanged."""
    x = pt.vector("x")
    assert identity(x) is x


def test_inverse_squared():
    """The inverse-squared inverse link evaluates correctly at regular and boundary inputs."""
    x = np.array([-1.0, 0.0, 0.25, 1.0, 4.0, np.inf])
    np.testing.assert_allclose(inverse_squared(x).eval(), [np.nan, np.inf, 2.0, 1.0, 0.5, 0.0])


@pytest.mark.parametrize(
    ("link", "expected"),
    [
        (logit, special.expit),
        (probit, special.ndtr),
        (cloglog, lambda x: -np.expm1(-np.exp(x))),
    ],
)
def test_probability_links_preserve_input_shape(link, expected):
    """Inverse links apply elementwise to multidimensional linear predictors."""
    x = np.array([[-2.0, 0.0], [1.0, 2.0]])
    actual = link(x).eval()

    assert actual.shape == x.shape
    np.testing.assert_allclose(actual, expected(x), atol=5e-9)


def test_inverse_squared_handles_matrix_inputs():
    """The inverse-squared inverse link is elementwise for positive matrices."""
    x = np.array([[0.25, 1.0], [4.0, 16.0]])
    np.testing.assert_allclose(inverse_squared(x).eval(), [[2.0, 1.0], [0.5, 0.25]])

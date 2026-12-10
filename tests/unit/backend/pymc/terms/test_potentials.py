import numpy as np
import pymc as pm
import pytensor.tensor as pt

from bambi.backend.pymc.terms.potentials import build_potentials


def test_build_potentials_accepts_one_variable_name():
    """A scalar variable name is passed as one argument to its potential function."""
    with pm.Model() as model:
        pm.Normal("a")
        build_potentials([("a", lambda a: -(a**2))], model)

    assert [rv.name for rv in model.potentials] == ["pot_0"]
    actual = model.compile_logp()({"a": 2.0})
    expected = -0.5 * 2.0**2 - 0.5 * np.log(2 * np.pi) - 2.0**2
    np.testing.assert_allclose(actual, expected)


def test_build_potentials_preserves_constraint_argument_order():
    """Potential functions receive grouped variables in the supplied order."""
    with pm.Model() as model:
        pm.Normal("a")
        pm.Normal("b")
        build_potentials([(("b", "a"), lambda b, a: pt.switch(b > a, 0, -np.inf))], model)

    logp = model.compile_logp()

    # The reversed argument order allows b > a and excludes b < a.
    assert np.isfinite(logp({"a": 0.0, "b": 1.0}))
    assert np.isneginf(logp({"a": 1.0, "b": 0.0}))

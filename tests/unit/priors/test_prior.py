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
    assert str(prior1) == "Normal(mu: 0.0, sigma: 1.0)"
    assert str(prior2) == "Normal(mu: 0.0, sigma: HalfNormal(sigma: 1.0))"
    assert str(prior1) == repr(prior1)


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

    # __str__ / __repr__ stay unchanged when noncentered is None,
    # and append the field only when explicitly set
    assert str(prior_default) == "Normal(mu: 0.0, sigma: 1.0)"
    assert str(prior_true) == "Normal(mu: 0.0, sigma: 1.0, noncentered: True)"
    assert str(prior_false) == "Normal(mu: 0.0, sigma: 1.0, noncentered: False)"
    assert str(prior_true) == repr(prior_true)

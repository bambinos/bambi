import textwrap

import pytest

import bambi as bmb


def test_likelihood_class():
    # bmb.Likelihood with recognized name
    """Test known and custom likelihoods expose their configuration."""
    likelihood = bmb.Likelihood("Normal", ["mu", "sigma"], "mu")
    for name in ["name", "params", "parent", "dist"]:
        assert hasattr(likelihood, name)

    # A likelihood with unrecognized name
    # The class is not going to complain. Whether "Magic" works in PyMC is up to the user.
    likelihood = bmb.Likelihood("Magic", ["Wizard", "Witcher"], "Wizard")
    for name in ["name", "params", "parent", "dist"]:
        assert hasattr(likelihood, name)


def test_likelihood_bad_parent():
    """Test invalid parent parameters are rejected for known likelihoods."""
    with pytest.raises(
        ValueError, match="'Mu' is not a valid parameter for the likelihood 'Normal'"
    ):
        bmb.Likelihood("Normal", params=["mu", "sigma"], parent="Mu")

    with pytest.raises(
        ValueError, match="'Mu' is not a valid parameter for the likelihood 'Normal'"
    ):
        bmb.Likelihood("Normal", parent="Mu")

    with pytest.raises(
        ValueError, match="'mu' is not a valid parameter for the likelihood 'Bernoulli'"
    ):
        bmb.Likelihood("Bernoulli", params=["p"], parent="mu")

    with pytest.raises(
        ValueError, match="'mu' is not a valid parameter for the likelihood 'Bernoulli'"
    ):
        bmb.Likelihood("Bernoulli", parent="mu")


def test_likelihood_parent_inferred():
    """Test the parent parameter of a known likelihood is inferred."""
    lh1 = bmb.Likelihood("Normal", parent="mu")
    lh2 = bmb.Likelihood("Normal")
    assert lh1.parent == lh2.parent


def test_likelihood_str_and_repr():
    """Test string representations of a known likelihood."""
    likelihood = bmb.Likelihood("Normal")

    expected = textwrap.dedent("""
    Likelihood(
        name: Normal,
        params: ('mu', 'sigma'),
        parent: mu,
        dist: None
    )
    """).strip("\n")
    assert str(likelihood) == expected
    assert repr(likelihood) == "Likelihood('Normal', params=('mu', 'sigma'), parent='mu')"
    reconstructed = eval(repr(likelihood), {"Likelihood": bmb.Likelihood})
    assert reconstructed.__dict__ == likelihood.__dict__


def test_custom_likelihood_repr():
    """Test custom likelihood representations preserve their distribution."""

    def custom_distribution(name, **kwargs):
        pass

    likelihood = bmb.Likelihood("Custom", params=["rate"], parent="rate", dist=custom_distribution)

    assert repr(likelihood) == (
        "Likelihood('Custom', params=['rate'], parent='rate', dist=custom_distribution)"
    )
    reconstructed = eval(
        repr(likelihood), {"Likelihood": bmb.Likelihood, "custom_distribution": custom_distribution}
    )
    assert reconstructed.__dict__ == likelihood.__dict__


def test_likelihood_repr_uses_subclass_name():
    """Test subclass representations use the concrete class name."""

    class CustomLikelihood(bmb.Likelihood):
        pass

    likelihood = CustomLikelihood("Normal")

    assert repr(likelihood) == "CustomLikelihood('Normal', params=('mu', 'sigma'), parent='mu')"
    reconstructed = eval(repr(likelihood), {"CustomLikelihood": CustomLikelihood})
    assert type(reconstructed) is CustomLikelihood


@pytest.mark.parametrize("name", bmb.Likelihood.DISTRIBUTIONS)
def test_registered_likelihood_infers_parameters_and_parent(name):
    """Test registered distributions supply their default parameters and parent."""
    specification = bmb.Likelihood.DISTRIBUTIONS[name]

    likelihood = bmb.Likelihood(name)

    assert likelihood.params == specification.params
    assert likelihood.parent == specification.parent


def test_known_likelihood_accepts_reordered_parameters():
    """Test recognized parameter sets are accepted regardless of their input order."""
    likelihood = bmb.Likelihood("Normal", params=["sigma", "mu"])

    assert likelihood.params == ["sigma", "mu"]
    assert likelihood.parent == "mu"


def test_known_likelihood_rejects_invalid_parameter_set():
    """Test missing or extraneous parameters are rejected for known distributions."""
    with pytest.raises(ValueError, match="does not match the parameters"):
        bmb.Likelihood("Normal", params=["mu"])

    with pytest.raises(ValueError, match="does not match the parameters"):
        bmb.Likelihood("Normal", params=["mu", "sigma", "nu"])


def test_custom_likelihood_accepts_declared_parent():
    """Test custom likelihoods retain user-provided parameters and parent."""
    likelihood = bmb.Likelihood("Custom", params=["shape", "rate"], parent="rate")

    assert likelihood.params == ["shape", "rate"]
    assert likelihood.parent == "rate"


def test_custom_likelihood_rejects_undeclared_parent():
    """Test custom likelihoods require their parent to be a declared parameter."""
    with pytest.raises(ValueError, match="must be one of"):
        bmb.Likelihood("Custom", params=["shape", "rate"], parent="missing")


def test_likelihood_parameter_setter_validates_known_distributions():
    """Test assigning new parameters preserves validation after construction."""
    likelihood = bmb.Likelihood("Normal")

    with pytest.raises(ValueError, match="does not match the parameters"):
        likelihood.params = ["mu", "nu"]


def test_likelihood_parent_setter_validates_known_distributions():
    """Test assigning a parent validates it against the distribution signature."""
    likelihood = bmb.Likelihood("Normal")

    with pytest.raises(ValueError, match="not a valid parameter"):
        likelihood.parent = "missing"

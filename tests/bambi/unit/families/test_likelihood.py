import textwrap

import pytest
import bambi as bmb


def test_likelihood_class():
    # bmb.Likelihood with recognized name
    likelihood = bmb.Likelihood("Normal", ["mu", "sigma"], "mu")
    for name in ["name", "params", "parent", "dist"]:
        assert hasattr(likelihood, name)

    # A likelihood with unrecognized name
    # The class is not going to complain. Whether "Magic" works in PyMC is up to the user.
    likelihood = bmb.Likelihood("Magic", ["Wizard", "Witcher"], "Wizard")
    for name in ["name", "params", "parent", "dist"]:
        assert hasattr(likelihood, name)


def test_likelihood_bad_parent():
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
    lh1 = bmb.Likelihood("Normal", parent="mu")
    lh2 = bmb.Likelihood("Normal")
    assert lh1.parent == lh2.parent


def test_likelihood_str_and_repr():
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
    class CustomLikelihood(bmb.Likelihood):
        pass

    likelihood = CustomLikelihood("Normal")

    assert repr(likelihood) == "CustomLikelihood('Normal', params=('mu', 'sigma'), parent='mu')"
    reconstructed = eval(repr(likelihood), {"CustomLikelihood": CustomLikelihood})
    assert type(reconstructed) is CustomLikelihood

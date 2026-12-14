from bambi.parameters import parameter_references
from bambi.priors import Param, Prior


def test_nested_parameter_references():
    """Reference lookup finds parameters in both the prior and its hyperprior."""
    scale = Prior("HalfNormal", sigma=Param("tau"))
    prior = Prior("Normal", mu=Param("location"), sigma=scale)

    references = parameter_references({"x": prior, "z": scale})

    assert {args[key].name for args, key in references} == {"tau", "location"}

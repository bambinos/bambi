import pytest

from bambi.parameters import parameter_references
from bambi.priors import Block, Param, Prior


def test_nested_parameter_references():
    """Reference lookup finds parameters in both the prior and its hyperprior."""
    scale = Prior("HalfNormal", sigma=Param("tau"))
    prior = Prior("Normal", mu=Param("location"), sigma=scale)

    references = parameter_references({"x": prior, "z": scale})

    assert {args[key].name for args, key in references} == {"tau", "location"}


@pytest.mark.parametrize(
    "block, expected",
    [
        (Block("common", exclude="city"), ("x", "x:city", "z")),
        (Block("z", "x"), ("z", "x")),
        (Block("common", exclude=["x", "z"]), ("city", "x:city")),
    ],
)
def test_block_selection_preserves_order(block, expected):
    """Explicit selections follow the given order and common terms follow design order."""
    terms = dict.fromkeys(["x", "city", "x:city", "z"])

    selected = block.resolve(terms)

    assert selected == expected


@pytest.mark.parametrize(
    "block, message",
    [
        (Block("common", "x"), "Repeated terms"),
        (Block("x", exclude="x"), "Empty selection"),
        (Block("common", exclude="typo"), "Unknown exclusions.*typo"),
        (Block("1|g"), "Unknown common term"),
    ],
)
def test_invalid_block_selection(block, message):
    """A block must select distinct common terms and exclude only selected terms."""
    with pytest.raises(ValueError, match=message):
        block.resolve({"x": None})

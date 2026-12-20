"""Unit tests for family response and parameter metadata types."""

from bambi.families.types import DimType, ParamSpec, ResponseType


def test_response_type_values():
    """Test response categories use the documented string values."""
    assert [kind.value for kind in ResponseType] == ["numeric", "categorical", "binary", "ordinal"]


def test_dimension_type_values():
    """Test response dimension categories retain their names."""
    assert [kind.value for kind in DimType] == [
        "response",
        "response_reduced",
        "response_cutpoints",
        "response_cutpoints_reduced",
    ]


def test_param_spec_defaults_and_custom_dimensions():
    """Test parameter metadata defaults to scalar coefficients unless specified."""
    scalar = ParamSpec(links=["identity"])
    vector = ParamSpec(links=["softmax"], ndim=1, coefs_dim=DimType.RESPONSE_REDUCED)

    assert scalar.ndim == 0
    assert scalar.coefs_dim is None
    assert vector.ndim == 1
    assert vector.coefs_dim is DimType.RESPONSE_REDUCED
    assert vector.links == ["softmax"]

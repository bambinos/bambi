import pytest

from bambi.config import Config


def test_config():
    """Test configuration options support attribute and item access with validation."""
    config = Config()

    # Default values are accessible through both interfaces.
    assert config["INTERPRET_VERBOSE"] is True
    assert config.INTERPRET_VERBOSE is True

    assert config["SPARSE_DOT"] is False
    assert config.SPARSE_DOT is False

    # Updates through either interface are reflected in the other.
    config.INTERPRET_VERBOSE = False
    assert config.INTERPRET_VERBOSE is False
    config["INTERPRET_VERBOSE"] = True
    assert config.INTERPRET_VERBOSE is True

    config.SPARSE_DOT = True
    assert config.SPARSE_DOT is True
    config["SPARSE_DOT"] = False
    assert config.SPARSE_DOT is False

    # Invalid values and unknown options are rejected.
    with pytest.raises(ValueError, match="anything is not a valid value for 'INTERPRET_VERBOSE'"):
        config.INTERPRET_VERBOSE = "anything"

    with pytest.raises(ValueError, match="cheese is not a valid value for 'SPARSE_DOT'"):
        config.SPARSE_DOT = "cheese"

    with pytest.raises(KeyError, match="'DOESNT_EXIST' is not a valid configuration option"):
        config.DOESNT_EXIST = "anything"


def test_config_unused_priors():
    """Test UNUSED_PRIORS accepts its supported modes and rejects invalid values."""
    config = Config()

    assert config["UNUSED_PRIORS"] == "warn"

    for value in ("warn", "ignore", "error"):
        config["UNUSED_PRIORS"] = value
        assert config.UNUSED_PRIORS == value

    with pytest.raises(ValueError, match="silent is not a valid value for 'UNUSED_PRIORS'"):
        config.UNUSED_PRIORS = "silent"


def test_config_accepts_explicit_values_and_defaults_the_rest():
    """Test explicitly configured options do not change unspecified defaults."""
    config = Config({"SPARSE_DOT": True})

    assert config.SPARSE_DOT is True
    assert config.INTERPRET_VERBOSE is True
    assert config.UNUSED_PRIORS == "warn"

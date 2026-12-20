from bambi.backend.pymc.transform.register import TransformsRegistry
from bambi.defaults import get_builtin_family
from bambi.families.builtin import Bernoulli, Cumulative


def test_register_transforms_by_family_class_or_instance():
    """Test transforms registered for family classes also resolve from instances."""
    registry = TransformsRegistry()

    @registry.transform_predictor(Cumulative, "p")
    def predictor(value, parameters, inverse_link):
        return inverse_link(value)

    @registry.transform_parameters(Cumulative)
    def parameters(values):
        return values

    @registry.transform_data(Bernoulli)
    def data(values):
        return values

    assert registry.get_predictor_transform(Cumulative, "p") is predictor
    assert registry.get_predictor_transform(get_builtin_family("cumulative"), "p") is predictor
    assert registry.get_predictor_transform(Cumulative, "threshold") is None
    assert registry.get_parameter_transform(Cumulative) is parameters
    assert registry.get_data_transform(Bernoulli) is data
    assert registry.get_data_transform(Cumulative) is None


def test_registry_instances_do_not_share_transformations():
    """Test independent registries do not leak registrations into each other."""
    first = TransformsRegistry()
    second = TransformsRegistry()

    @first.transform_parameters(Bernoulli)
    def parameters(values):
        return values

    assert first.get_parameter_transform(Bernoulli) is parameters
    assert second.get_parameter_transform(Bernoulli) is None


def test_registering_same_key_replaces_previous_transform():
    """Test later registrations replace an earlier transform for the same key."""
    registry = TransformsRegistry()

    @registry.transform_predictor(Cumulative, "p")
    def first(value, parameters, inverse_link):
        return value

    @registry.transform_predictor(Cumulative, "p")
    def second(value, parameters, inverse_link):
        return inverse_link(value)

    assert registry.get_predictor_transform(Cumulative, "p") is second
    assert registry.get_predictor_transform(Cumulative, "p") is not first


def test_registry_handles_missing_transform_for_unregistered_family():
    """Test missing transformations return None without altering the registry."""
    registry = TransformsRegistry()
    before = (registry.additive_predictors.copy(), registry.parameters.copy(), registry.data.copy())

    assert registry.get_predictor_transform(Bernoulli, "p") is None
    assert registry.get_parameter_transform(Bernoulli) is None
    assert registry.get_data_transform(Bernoulli) is None
    assert (registry.additive_predictors, registry.parameters, registry.data) == before


def test_register_transforms_by_family_instance():
    """Test registration decorators accept a family instance as well as its class."""
    registry = TransformsRegistry()
    family = get_builtin_family("bernoulli")

    @registry.transform_data(family)
    def data(values):
        return {"observed": values}

    assert registry.get_data_transform(Bernoulli) is data
    assert registry.get_data_transform(family) is data

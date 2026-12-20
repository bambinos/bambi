import numpy as np
import pymc as pm
import pytest
import pytensor.tensor as pt
from scipy import special, stats

from bambi.backend.pymc.links import logit, probit
from bambi.backend.pymc.transform import transforms_registry
from bambi.defaults import get_builtin_family


@pytest.mark.parametrize(
    ("family", "parameters", "expected"),
    [
        ("beta", {"mu": 0.3, "kappa": 10}, {"alpha": 3, "beta": 7}),
        ("beta_binomial", {"mu": 0.3, "kappa": 10}, {"alpha": 3, "beta": 7}),
        ("exponential", {"mu": 2}, {"lam": 0.5}),
        ("gamma", {"mu": 6, "alpha": 9}, {"mu": 6, "sigma": 2}),
        ("hurdle_gamma", {"mu": 6, "alpha": 9, "psi": 0.7}, {"mu": 6, "sigma": 2, "psi": 0.7}),
        ("weibull", {"mu": 3, "alpha": 2}, {"alpha": 2, "beta": 3 / special.gamma(1.5)}),
        ("weibull_ph", {"lam": 0.25, "alpha": 2}, {"alpha": 2, "beta": 2}),
        ("cure_exponential", {"mu": 2, "cure": 0.3}, {"lam": 0.5, "cure": 0.3}),
        (
            "cure_gamma",
            {"mu": 6, "alpha": 9, "cure": 0.3},
            {"mu": 6, "sigma": 2, "cure": 0.3},
        ),
        (
            "cure_weibull",
            {"mu": 3, "alpha": 2, "cure": 0.3},
            {"alpha": 2, "beta": 3 / special.gamma(1.5), "cure": 0.3},
        ),
        (
            "cure_weibull_ph",
            {"lam": 0.25, "alpha": 2, "cure": 0.3},
            {"alpha": 2, "beta": 2, "cure": 0.3},
        ),
        (
            "ordered_beta",
            {"mu": 0.5, "kappa": 10, "cut0": -1, "logdelta": np.log(3)},
            {"mu": 0.5, "kappa": 10, "c0": -1, "c1": 2},
        ),
    ],
)
def test_parameter_transform(family, parameters, expected):
    """Test parameter transformations against independently computed values."""
    transform = transforms_registry.get_parameter_transform(get_builtin_family(family))
    actual = transform(
        {name: pt.as_tensor_variable(float(value)) for name, value in parameters.items()}
    )
    assert set(actual) == set(expected)
    for name, value in expected.items():
        np.testing.assert_allclose(actual[name].eval(), value)


@pytest.mark.parametrize("alpha", [0.5, 1.0, 2.5])
def test_weibull_ph_density_and_hazard_ratio(alpha):
    """Test Weibull PH density and proportional-hazard interpretation."""
    transform = transforms_registry.get_parameter_transform(get_builtin_family("weibull_ph"))
    lam = np.exp(np.array([-0.7, 0.0, 0.7]))
    parameters = transform(
        {"lam": pt.as_tensor_variable(lam), "alpha": pt.as_tensor_variable(np.float64(alpha))}
    )
    time = np.array([0.5, 1.0, 3.0])
    distribution = pm.Weibull.dist(**parameters)
    log_survival = -lam * time**alpha
    log_hazard = np.log(alpha) + np.log(lam) + (alpha - 1) * np.log(time)
    np.testing.assert_allclose(pm.logp(distribution, time).eval(), log_hazard + log_survival)
    np.testing.assert_allclose(
        pm.logcdf(distribution, time).eval(), np.log(-np.expm1(log_survival)), atol=1e-12
    )
    hazards = stats.weibull_min.pdf(time[:, None], c=alpha, scale=parameters["beta"].eval())
    hazards /= stats.weibull_min.sf(time[:, None], c=alpha, scale=parameters["beta"].eval())
    np.testing.assert_allclose(hazards[:, 2] / hazards[:, 1], np.exp(0.7))
    if alpha == 1:
        np.testing.assert_allclose(
            pm.logp(distribution, time).eval(), pm.logp(pm.Exponential.dist(lam=lam), time).eval()
        )


@pytest.mark.parametrize("family", ["cumulative", "acat", "cratio", "sratio"])
@pytest.mark.parametrize(("link", "cdf"), [(logit, special.expit), (probit, special.ndtr)])
@pytest.mark.parametrize("has_predictor", [False, True])
def test_ordinal_probabilities(family, link, cdf, has_predictor):
    """Test ordinal transformations against independently computed probabilities."""
    threshold = np.array([-1.0, 0.3, 1.2])
    eta = np.array([-0.6, 0.6])[:, None] if has_predictor else 0
    transform = transforms_registry.get_predictor_transform(get_builtin_family(family), "p")
    predictor = pt.as_tensor_variable(eta[:, 0]) if has_predictor else 0
    actual = transform(predictor, {"threshold": pt.as_tensor_variable(threshold)}, link).eval()

    if family == "cumulative":
        cumulative = cdf(threshold - eta)
        expected = np.concatenate(
            [cumulative[..., :1], np.diff(cumulative, axis=-1), 1 - cumulative[..., -1:]],
            axis=-1,
        )
    elif family == "acat":
        odds = cdf(eta - threshold)
        weights = np.concatenate(
            [np.zeros_like(odds[..., :1]), np.cumsum(np.log(odds / (1 - odds)), axis=-1)],
            axis=-1,
        )
        expected = special.softmax(weights, axis=-1)
    else:
        stopping = 1 - cdf(eta - threshold) if family == "cratio" else cdf(threshold - eta)
        survival = np.cumprod(1 - stopping, axis=-1)
        expected = np.concatenate(
            [stopping[..., :1], stopping[..., 1:] * survival[..., :-1], survival[..., -1:]],
            axis=-1,
        )
    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(actual.sum(axis=-1), 1)


@pytest.mark.parametrize("family", ["categorical", "multinomial"])
def test_reference_category_probabilities(family):
    """Test categorical transformations insert a zero reference logit."""
    predictor = np.array([[0.5, -0.5], [1.0, 2.0]])
    transform = transforms_registry.get_predictor_transform(get_builtin_family(family), "p")
    actual = transform(
        pt.as_tensor_variable(predictor), {}, lambda x: pt.special.softmax(x, axis=-1)
    )
    expected = special.softmax(np.column_stack([np.zeros(2), predictor]), axis=-1)
    np.testing.assert_allclose(actual.eval(), expected)


def test_ordered_stereotype_probabilities():
    """Test ordered-stereotype category probabilities against a reference softmax."""
    transform = transforms_registry.get_predictor_transform(get_builtin_family("osm"), "p")
    parameters = {
        "alpha": pt.as_tensor_variable(np.array([-0.5, 0.7, 1.0])),
        "delta": pt.as_tensor_variable(np.array([0.2, 0.3, 0.5])),
    }
    predictor = np.array([-1.0, 0.5])
    actual = transform(pt.as_tensor_variable(predictor), parameters, None).eval()
    weights = np.array([0, -0.5, 0.7, 1.0]) + predictor[:, None] * [0, 0.2, 0.5, 1]
    np.testing.assert_allclose(actual, special.softmax(weights, axis=-1))


def test_ordered_stereotype_delta():
    """Test ordered-stereotype increments use a zero reference logit."""
    transform = transforms_registry.get_predictor_transform(get_builtin_family("osm"), "delta")
    predictor = np.array([[0.5, -0.5], [1.0, 2.0]])
    actual = transform(
        pt.as_tensor_variable(predictor), {}, lambda x: pt.special.softmax(x, axis=-1)
    )
    expected = special.softmax(np.column_stack([np.zeros(2), predictor]), axis=-1)
    np.testing.assert_allclose(actual.eval(), expected)


def test_cumulative_thresholds_are_ordered():
    """Test transformed cumulative thresholds are strictly increasing."""
    transform = transforms_registry.get_predictor_transform(
        get_builtin_family("cumulative"), "threshold"
    )
    predictor = np.array([[-1.0, -0.5, 0.0], [1.0, 0.5, 2.0]])
    actual = transform(pt.as_tensor_variable(predictor), {}, lambda x: x).eval()
    increments = np.column_stack([predictor[:, 0], np.logaddexp(0, predictor[:, 1:])])
    np.testing.assert_allclose(actual, np.cumsum(increments, axis=-1))
    assert (np.diff(actual, axis=-1) > 0).all()


def test_bernoulli_numeric_response_validation():
    """Test Bernoulli responses accept only binary observations."""
    transform = transforms_registry.get_data_transform(get_builtin_family("bernoulli"))
    observed = np.array([0, 1, 1, 0])
    np.testing.assert_array_equal(transform(observed)["observed"], observed)
    with pytest.raises(ValueError, match="Numeric response must be all 0 and 1"):
        transform(np.array([0, 2]))


@pytest.mark.parametrize("family", ["acat", "cratio", "cumulative", "osm", "sratio"])
def test_ordinal_parameter_transforms_drop_thresholds(family):
    """Test ordinal likelihood transforms retain only category probabilities."""
    transform = transforms_registry.get_parameter_transform(get_builtin_family(family))
    p = pt.as_tensor_variable(np.array([0.2, 0.3, 0.5]))
    parameters = {"p": p, "threshold": pt.as_tensor_variable([-1.0, 1.0])}

    actual = transform(parameters)

    assert set(actual) == {"p"}
    assert actual["p"] is p


@pytest.mark.parametrize("family", ["beta", "beta_binomial"])
def test_beta_parameter_transform_broadcasts_arrays(family):
    """Test beta shape parameters broadcast over observations without losing values."""
    mu = np.array([0.2, 0.5, 0.8])
    kappa = 4.0
    transform = transforms_registry.get_parameter_transform(get_builtin_family(family))

    actual = transform({"mu": pt.as_tensor_variable(mu), "kappa": pt.as_tensor_variable(kappa)})

    np.testing.assert_allclose(actual["alpha"].eval(), mu * kappa)
    np.testing.assert_allclose(actual["beta"].eval(), (1 - mu) * kappa)


@pytest.mark.parametrize("family", ["gamma", "hurdle_gamma", "cure_gamma"])
def test_gamma_parameter_transform_broadcasts_shapes(family):
    """Test Gamma standard deviations are correctly derived for array-valued means."""
    mu = np.array([2.0, 4.0, 6.0])
    inputs = {"mu": pt.as_tensor_variable(mu), "alpha": pt.as_tensor_variable(4.0)}
    if family == "hurdle_gamma":
        inputs["psi"] = pt.as_tensor_variable(0.7)
    elif family == "cure_gamma":
        inputs["cure"] = pt.as_tensor_variable(0.3)

    transform = transforms_registry.get_parameter_transform(get_builtin_family(family))
    actual = transform(inputs)

    np.testing.assert_allclose(actual["mu"].eval(), mu)
    np.testing.assert_allclose(actual["sigma"].eval(), mu / 2)
    for key in set(inputs) & {"psi", "cure"}:
        np.testing.assert_allclose(actual[key].eval(), inputs[key].eval())


def test_cumulative_threshold_transform_preserves_first_cutpoint():
    """Test cumulative thresholds leave the first cutpoint unrestricted."""
    transform = transforms_registry.get_predictor_transform(
        get_builtin_family("cumulative"), "threshold"
    )
    predictor = np.array([-3.0, 0.0, -2.0])

    actual = transform(pt.as_tensor_variable(predictor), {}, lambda x: x).eval()

    assert actual[0] == predictor[0]
    np.testing.assert_allclose(np.diff(actual), np.logaddexp(0, predictor[1:]))


@pytest.mark.parametrize("family", ["categorical", "multinomial"])
def test_reference_category_probabilities_single_observation(family):
    """Test reference-category logits produce one normalized probability vector."""
    predictor = np.array([[1.0, -1.0]])
    transform = transforms_registry.get_predictor_transform(get_builtin_family(family), "p")

    actual = transform(
        pt.as_tensor_variable(predictor), {}, lambda value: pt.special.softmax(value, axis=-1)
    ).eval()

    assert actual.shape == (1, 3)
    np.testing.assert_allclose(actual, special.softmax([[0.0, 1.0, -1.0]], axis=-1))


@pytest.mark.parametrize("family", ["acat", "cratio", "cumulative", "sratio"])
def test_ordinal_probabilities_single_cutpoint(family):
    """Test ordinal transforms handle the minimum two-category response."""
    transform = transforms_registry.get_predictor_transform(get_builtin_family(family), "p")
    predictor = pt.as_tensor_variable(np.array([-0.5, 0.5]))
    threshold = pt.as_tensor_variable(np.array([0.0]))

    actual = transform(predictor, {"threshold": threshold}, logit).eval()

    assert actual.shape == (2, 2)
    np.testing.assert_allclose(actual.sum(axis=-1), [1.0, 1.0])
    assert np.all((actual >= 0) & (actual <= 1))

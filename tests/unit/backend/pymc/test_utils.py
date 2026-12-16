import numpy as np
import preliz as pz
import pymc as pm
import pytest
import pytensor
import pytensor.tensor as pt
from pymc.distributions.distribution import support_point
from pymc.distributions.shape_utils import change_dist_size
from pytensor.graph.replace import clone_replace
from scipy import integrate, special, stats

from bambi.backend.pymc.utils import (
    CureWeibull,
    LocScaleTransform,
    LogLogistic,
    OrderedBeta,
    ZeroOneInflatedBeta,
    _compute_logccdf,
    get_distribution,
    make_competing_risks_distribution,
    make_competing_risks_logp,
    make_cure_distribution,
    make_weighted_distribution,
)


def test_loc_scale_transform_standardizes_normal_sampling_density():
    """Include the Jacobian so PyMC samples a standard Normal on the offset scale."""
    location = np.array([[2.0, -1.0], [4.0, 1.0]])
    scale = np.array([1.5, 4.0])
    offset = np.array([[-1.0, 0.5], [1.0, -0.5]])
    with pm.Model() as model:
        coefficient = pm.Normal("coefficient", location, scale, transform=LocScaleTransform())
    value_var = model.rvs_to_values[coefficient]
    logp = model.compile_logp(sum=False)

    (actual,) = logp({value_var.name: offset})

    np.testing.assert_allclose(actual, stats.norm.logpdf(offset))


def assert_unit_interval_normalization(dist):
    value = pt.scalar("value")
    logp = pytensor.function([value], pm.logp(dist, value))
    interior, _ = integrate.quad(lambda x: np.exp(logp(x)), 0, 1)
    total = np.exp(logp(0.0)) + np.exp(logp(1.0)) + interior
    np.testing.assert_allclose(total, 1, rtol=1e-6)


def test_loglogistic_distribution():
    """Log-logistic log densities and CDFs agree with the SciPy reference distribution."""
    mu, alpha = 0.7, 1.3
    value = np.array([0.1, 1.0, 10.0])
    dist = LogLogistic.dist(mu, alpha)

    actual_logp = pm.logp(dist, value).eval()
    actual_logcdf = pm.logcdf(dist, value).eval()
    reference = stats.fisk(c=1 / alpha, scale=np.exp(mu))

    np.testing.assert_allclose(actual_logp, reference.logpdf(value))
    np.testing.assert_allclose(actual_logcdf, reference.logcdf(value))
    assert np.isneginf(pm.logp(dist, 0).eval())
    assert np.isneginf(pm.logcdf(dist, 0).eval())

    draws = pm.draw(LogLogistic.dist(np.array([mu, mu]), alpha), draws=10, random_seed=42)
    assert draws.shape == (10, 2)
    assert (draws > 0).all()


@pytest.mark.parametrize("cure", [0.0, 0.3, 1.0])
def test_cure_weibull_distribution(cure):
    """Mixture-cure Weibull log probabilities agree with a survival-mixture reference."""
    alpha, beta = 1.7, 2.4
    time = np.array([0.1, 1.0, 10.0])
    dist = CureWeibull.dist(alpha, beta, cure=cure)
    reference = stats.weibull_min(c=alpha, scale=beta)
    with np.errstate(divide="ignore"):
        np.testing.assert_allclose(
            pm.logp(dist, time).eval(), np.log1p(-cure) + reference.logpdf(time)
        )
        np.testing.assert_allclose(
            pm.logcdf(dist, time).eval(), np.log1p(-cure) + reference.logcdf(time)
        )
        np.testing.assert_allclose(pm.logp(dist, np.inf).eval(), np.log(cure))
    assert np.isneginf(pm.logp(dist, -1).eval())
    assert np.isneginf(pm.logcdf(dist, -1).eval())
    assert np.isneginf(pm.logcdf(dist, 0).eval())
    assert pm.logcdf(dist, np.inf).eval() == 0


@pytest.mark.parametrize("cure", [0.0, 0.3, 1.0])
def test_cure_weibull_random(cure):
    """Cured draws are infinite with the specified probability and uncured draws remain valid."""
    draws = pm.draw(CureWeibull.dist(1.7, 2.4, cure=cure, size=10000), random_seed=42)
    assert (draws > 0).all()
    assert np.isinf(draws).mean() == pytest.approx(cure, abs=0.02)
    if cure < 1:
        finite = draws[np.isfinite(draws)]
        assert finite.mean() == pytest.approx(stats.weibull_min(c=1.7, scale=2.4).mean(), rel=0.03)
    vector = pm.draw(CureWeibull.dist([1.0, 2.0], [2.0, 3.0], cure=[0.0, 1.0]), random_seed=42)
    assert vector.shape == (2,)
    assert np.isfinite(vector[0])
    assert np.isinf(vector[1])


def test_cure_weibull_random_broadcasts_all_parameters():
    """Mixture-cure sampling broadcasts scalar and vector parameters consistently."""
    dist = CureWeibull.dist(1.0, [1.0, 2.0], cure=0.0)
    draws = pm.draw(dist, draws=1000, random_seed=42)
    assert draws.shape == (1000, 2)
    assert abs(np.corrcoef(draws.T)[0, 1]) < 0.1
    dist = CureWeibull.dist(1.0, 2.0, cure=[0.0, 1.0])
    draws = pm.draw(dist, draws=10, random_seed=42)
    assert draws.shape == (10, 2)
    assert np.isfinite(draws[:, 0]).all()
    assert np.isinf(draws[:, 1]).all()


def test_cure_weibull_truncated_normalization():
    """Truncated cure distributions normalize the surviving event-time mass correctly."""
    alpha, beta, cure = 1.7, 2.4, 0.3
    lower = np.array([1.0, -np.inf])
    upper = np.array([np.inf, 2.0])
    time = np.array([1.5, 1.5])
    dist = pm.Truncated.dist(CureWeibull.dist(alpha, beta, cure=cure), lower=lower, upper=upper)
    reference = stats.weibull_min(c=alpha, scale=beta)
    norm = [cure + (1 - cure) * reference.sf(1.0), (1 - cure) * reference.cdf(2.0)]
    expected = np.log1p(-cure) + reference.logpdf(time) - np.log(norm)
    np.testing.assert_allclose(pm.logp(dist, time).eval(), expected)


@pytest.mark.filterwarnings("error:Numba will use object mode:UserWarning")
def test_cure_weibull_numba_random_without_object_mode():
    """Mixture-cure samples compile in Numba mode without falling back to object mode."""
    dist = CureWeibull.dist(1.7, [1.0, 2.0], cure=[0.0, 1.0])
    draws = pm.draw(dist, draws=10, random_seed=42, mode="NUMBA")
    assert draws.shape == (10, 2)
    assert np.isfinite(draws[:, 0]).all()
    assert np.isinf(draws[:, 1]).all()
    assert np.unique(draws[:, 0]).size == 10


def test_cure_distribution_resize():
    """Mixture-cure random variables preserve updated inputs when resized or cloned."""
    cure = pt.vector("cure")
    beta = pt.vector("beta")
    dist = CureWeibull.dist(alpha=1.7, beta=beta, cure=cure)
    updated_cure = pt.vector("updated_cure")
    updated_beta = pt.vector("updated_beta")
    cloned = clone_replace(dist, {cure: updated_cure, beta: updated_beta})
    resized = change_dist_size(cloned, new_size=(3,))
    draws = pm.draw(
        resized,
        draws=10,
        random_seed=42,
        givens={updated_cure: np.array([0.0, 1.0, 0.0]), updated_beta: np.ones(3)},
    )
    assert draws.shape == (10, 3)
    assert np.isinf(draws[:, 1]).all()
    assert np.isfinite(draws[:, [0, 2]]).all()

    expanded = change_dist_size(CureWeibull.dist(1.7, 2.4, cure=[0.0, 1.0]), (4,), expand=True)
    assert pm.draw(expanded, random_seed=42).shape == (4, 2)


def test_cure_weibull_gradients_at_infinity():
    """Cured infinite observations have well-defined gradients where required."""
    alpha, beta, cure = pt.scalars("alpha", "beta", "cure")
    dist = CureWeibull.dist(alpha=alpha, beta=beta, cure=cure)
    gradients = pt.grad(pm.logp(dist, np.inf), [alpha, beta, cure])
    evaluate = pytensor.function([alpha, beta, cure], gradients)
    np.testing.assert_allclose(evaluate(1.7, 2.4, 0.3), [0, 0, 1 / 0.3])

    gradients = pt.grad(pm.logcdf(dist, np.inf), [alpha, beta, cure])
    evaluate = pytensor.function([alpha, beta, cure], gradients)
    np.testing.assert_allclose(evaluate(1.7, 2.4, 0.3), [0, 0, 0])


def ordered_beta_reference_logp(value, mu, kappa, c0, c1):
    """Ordered beta log-density, computed independently with SciPy."""
    eta = special.logit(mu)
    p0 = special.expit(c0 - eta)
    p1 = special.expit(eta - c1)
    with np.errstate(divide="ignore"):
        interior = np.log1p(-(p0 + p1)) + stats.beta(mu * kappa, (1 - mu) * kappa).logpdf(value)
    return np.where(value == 0, np.log(p0), np.where(value == 1, np.log(p1), interior))


def test_ordered_beta_distribution():
    """Ordered beta log probabilities agree with an independent mixture reference."""
    mu, kappa, c0, c1 = 0.6, 8.0, -2.0, 1.5
    value = np.array([0.0, 0.1, 0.5, 0.9, 1.0])
    dist = OrderedBeta.dist(mu, kappa, c0, c1)

    np.testing.assert_allclose(
        pm.logp(dist, value).eval(), ordered_beta_reference_logp(value, mu, kappa, c0, c1)
    )
    assert np.isneginf(pm.logp(dist, [-0.1, 1.1]).eval()).all()
    assert_unit_interval_normalization(dist)
    with pytest.raises(Exception, match="c0 < c1"):
        pm.logp(OrderedBeta.dist(mu, kappa, c1, c0), 0.5).eval()


def test_ordered_beta_random():
    """Ordered beta random draws respect interior and boundary probabilities."""
    mu, kappa, c0, c1 = 0.6, 8.0, -2.0, 1.5
    draws = pm.draw(OrderedBeta.dist(mu, kappa, c0, c1, size=20000), random_seed=42)
    eta = special.logit(mu)
    assert ((draws >= 0) & (draws <= 1)).all()
    assert (draws == 0).mean() == pytest.approx(special.expit(c0 - eta), abs=0.01)
    assert (draws == 1).mean() == pytest.approx(special.expit(eta - c1), abs=0.01)
    interior = draws[(draws > 0) & (draws < 1)]
    assert interior.mean() == pytest.approx(mu, abs=0.01)

    vector = pm.draw(OrderedBeta.dist([0.2, 0.8], kappa, c0, c1), draws=1000, random_seed=42)
    assert vector.shape == (1000, 2)
    assert vector[:, 0].mean() < vector[:, 1].mean()


@pytest.mark.parametrize("coi", [0.0, 0.3, 1.0])
def test_zero_one_inflated_beta_distribution(coi):
    """Zero-one-inflated beta log probabilities match the independent reference."""
    mu, kappa, zoi = 0.6, 8.0, 0.25
    value = np.array([0.0, 0.1, 0.5, 0.9, 1.0])
    dist = ZeroOneInflatedBeta.dist(mu, kappa, zoi, coi)

    # The endpoints carry point masses and the remaining mass weights the beta density.
    beta = stats.beta(mu * kappa, (1 - mu) * kappa)
    with np.errstate(divide="ignore"):
        expected = np.r_[
            np.log(zoi * (1 - coi)),
            np.log1p(-zoi) + beta.logpdf(value[1:-1]),
            np.log(zoi * coi),
        ]

    np.testing.assert_allclose(pm.logp(dist, value).eval(), expected)
    assert np.isneginf(pm.logp(dist, [-0.1, 1.1]).eval()).all()
    assert_unit_interval_normalization(dist)


@pytest.mark.parametrize("coi", [0.0, 0.3, 1.0])
def test_zero_one_inflated_beta_random(coi):
    """Zero-one-inflated beta draws reproduce the specified endpoint probabilities."""
    mu, kappa, zoi = 0.6, 8.0, 0.25
    draws = pm.draw(ZeroOneInflatedBeta.dist(mu, kappa, zoi, coi, size=20000), random_seed=42)
    assert ((draws >= 0) & (draws <= 1)).all()
    assert (draws == 0).mean() == pytest.approx(zoi * (1 - coi), abs=0.01)
    assert (draws == 1).mean() == pytest.approx(zoi * coi, abs=0.01)
    interior = draws[(draws > 0) & (draws < 1)]
    assert interior.mean() == pytest.approx(mu, abs=0.01)

    dist = ZeroOneInflatedBeta.dist(mu, kappa, [0.0, 1.0], coi)
    vector = pm.draw(dist, draws=100, random_seed=42)
    assert vector.shape == (100, 2)
    assert ((vector[:, 0] > 0) & (vector[:, 0] < 1)).all()
    assert np.isin(vector[:, 1], [0, 1]).all()


@pytest.mark.parametrize("distribution", [OrderedBeta, ZeroOneInflatedBeta])
@pytest.mark.parametrize("value", [0.0, 0.5, 1.0])
def test_bounded_beta_gradients_at_boundaries(distribution, value):
    # The interior beta density is not evaluated at the boundaries,
    # so it must not leak infinite or undefined gradients there.
    """Boundary observations have finite gradients for supported beta mixtures."""
    mu, kappa, a, b = pt.scalars("mu", "kappa", "a", "b")
    dist = distribution.dist(mu, kappa, a, b)
    gradients = pt.grad(pm.logp(dist, value), [mu, kappa, a, b])
    evaluate = pytensor.function([mu, kappa, a, b], gradients)
    # (c0, c1) for OrderedBeta and (zoi, coi) for ZeroOneInflatedBeta
    params = (0.4, 6.0, -1.0, 1.0) if distribution is OrderedBeta else (0.4, 6.0, 0.3, 0.6)
    assert np.isfinite(evaluate(*params)).all()


@pytest.mark.parametrize(
    "distribution, parameters, reference",
    [
        (pm.Weibull, {"alpha": 1.7, "beta": 2.4}, stats.weibull_min(c=1.7, scale=2.4)),
        (pm.Exponential, {"lam": 0.8}, stats.expon(scale=1 / 0.8)),
        (pm.Gamma, {"mu": 2.0, "sigma": 1.0}, stats.gamma(a=4, scale=0.5)),
        (pm.LogNormal, {"mu": 0.5, "sigma": 0.7}, stats.lognorm(s=0.7, scale=np.exp(0.5))),
        (LogLogistic, {"mu": 0.5, "alpha": 0.7}, stats.fisk(c=1 / 0.7, scale=np.exp(0.5))),
    ],
)
def test_cure_distribution(distribution, parameters, reference):
    """Generic cure wrappers correctly implement mixture probability calculations."""
    cured_distribution = make_cure_distribution(distribution)
    dist = cured_distribution.dist(**parameters, cure=0.3)
    time = np.array([0.1, 1.0, 10.0])
    np.testing.assert_allclose(pm.logp(dist, time).eval(), np.log(0.7) + reference.logpdf(time))
    np.testing.assert_allclose(pm.logcdf(dist, time).eval(), np.log(0.7) + reference.logcdf(time))
    assert pm.logp(dist, np.inf).eval() == pytest.approx(np.log(0.3))
    assert pm.logcdf(dist, np.inf).eval() == 0
    assert np.isneginf(pm.logp(dist, -np.inf).eval())
    assert np.isneginf(pm.logcdf(dist, -np.inf).eval())
    assert np.isfinite(support_point(dist).eval())

    with pm.Model() as model:
        cured_distribution("time", **parameters, cure=0.3, observed=time)
    assert np.isfinite(model.compile_logp()(model.initial_point()))

    draws = pm.draw(dist, draws=10000, random_seed=42)
    assert np.isinf(draws).mean() == pytest.approx(0.3, abs=0.02)
    np.testing.assert_allclose(
        np.quantile(draws[np.isfinite(draws)], [0.25, 0.5, 0.75]),
        reference.ppf([0.25, 0.5, 0.75]),
        rtol=0.05,
    )


@pytest.mark.parametrize(
    ("distribution", "reference_distribution", "parameter_names"),
    [
        (pm.Exponential, pz.Exponential, ("lam",)),
        (pm.Weibull, pz.Weibull, ("alpha", "beta")),
    ],
)
def test_competing_risks_distribution(distribution, reference_distribution, parameter_names):
    """Competing-risk likelihoods match independent cause-specific calculations."""
    dist = make_competing_risks_distribution(distribution)
    value = np.array([1.0, 2.0, 3.0])
    status = np.array([0, 1, 0])
    cause = np.array([1, 0, 2])
    parameter_grid = 1 + np.arange(value.size * 2).reshape(value.size, 2)

    with pm.Model() as model:
        parameters = {
            name: pm.Normal(name, mu=parameter_grid + index / 2, sigma=0.1)
            for index, name in enumerate(parameter_names)
        }
        status_data = pm.Data("status", status)
        cause_data = pm.Data("cause", cause)
        dist("y", status=status_data, cause=cause_data, observed=value, **parameters)

    point = model.initial_point()
    logp = model.compile_logp(vars=[model["y"]])(point)
    parameters = {name: point[name] for name in parameter_names}

    n_causes = next(iter(parameters.values())).shape[-1]
    reference_dists = [
        [
            reference_distribution(
                **{name: values[row, cause] for name, values in parameters.items()}
            )
            for cause in range(n_causes)
        ]
        for row in range(value.size)
    ]

    log_density = np.array(
        [
            [reference_dist.logpdf(time) for reference_dist in row]
            for time, row in zip(value, reference_dists)
        ]
    )
    log_survival = np.array(
        [
            [reference_dist.logsf(time) for reference_dist in row]
            for time, row in zip(value, reference_dists)
        ]
    )

    cause_index = np.maximum(cause - 1, 0)
    rows = np.arange(value.size)
    total_log_survival = log_survival.sum(axis=-1)
    event_logp = (
        log_density[rows, cause_index] + total_log_survival - log_survival[rows, cause_index]
    )
    expected = np.where(status == 0, event_logp, total_log_survival).sum()
    assert np.isclose(logp, expected)


@pytest.mark.parametrize(
    ("distribution", "parameters", "values", "weights"),
    [
        (pm.Normal, {"mu": 0.5, "sigma": 0.3}, [-2, -1, 0, 1, 2], [0.5, 1, 3.2, 4.5, 1]),
        (pm.Exponential, {"lam": 2.0}, [1, 1, 4], [1, 2.5, 2.5]),
        # Bambi passes 'mu' and 'sigma', which are not the first arguments of pm.Gamma
        (pm.Gamma, {"mu": 2.0, "sigma": 1.0}, [0.5, 1.5, 3.0], [1, 2, 0.5]),
        # 'sigma' in pm.StudentT and 'nu' in pm.ExGaussian are keyword-only arguments
        (pm.StudentT, {"nu": 4.0, "mu": 0.5, "sigma": 2.0}, [-3, 0.5, 4], [1, 2, 0.5]),
        (pm.ExGaussian, {"mu": 1.0, "sigma": 0.5, "nu": 2.0}, [0.5, 2.0, 6.0], [1, 2, 0.5]),
    ],
)
def test_weighted_distribution(distribution, parameters, values, weights):
    """Weighting a response scales the pointwise log-likelihood contribution."""
    weighted_dist = make_weighted_distribution(distribution)
    actual = pm.logp(weighted_dist.dist(**parameters, weights=weights), values).eval()
    expected = pm.logp(distribution.dist(**parameters), values).eval()
    np.testing.assert_allclose(actual, np.asarray(weights) * expected)

    draws = pm.draw(weighted_dist.dist(**parameters), draws=10, random_seed=1234)
    reference = pm.draw(distribution.dist(**parameters), draws=10, random_seed=1234)
    np.testing.assert_allclose(draws, reference)


def test_weighted_ordered_beta_logp():
    """Weighted ordered-beta likelihood contributions scale pointwise log probabilities."""
    parameters = {"mu": 0.6, "kappa": 8.0, "c0": -2.0, "c1": 1.5}
    values = np.array([0.0, 0.2, 0.7, 1.0])
    weights = np.array([0.5, 1.0, 2.0, 3.0])
    dist = make_weighted_distribution(OrderedBeta).dist(**parameters, weights=weights)
    expected = ordered_beta_reference_logp(values, **parameters)
    np.testing.assert_allclose(pm.logp(dist, values).eval(), weights * expected)


@pytest.mark.parametrize(
    ("dist", "parameters", "reference"),
    [
        (pm.Exponential, {"lam": [2.0, 1.0]}, stats.expon(scale=[0.5, 1.0])),
        (
            pm.Weibull,
            {"alpha": [3.0, 0.7], "beta": [20.0, 10.0]},
            stats.weibull_min(c=[3.0, 0.7], scale=[20.0, 10.0]),
        ),
        (pm.LogNormal, {"mu": [0.0, 0.0], "sigma": [1.0, 1.0]}, stats.lognorm(s=[1.0, 1.0])),
        # Gamma with shape one is exponential, whose log survival stays finite in this tail.
        (pm.Gamma, {"mu": [0.5, 1.0], "sigma": [0.5, 1.0]}, stats.expon(scale=[0.5, 1.0])),
        (pm.Wald, {"mu": [1.0, 1.0], "lam": [1.0, 1.0]}, stats.invgauss(mu=[1.0, 1.0])),
    ],
)
def test_competing_risks_logp_is_stable_in_the_upper_tail(dist, parameters, reference):
    """Extreme event and censoring times retain their pointwise log probabilities."""
    time = 1000.0
    values = [np.tile(value, (2, 1)) for value in parameters.values()]
    logp = make_competing_risks_logp(dist, list(parameters))(
        np.array([time, time]), *values, status=np.array([0, 1]), cause=np.array([1, 0])
    )
    actual = pytensor.function([], logp, mode="FAST_COMPILE")()

    # An event needs the first cause's density and the other's survival. Both survive censoring.
    survival = reference.logsf(time)
    expected = [reference.logpdf(time)[0] + survival[1], survival.sum()]
    np.testing.assert_allclose(actual, expected, rtol=1e-6)


@pytest.mark.parametrize(
    ("dist", "parameter_names", "parameters", "reference_logsf"),
    [
        (pm.Exponential, ["lam"], (0.7,), lambda value: stats.expon.logsf(value, scale=1 / 0.7)),
        (
            pm.Weibull,
            ["alpha", "beta"],
            (0.7, 3.0),
            lambda value: stats.weibull_min.logsf(value, c=0.7, scale=3.0),
        ),
        (
            pm.LogNormal,
            ["mu", "sigma"],
            (0.2, 0.7),
            lambda value: stats.lognorm.logsf(value, s=0.7, scale=np.exp(0.2)),
        ),
        (
            pm.Gamma,
            ["mu", "sigma"],
            (2.0, 1.0),
            lambda value: stats.gamma.logsf(value, a=4.0, scale=0.5),
        ),
        (
            pm.Wald,
            ["mu", "lam"],
            (2.0, 3.0),
            lambda value: stats.invgauss.logsf(value, mu=2 / 3, scale=3.0),
        ),
    ],
)
def test_competing_risks_logccdf_matches_scipy(dist, parameter_names, parameters, reference_logsf):
    """Competing-risk survival probabilities agree with the SciPy reference."""
    value = np.array([0.1, 1.0, 10.0, 100.0])
    parameter_tensors = tuple(np.array([[parameter]]) for parameter in parameters)
    base_dist = dist.dist(**dict(zip(parameter_names, parameter_tensors, strict=True)))
    logccdf = _compute_logccdf(dist, base_dist, pt.shape_padright(value), parameter_tensors)
    actual = pytensor.function([], logccdf, mode="FAST_COMPILE")()[:, 0]
    np.testing.assert_allclose(actual, reference_logsf(value), rtol=1e-6, atol=1e-6)


def test_unknown_distribution_name():
    """Unknown distribution names raise an explicit lookup error."""
    with pytest.raises(ValueError, match="NoSuchDistribution.*was not found in PyMC"):
        get_distribution("NoSuchDistribution")


def test_distribution_callable_is_returned_directly():
    """Custom distribution callables are returned without modification."""
    assert get_distribution(pm.Normal) is pm.Normal


def test_loglogistic_support_point_with_explicit_size():
    """Log-logistic support points respect an explicitly requested size."""
    dist = LogLogistic.dist(mu=np.log([2.0, 3.0]), alpha=1.5, size=(3, 2))

    np.testing.assert_allclose(support_point(dist).eval(), [[2.0, 3.0]] * 3)


def test_cure_support_point_with_explicit_size():
    """Mixture-cure support points have finite values and the expected shape."""
    dist = CureWeibull.dist(alpha=1.0, beta=np.array([2.0, 3.0]), cure=0.2, size=(3, 2))

    np.testing.assert_allclose(support_point(dist).eval(), [[2.0, 3.0]] * 3)


def test_get_distribution_from_prior_prefers_custom_distribution():
    """A supplied callable takes precedence over a distribution's registered name."""
    from types import SimpleNamespace

    from bambi.backend.pymc.utils import get_distribution_from_prior

    def custom_distribution(*args, **kwargs):
        return None

    prior = SimpleNamespace(name="UnknownDistribution", dist=custom_distribution)
    assert get_distribution_from_prior(prior) is custom_distribution


def test_get_distribution_from_likelihood_resolves_builtin_name():
    """Likelihood distribution lookup reuses the standard PyMC distribution registry."""
    from types import SimpleNamespace

    from bambi.backend.pymc.utils import get_distribution_from_likelihood

    likelihood = SimpleNamespace(name="Normal", dist=None)
    assert get_distribution_from_likelihood(likelihood) is pm.Normal


def test_horseshoe_registers_hierarchy_and_coefficient_dimensions():
    """The horseshoe helper creates global, local, and raw variables with named dimensions."""
    from bambi.backend.pymc.utils import horseshoe

    with pm.Model(coords={"coefficient": ["a", "b", "c"]}) as model:
        result = horseshoe("beta", dims="coefficient")

    assert result.name == "beta"
    assert {"beta_tau", "beta_lam", "beta_raw", "beta"} <= set(model.named_vars)
    assert model.named_vars_to_dims["beta_lam"] == ("coefficient",)
    assert model.named_vars_to_dims["beta_raw"] == ("coefficient",)
    assert model.named_vars_to_dims["beta"] == ("coefficient",)


def test_horseshoe_explicit_global_args_remain_scalar():
    """Explicit global Horseshoe/RegularizedHorseshoe args keep scalar global scale shapes."""
    import pandas as pd

    import bambi as bmb

    rng = np.random.default_rng(0)
    data = pd.DataFrame(rng.normal(size=(30, 4)), columns=["y", "x1", "x2", "x3"])
    term = "c(x1, x2, x3)"

    model_hs = bmb.Model(
        f"y ~ {term}", data, priors={term: bmb.Prior("Horseshoe", tau_nu=3, lam_nu=1)}
    )
    model_hs.build()
    assert tuple(model_hs.backend.model[f"{term}_tau"].shape.eval()) == ()
    assert tuple(model_hs.backend.model[f"{term}_lam"].shape.eval()) == (3,)

    model_rhs = bmb.Model(
        f"y ~ {term}",
        data,
        priors={
            term: bmb.Prior("RegularizedHorseshoe", tau_nu=3, tau_sigma=1, slab_nu=4, slab_scale=2)
        },
    )
    model_rhs.build()
    assert tuple(model_rhs.backend.model[f"{term}_tau"].shape.eval()) == ()
    assert tuple(model_rhs.backend.model[f"{term}_c2_raw"].shape.eval()) == ()
    assert tuple(model_rhs.backend.model[f"{term}_lam"].shape.eval()) == (3,)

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

from bambi.backend.pymc.transform import transforms_registry
from bambi.backend.pymc.utils import (
    CureWeibull,
    LogLogistic,
    OrderedBeta,
    ZeroOneInflatedBeta,
    make_competing_risks_distribution,
    make_cure_distribution,
)
from bambi.defaults.families import get_builtin_family
from tests.helpers import ordered_beta_reference_logp, zero_one_inflated_beta_reference_logp


def assert_unit_interval_normalization(dist):
    value = pt.scalar("value")
    logp = pytensor.function([value], pm.logp(dist, value))
    interior, _ = integrate.quad(lambda x: np.exp(logp(x)), 0, 1)
    total = np.exp(logp(0.0)) + np.exp(logp(1.0)) + interior
    np.testing.assert_allclose(total, 1, rtol=1e-6)


def test_loglogistic_distribution():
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
    dist = CureWeibull.dist(1.7, [1.0, 2.0], cure=[0.0, 1.0])
    draws = pm.draw(dist, draws=10, random_seed=42, mode="NUMBA")
    assert draws.shape == (10, 2)
    assert np.isfinite(draws[:, 0]).all()
    assert np.isinf(draws[:, 1]).all()
    assert np.unique(draws[:, 0]).size == 10


def test_cure_distribution_resize():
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
    alpha, beta, cure = pt.scalars("alpha", "beta", "cure")
    dist = CureWeibull.dist(alpha=alpha, beta=beta, cure=cure)
    gradients = pt.grad(pm.logp(dist, np.inf), [alpha, beta, cure])
    evaluate = pytensor.function([alpha, beta, cure], gradients)
    np.testing.assert_allclose(evaluate(1.7, 2.4, 0.3), [0, 0, 1 / 0.3])

    gradients = pt.grad(pm.logcdf(dist, np.inf), [alpha, beta, cure])
    evaluate = pytensor.function([alpha, beta, cure], gradients)
    np.testing.assert_allclose(evaluate(1.7, 2.4, 0.3), [0, 0, 0])


def test_ordered_beta_distribution():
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
    mu, kappa, zoi = 0.6, 8.0, 0.25
    value = np.array([0.0, 0.1, 0.5, 0.9, 1.0])
    dist = ZeroOneInflatedBeta.dist(mu, kappa, zoi, coi)

    with np.errstate(divide="ignore"):
        np.testing.assert_allclose(
            pm.logp(dist, value).eval(),
            zero_one_inflated_beta_reference_logp(value, mu, kappa, zoi, coi),
        )
    assert np.isneginf(pm.logp(dist, [-0.1, 1.1]).eval()).all()
    assert_unit_interval_normalization(dist)


@pytest.mark.parametrize("coi", [0.0, 0.3, 1.0])
def test_zero_one_inflated_beta_random(coi):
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
    mu, kappa, a, b = pt.scalars("mu", "kappa", "a", "b")
    dist = distribution.dist(mu, kappa, a, b)
    gradients = pt.grad(pm.logp(dist, value), [mu, kappa, a, b])
    evaluate = pytensor.function([mu, kappa, a, b], gradients)
    # (c0, c1) for OrderedBeta and (zoi, coi) for ZeroOneInflatedBeta
    params = (0.4, 6.0, -1.0, 1.0) if distribution is OrderedBeta else (0.4, 6.0, 0.3, 0.6)
    assert np.isfinite(evaluate(*params)).all()


def test_ordered_beta_cutpoints_transform():
    transform = transforms_registry.get_parameter_transform(get_builtin_family("ordered_beta"))
    parameters = {"mu": pt.as_tensor(0.5), "kappa": pt.as_tensor(10.0)}
    parameters |= {"cut0": pt.as_tensor(-1.0), "logdelta": pt.as_tensor(0.0)}
    parameters = transform(parameters)
    assert set(parameters) == {"mu", "kappa", "c0", "c1"}
    assert parameters["c0"].eval() == -1
    assert parameters["c1"].eval() == pytest.approx(0)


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

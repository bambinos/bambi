import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest
from scipy import stats
from bambi.backend.pymc.transform import transforms_registry
from bambi.backend.pymc.utils import _compute_logccdf, make_competing_risks_logp
from bambi.defaults import get_builtin_family


@pytest.mark.parametrize("alpha", [0.5, 1.0, 2.5])
def test_weibull_ph_density_and_hazard_ratio(alpha):
    family = get_builtin_family("weibull_ph")
    transform = transforms_registry.get_parameter_transform(family)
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
    # The hazard ratio is exp(0.7) at every time, regardless of the shared shape.
    hazards = stats.weibull_min.pdf(time[:, None], c=alpha, scale=parameters["beta"].eval())
    hazards /= stats.weibull_min.sf(time[:, None], c=alpha, scale=parameters["beta"].eval())
    np.testing.assert_allclose(hazards[:, 2] / hazards[:, 1], np.exp(0.7))
    if alpha == 1:
        np.testing.assert_allclose(
            pm.logp(distribution, time).eval(), pm.logp(pm.Exponential.dist(lam=lam), time).eval()
        )


@pytest.mark.parametrize(
    ("dist", "parameter_names", "parameters"),
    [
        (pm.Exponential, ["lam"], (np.array([[1.0, 1.0]]),)),
        (pm.Weibull, ["alpha", "beta"], (np.array([[3.0, 0.7]]), np.array([[20.0, 10.0]]))),
        (pm.LogNormal, ["mu", "sigma"], (np.array([[0.0, 0.0]]), np.array([[1.0, 1.0]]))),
        (pm.Gamma, ["mu", "sigma"], (np.array([[1.0, 1.0]]), np.array([[1.0, 1.0]]))),
        (pm.Wald, ["mu", "lam"], (np.array([[1.0, 1.0]]), np.array([[1.0, 1.0]]))),
    ],
)
def test_competing_risks_logp_is_stable_in_the_upper_tail(dist, parameter_names, parameters):
    logp = make_competing_risks_logp(dist, parameter_names)(
        np.array([1000.0]),
        *parameters,
        status=np.array([1]),
        cause=np.array([1]),
    )
    assert np.isfinite(pytensor.function([], logp, mode="FAST_COMPILE")()).all()


@pytest.mark.parametrize(
    ("dist", "parameter_names", "parameters", "reference_logsf"),
    [
        (
            pm.Exponential,
            ["lam"],
            (0.7,),
            lambda value: stats.expon.logsf(value, scale=1 / 0.7),
        ),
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
    value = np.array([0.1, 1.0, 10.0, 100.0])
    parameter_tensors = tuple(np.array([[parameter]]) for parameter in parameters)
    base_dist = dist.dist(**dict(zip(parameter_names, parameter_tensors, strict=True)))
    logccdf = _compute_logccdf(dist, base_dist, pt.shape_padright(value), parameter_tensors)
    actual = pytensor.function([], logccdf, mode="FAST_COMPILE")()[:, 0]

    np.testing.assert_allclose(actual, reference_logsf(value), rtol=1e-6, atol=1e-6)

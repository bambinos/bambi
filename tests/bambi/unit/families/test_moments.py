import numpy as np
import pymc as pm
import pytest
import xarray as xr
from bambi.backend.pymc.transform import transforms_registry
from bambi.backend.pymc.utils import get_distribution_from_likelihood
from bambi.defaults import get_builtin_family

MOMENTS_CASES = {
    "asymmetriclaplace": {"mu": 1.0, "b": 1.5, "kappa": 2.0},
    "bernoulli": {"p": 0.3},
    "beta": {"mu": 0.3, "kappa": 5.0},
    "beta_binomial": {"mu": 0.3, "kappa": 5.0, "n": 10.0},
    "binomial": {"p": 0.3, "n": 10.0},
    "exgaussian": {"mu": 1.0, "sigma": 0.5, "nu": 2.0},
    "exponential": {"mu": 2.0},
    "gamma": {"mu": 2.0, "alpha": 3.0},
    "gaussian": {"mu": 1.0, "sigma": 2.0},
    "hurdle_gamma": {"mu": 2.0, "alpha": 3.0, "psi": 0.7},
    "hurdle_lognormal": {"mu": 0.5, "sigma": 0.4, "psi": 0.7},
    "hurdle_negativebinomial": {"mu": 2.0, "alpha": 3.0, "psi": 0.7},
    "hurdle_poisson": {"mu": 2.0, "psi": 0.7},
    "laplace": {"mu": 1.0, "b": 1.5},
    "loglogistic": {"mu": 0.5, "alpha": 0.2},
    "lognormal": {"mu": 0.5, "sigma": 0.4},
    "negativebinomial": {"mu": 2.0, "alpha": 3.0},
    "ordered_beta": {"mu": 0.6, "kappa": 5.0, "cut0": -1.0, "logdelta": 0.5},
    "poisson": {"mu": 2.0},
    "t": {"mu": 1.0, "sigma": 2.0, "nu": 10.0},
    "wald": {"mu": 2.0, "lam": 4.0},
    "weibull": {"mu": 2.0, "alpha": 3.0},
    "weibull_ph": {"lam": 0.5, "alpha": 2.0},
    "zero_inflated_binomial": {"p": 0.3, "psi": 0.7, "n": 10.0},
    "zero_inflated_negativebinomial": {"mu": 2.0, "alpha": 3.0, "psi": 0.7},
    "zero_inflated_poisson": {"mu": 2.0, "psi": 0.7},
    "zero_one_inflated_beta": {"mu": 0.4, "kappa": 5.0, "zoi": 0.2, "coi": 0.3},
}


@pytest.mark.parametrize("family_name", MOMENTS_CASES)
def test_moments_match_response_distribution(family_name):
    """The moments match the ones of draws from the PyMC distribution used in the likelihood"""
    values = MOMENTS_CASES[family_name]
    family = get_builtin_family(family_name)

    mean, variance = family.moments({k: xr.DataArray(v) for k, v in values.items()})

    kwargs = {k: np.asarray(v) for k, v in values.items() if k != "n"}
    transform = transforms_registry.get_parameter_transform(family)
    if transform is not None:
        kwargs = transform(kwargs)
    if "n" in values:
        kwargs["n"] = values["n"]
    dist = get_distribution_from_likelihood(family.likelihood).dist(**kwargs, size=200_000)
    draws = pm.draw(dist, random_seed=1061)

    assert np.isclose(float(mean), draws.mean(), rtol=0.02, atol=0.01)
    assert np.isclose(float(variance), draws.var(), rtol=0.05)


@pytest.mark.parametrize(
    "family_name",
    [
        "acat",
        "categorical",
        "cratio",
        "cumulative",
        "osm",
        "sratio",
        "multinomial",
        "dirichlet_multinomial",
        "cure_exponential",
        "cure_gamma",
        "cure_lognormal",
        "cure_loglogistic",
        "cure_weibull",
        "cure_weibull_ph",
    ],
)
def test_moments_not_defined(family_name):
    family = get_builtin_family(family_name)
    with pytest.raises(NotImplementedError, match="not"):
        family.moments({})


def test_ordered_beta_moments_handle_extreme_cutpoints():
    coordinates = {"__obs__": ["low", "high"]}
    cut0 = xr.DataArray([-1000.0, 1000.0], coords=coordinates)
    params = {
        "mu": xr.full_like(cut0, 0.5),
        "kappa": xr.DataArray(5.0),
        "cut0": cut0,
        "logdelta": xr.DataArray(0.0),
    }

    with np.errstate(over="raise"):
        mean, variance = get_builtin_family("ordered_beta").moments(params)

    xr.testing.assert_identical(mean, xr.DataArray([1.0, 0.0], coords=coordinates))
    xr.testing.assert_identical(variance, xr.DataArray([0.0, 0.0], coords=coordinates))


def test_vonmises_circular_variance():
    family = get_builtin_family("vonmises")
    kappa = xr.DataArray([0.5, 2.0, 50.0, 1e4])
    mean, variance = family.moments({"mu": xr.DataArray(0.3), "kappa": kappa})
    assert float(mean) == 0.3
    # Circular variance of the von Mises distribution, 1 - I1(kappa) / I0(kappa)
    from scipy.special import i0, i1

    np.testing.assert_allclose(variance[:3], 1 - i1(kappa[:3]) / i0(kappa[:3]))
    # Stays finite for very concentrated distributions
    assert np.all(np.isfinite(variance)) and 0 < float(variance[-1]) < 1e-3

    # Monte Carlo check against the circular variance of PyMC draws
    draws = pm.draw(pm.VonMises.dist(mu=0.3, kappa=2.0, size=200_000), random_seed=1061)
    mc_variance = 1 - np.abs(np.mean(np.exp(1j * draws)))
    assert np.isclose(float(variance[1]), mc_variance, rtol=0.02)


def test_loglogistic_infinite_variance():
    family = get_builtin_family("loglogistic")
    params = {"mu": xr.DataArray(0.0), "alpha": xr.DataArray([0.25, 0.75, 1.5], dims="draw")}
    with pytest.warns(UserWarning, match="alpha"):
        mean, variance = family.moments(params)
    assert np.isfinite(variance[0]) and np.isinf(variance[1:]).all()
    assert np.isfinite(mean[:2]).all() and np.isinf(mean[2])

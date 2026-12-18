import numpy as np
import pytest
import xarray as xr
from arviz_stats import bayesian_r2, residual_r2
from scipy.special import expit, i0, i1

import bambi as bmb


def make_idata(posterior_vars, observed=None):
    """Build a DataTree with fixed posterior draws and optional observed data.

    Posterior arrays use (chain, draw) or (chain, draw, observation) dimensions.
    """
    data_vars = {}
    for name, values in posterior_vars.items():
        dims = ("chain", "draw", "__obs__")[: np.ndim(values)]
        data_vars[name] = (dims, np.asarray(values, dtype=float))
    groups = {"posterior": xr.Dataset(data_vars)}
    if observed is not None:
        groups["observed_data"] = xr.Dataset(
            {name: ("__obs__", np.asarray(values)) for name, values in observed.items()}
        )
    return xr.DataTree.from_dict(groups)


def manual_bayesian_r2(mean, variance):
    """Compute Bayesian R^2 from posterior means and observation variances."""
    variance = np.broadcast_to(variance, mean.shape).reshape(-1, mean.shape[-1])
    mean = mean.reshape(-1, mean.shape[-1])
    var_mean = np.var(mean, axis=1, ddof=1)
    return var_mean / (var_mean + variance.mean(axis=1))


def linear_predictor(data, shape=(2, 5)):
    """Return coefficient draws and their linear predictor for a model with one slope."""
    rng = np.random.default_rng(42)
    intercept = rng.normal(scale=0.3, size=shape)
    slope = rng.normal(scale=0.5, size=shape)
    eta = intercept[..., None] + slope[..., None] * data["x"].to_numpy()
    return {"Intercept": intercept, "x": slope}, eta


def test_r2_vonmises_constructed(r2_data):
    """Test von Mises R^2 uses the circular variance of the likelihood."""
    angles = np.arctan2(np.sin(r2_data["y"]), np.cos(r2_data["y"]))
    model = bmb.Model("angle ~ x", r2_data.assign(angle=angles), family="vonmises")
    model.build()
    coefs, mu = linear_predictor(r2_data)
    rng = np.random.default_rng(5)
    kappa = rng.uniform(0.5, 5, size=(2, 5))
    idata = make_idata({**coefs, "kappa": kappa})

    circ_var = 1 - i1(kappa) / i0(kappa)
    expected = bayesian_r2(
        make_idata({"mu": mu, "variance": circ_var}),
        pred_mean="mu",
        scale="variance",
        scale_kind="var",
        circular=True,
        summary=False,
    )
    np.testing.assert_allclose(model.r2_score(idata, summary=False), expected)


def test_r2_gaussian_constructed(r2_data):
    """Test Gaussian R^2 matches its analytic variance and ArviZ."""
    model = bmb.Model("y ~ x", r2_data)
    model.build()
    coefs, mu = linear_predictor(r2_data)
    rng = np.random.default_rng(0)
    sigma = rng.uniform(0.5, 2, size=(2, 5))
    idata = make_idata({**coefs, "mu": mu, "sigma": sigma}, observed={"y": r2_data["y"]})

    r2_draws = model.r2_score(idata, summary=False)
    expected = manual_bayesian_r2(mu, sigma[..., np.newaxis] ** 2)
    np.testing.assert_allclose(r2_draws, expected)
    # Independently confirm the raw draws and summary against ArviZ.
    np.testing.assert_allclose(
        r2_draws, bayesian_r2(idata, pred_mean="mu", scale="sigma", summary=False)
    )
    assert model.r2_score(idata) == bayesian_r2(idata, pred_mean="mu", scale="sigma")


def test_r2_uses_parameter_aliases(r2_data):
    """Test R^2 resolves aliases for distributional parameters."""
    model = bmb.Model("y ~ x", r2_data)
    model.set_alias({"mu": "location", "sigma": "scale"})
    model.build()
    coefs, mu = linear_predictor(r2_data)
    rng = np.random.default_rng(0)
    sigma = rng.uniform(0.5, 2, size=(2, 5))
    idata = make_idata({**coefs, "scale": sigma})

    np.testing.assert_allclose(
        model.r2_score(idata, summary=False), manual_bayesian_r2(mu, sigma[..., np.newaxis] ** 2)
    )


def test_r2_distributional_scale_varies_by_observation(r2_data):
    """Test Gaussian R^2 supports an observation-specific residual scale."""
    model = bmb.Model(bmb.Formula("y ~ x", "sigma ~ x"), r2_data)
    model.build()
    coefs, mu = linear_predictor(r2_data)
    rng = np.random.default_rng(2)
    intercept = rng.normal(scale=0.3, size=(2, 5))
    slope = rng.normal(scale=0.3, size=(2, 5))
    sigma = np.exp(intercept[..., None] + slope[..., None] * r2_data["x"].to_numpy())
    idata = make_idata({**coefs, "sigma_Intercept": intercept, "sigma_x": slope})

    np.testing.assert_allclose(
        model.r2_score(idata, summary=False), manual_bayesian_r2(mu, sigma**2)
    )


def test_r2_constant_scale_not_in_posterior(r2_data):
    """Test Gaussian R^2 uses a fixed scale omitted from posterior draws."""
    model = bmb.Model("y ~ x", r2_data, priors={"sigma": 2})
    model.build()
    coefs, mu = linear_predictor(r2_data)
    idata = make_idata(coefs)

    np.testing.assert_allclose(
        model.r2_score(idata, summary=False), manual_bayesian_r2(mu, np.full_like(mu, 4))
    )


def test_r2_bernoulli_constructed(r2_data):
    """Test Bernoulli R^2 uses p(1 - p) as observation variance."""
    model = bmb.Model("binary ~ x", r2_data, family="bernoulli")
    model.build()
    coefs, eta = linear_predictor(r2_data)
    p = expit(eta)
    idata = make_idata({**coefs, "p": p})

    r2_draws = model.r2_score(idata, summary=False)
    np.testing.assert_allclose(r2_draws, manual_bayesian_r2(p, p * (1 - p)))
    # ArviZ uses the same Bernoulli variance when 'scale=None'
    np.testing.assert_allclose(
        r2_draws, bayesian_r2(idata, pred_mean="p", scale=None, summary=False)
    )


def test_r2_binomial_uses_trials(r2_data):
    """Test binomial R^2 accounts for observation-specific trial counts."""
    model = bmb.Model("p(successes, trials) ~ x", r2_data, family="binomial")
    model.build()
    coefs, eta = linear_predictor(r2_data)
    p = expit(eta)
    idata = make_idata(coefs)

    n = r2_data["trials"].to_numpy(dtype=float)
    expected = manual_bayesian_r2(n * p, n * p * (1 - p))
    np.testing.assert_allclose(model.r2_score(idata, summary=False), expected)


def test_r2_negativebinomial_constructed(r2_data):
    """Test negative-binomial R^2 uses its mean-dependent variance."""
    model = bmb.Model("count ~ x", r2_data, family="negativebinomial")
    model.build()
    coefs, eta = linear_predictor(r2_data)
    rng = np.random.default_rng(5)
    mu = np.exp(eta)
    alpha = rng.uniform(1, 5, size=(2, 5))
    idata = make_idata({**coefs, "alpha": alpha})

    expected = manual_bayesian_r2(mu, mu + mu**2 / alpha[..., np.newaxis])
    np.testing.assert_allclose(model.r2_score(idata, summary=False), expected)


def test_r2_poisson_constructed(r2_data):
    """Test Poisson R^2 uses its mean as observation variance."""
    model = bmb.Model("count ~ x", r2_data, family="poisson")
    model.build()
    coefs, eta = linear_predictor(r2_data)
    mu = np.exp(eta)
    idata = make_idata(coefs)

    np.testing.assert_allclose(model.r2_score(idata, summary=False), manual_bayesian_r2(mu, mu))


def test_r2_t_infinite_variance_falls_back_to_residual(r2_data):
    """Test Student-t R^2 falls back to residual R^2 when variance is infinite."""
    model = bmb.Model("y ~ x", r2_data, family="t")
    model.build()
    coefs, mu = linear_predictor(r2_data, shape=(1, 3))
    nu = np.array([[1.5, 3.0, 10.0]])
    idata = make_idata(
        {**coefs, "mu": mu, "sigma": np.ones((1, 3)), "nu": nu}, observed={"y": r2_data["y"]}
    )

    with pytest.warns(UserWarning, match="residual R"):
        r2_draws = model.r2_score(idata, summary=False)
    expected = residual_r2(idata, pred_mean="mu", obs_name="y", summary=False)
    np.testing.assert_allclose(r2_draws, expected)


def test_r2_t_finite_variance_is_bayesian(r2_data):
    """Test Student-t R^2 uses the finite variance when nu exceeds two."""
    model = bmb.Model("y ~ x", r2_data, family="t")
    model.build()
    coefs, mu = linear_predictor(r2_data, shape=(1, 3))
    nu = np.array([[3.0, 5.0, 10.0]])
    idata = make_idata({**coefs, "sigma": np.ones((1, 3)), "nu": nu})

    variance = np.broadcast_to((nu / (nu - 2))[..., np.newaxis], mu.shape)
    np.testing.assert_allclose(
        model.r2_score(idata, summary=False), manual_bayesian_r2(mu, variance)
    )


def test_r2_categorical_unsupported(r2_data):
    """Test categorical R^2 reports the unsupported family."""
    model = bmb.Model("category ~ x", r2_data, family="categorical")
    model.build()
    prior = model.prior_predictive(draws=2, random_seed=123)
    posterior = prior["prior"].dataset
    idata = xr.DataTree.from_dict({"posterior": posterior})

    with pytest.raises(NotImplementedError, match="'categorical' family"):
        model.r2_score(idata)


def test_r2_custom_family_unsupported(r2_data):
    """Test R^2 rejects custom families without implemented moments."""
    likelihood = bmb.Likelihood("Normal", params=["mu", "sigma"], parent="mu")
    family = bmb.Family("my_gaussian", likelihood, "identity")
    model = bmb.Model("y ~ x", r2_data, family=family, priors={"sigma": bmb.Prior("HalfNormal")})
    model.build()
    coefs, _ = linear_predictor(r2_data)
    idata = make_idata({**coefs, "sigma": np.ones((2, 5))})

    with pytest.raises(NotImplementedError, match="'my_gaussian' family"):
        model.r2_score(idata)


@pytest.mark.parametrize(
    "response", ["censored(y, status)", "truncated(y, lb=0)", "constrained(y, lb=0)"]
)
def test_r2_rejects_responses_with_observation_limits(response_data, response):
    """Test R^2 rejects censored, truncated, and constrained responses."""
    model = bmb.Model(f"{response} ~ 1", response_data)
    idata = make_idata({"mu": [[[1, 2, 3]]], "sigma": [[1]]})

    with pytest.raises(NotImplementedError, match="censored, truncated, constrained"):
        model.r2_score(idata)

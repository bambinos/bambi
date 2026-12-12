import numpy as np
import pandas as pd
import pytest
import xarray as xr
from arviz_stats import bayesian_r2, residual_r2
from scipy.special import i0, i1

import bambi as bmb
from bambi.models import prepare_data
from bambi.nonlinear import NonlinearExpression


# Data preparation
@pytest.mark.parametrize("nonlinear", [False, True])
def test_prepare_data_aligns_formulas_and_converts_categories(nonlinear):
    """Test data preparation aligns parameter formulas and converts categorical columns."""
    data = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0, 5.0],
            "x": [np.nan, 0.2, 0.3, 0.4, 0.5],
            "z": [0.0, np.nan, 0.2, 0.3, 0.4],
            "group": ["a", "b", None, "a", "b"],
            "treatment": [0, 1, 0, 1, 0],
            "unused": np.nan,
        }
    )
    original = data.copy(deep=True)

    if nonlinear:
        formula = bmb.Formula("y ~ rate*x + treatment", "rate ~ z + (1 | group)", nlpars=("rate",))
        parameters_config = {
            "mu": {
                "linear": {"formula": "treatment"},
                "nonlinear": {"expr": NonlinearExpression.parse("rate*x")},
            },
            "rate": {"linear": {"formula": "z + (1 | group)"}, "nonlinear": {"expr": None}},
        }
    else:
        formula = bmb.Formula("y ~ x + treatment", "sigma ~ z + (1 | group)")
        parameters_config = {
            "mu": {"linear": {"formula": "x + treatment"}, "nonlinear": {"expr": None}},
            "sigma": {"linear": {"formula": "z + (1 | group)"}, "nonlinear": {"expr": None}},
        }

    prepared = prepare_data(
        data,
        formula,
        parameters_config,
        categorical="treatment",
        dropna=True,
    )

    # Only rows complete across all parameter formulas are retained.
    assert prepared.index.tolist() == [3, 4]
    assert prepared.group.dtype == "category"
    assert prepared.treatment.dtype == "category"
    pd.testing.assert_frame_equal(data, original)

    with pytest.raises(ValueError, match="3 incomplete rows"):
        prepare_data(data, formula, parameters_config)


def test_prepare_data_requires_complete_rows_for_all_count_columns(response_data):
    """Test all columns of a multivariate count response are checked for missing values."""
    formula = bmb.Formula("counts(y1, y2, n=n) ~ 1")
    parameters = {"p": {"linear": {"formula": "1"}, "nonlinear": {"expr": None}}}
    data = response_data.assign(y1=[1, np.nan, 2], y2=[3, 2, np.nan], n=[np.nan, 4, 4])

    with pytest.raises(ValueError, match="does not contain any complete observation"):
        prepare_data(data, formula, parameters, dropna=True)


def test_get_covariates_includes_variables_in_nested_calls():
    """Test covariates that only appear inside nested calls or operations are found."""
    data = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "x": [1.0, 2.0, 3.0, 4.0],
            "z": [0.5, 1.0, 0.0, 2.0],
            "g": ["a", "b", "a", "b"],
        }
    )
    model = bmb.Model("y ~ np.log(x + 1) + scale(I(z**2)) + (1 | g)", data)
    assert model.get_covariates().tolist() == ["g", "x", "z"]


def test_prior_predictive_accepts_single_var_name(mocker):
    data = pd.DataFrame({"y": [1, 3, 2], "height_cm": [150, 175, 160]})
    model = bmb.Model("y ~ height_cm", data)
    model.built = True
    model.backend = mocker.Mock()

    model.prior_predictive(draws=2, var_names="height_cm", random_seed=123)
    model.prior_predictive(draws=2, random_seed=123)

    # A string selects a single variable. Omitting the argument selects all variables.
    assert model.backend.prior_predictive.call_args_list == [
        mocker.call(draws=2, var_names=["height_cm"], omit_offsets=True, random_seed=123),
        mocker.call(draws=2, var_names=None, omit_offsets=True, random_seed=123),
    ]


# Bayesian R^2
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


def test_r2_vonmises_constructed(r2_data):
    """Test von Mises R^2 uses the circular variance of the likelihood."""
    angles = np.arctan2(np.sin(r2_data["y"]), np.cos(r2_data["y"]))
    model = bmb.Model("angle ~ x", r2_data.assign(angle=angles), family="vonmises")
    rng = np.random.default_rng(5)
    mu = rng.uniform(-np.pi, np.pi, size=(2, 5, len(r2_data)))
    kappa = rng.uniform(0.5, 5, size=(2, 5))
    idata = make_idata({"mu": mu, "kappa": kappa})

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
    rng = np.random.default_rng(0)
    mu = rng.normal(size=(2, 5, len(r2_data)))
    sigma = rng.uniform(0.5, 2, size=(2, 5))
    idata = make_idata({"mu": mu, "sigma": sigma}, observed={"y": r2_data["y"]})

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
    rng = np.random.default_rng(0)
    mu = rng.normal(size=(2, 5, len(r2_data)))
    sigma = rng.uniform(0.5, 2, size=(2, 5))
    idata = make_idata({"location": mu, "scale": sigma})

    np.testing.assert_allclose(
        model.r2_score(idata, summary=False), manual_bayesian_r2(mu, sigma[..., np.newaxis] ** 2)
    )


def test_r2_distributional_scale_varies_by_observation(r2_data):
    """Test Gaussian R^2 supports an observation-specific residual scale."""
    model = bmb.Model(bmb.Formula("y ~ x", "sigma ~ x"), r2_data)
    rng = np.random.default_rng(2)
    mu = rng.normal(size=(2, 5, len(r2_data)))
    sigma = rng.uniform(0.5, 2, size=(2, 5, len(r2_data)))
    idata = make_idata({"mu": mu, "sigma": sigma})
    np.testing.assert_allclose(
        model.r2_score(idata, summary=False), manual_bayesian_r2(mu, sigma**2)
    )


def test_r2_constant_scale_not_in_posterior(r2_data):
    """Test Gaussian R^2 uses a fixed scale omitted from posterior draws."""
    mu = np.random.default_rng(2).normal(size=(2, 5, len(r2_data)))
    model = bmb.Model("y ~ x", r2_data, priors={"sigma": 2})
    idata = make_idata({"mu": mu})
    np.testing.assert_allclose(
        model.r2_score(idata, summary=False), manual_bayesian_r2(mu, np.full_like(mu, 4))
    )


def test_r2_bernoulli_constructed(r2_data):
    """Test Bernoulli R^2 uses p(1 - p) as observation variance."""
    model = bmb.Model("binary ~ x", r2_data, family="bernoulli")
    p = np.random.default_rng(3).uniform(0.05, 0.95, size=(2, 5, len(r2_data)))
    idata = make_idata({"p": p})

    r2_draws = model.r2_score(idata, summary=False)
    np.testing.assert_allclose(r2_draws, manual_bayesian_r2(p, p * (1 - p)))
    # ArviZ uses the same Bernoulli variance when 'scale=None'
    np.testing.assert_allclose(
        r2_draws, bayesian_r2(idata, pred_mean="p", scale=None, summary=False)
    )


def test_r2_binomial_uses_trials(r2_data):
    """Test binomial R^2 accounts for observation-specific trial counts."""
    model = bmb.Model("p(successes, trials) ~ x", r2_data, family="binomial")
    p = np.random.default_rng(4).uniform(0.05, 0.95, size=(2, 5, len(r2_data)))
    idata = make_idata({"p": p})

    n = r2_data["trials"].to_numpy(dtype=float)
    expected = manual_bayesian_r2(n * p, n * p * (1 - p))
    np.testing.assert_allclose(model.r2_score(idata, summary=False), expected)


def test_r2_binomial_requires_original_observation_count(r2_data):
    """Test binomial R^2 rejects posterior draws with mismatched observations."""
    model = bmb.Model("p(successes, trials) ~ x", r2_data, family="binomial")
    idata = make_idata({"p": np.full((2, 5, len(r2_data) - 1), 0.5)})

    with pytest.raises(ValueError, match="posterior predictions for the original observations"):
        model.r2_score(idata, summary=False)


def test_r2_negativebinomial_constructed(r2_data):
    """Test negative-binomial R^2 uses its mean-dependent variance."""
    model = bmb.Model("count ~ x", r2_data, family="negativebinomial")
    rng = np.random.default_rng(5)
    mu = rng.uniform(0.5, 5, size=(2, 5, len(r2_data)))
    alpha = rng.uniform(1, 5, size=(2, 5))
    idata = make_idata({"mu": mu, "alpha": alpha})

    expected = manual_bayesian_r2(mu, mu + mu**2 / alpha[..., np.newaxis])
    np.testing.assert_allclose(model.r2_score(idata, summary=False), expected)


def test_r2_poisson_constructed(r2_data):
    """Test Poisson R^2 uses its mean as observation variance."""
    model = bmb.Model("count ~ x", r2_data, family="poisson")
    mu = np.random.default_rng(5).uniform(0.5, 5, size=(2, 5, len(r2_data)))
    idata = make_idata({"mu": mu})

    np.testing.assert_allclose(model.r2_score(idata, summary=False), manual_bayesian_r2(mu, mu))


def test_r2_t_infinite_variance_falls_back_to_residual(r2_data):
    """Test Student-t R^2 falls back to residual R^2 when variance is infinite."""
    model = bmb.Model("y ~ x", r2_data, family="t")
    mu = np.random.default_rng(6).normal(size=(1, 3, len(r2_data)))
    nu = np.array([[1.5, 3.0, 10.0]])
    idata = make_idata({"mu": mu, "sigma": np.ones((1, 3)), "nu": nu}, observed={"y": r2_data["y"]})

    with pytest.warns(UserWarning, match="residual R"):
        r2_draws = model.r2_score(idata, summary=False)
    expected = residual_r2(idata, pred_mean="mu", obs_name="y", summary=False)
    np.testing.assert_allclose(r2_draws, expected)


def test_r2_t_finite_variance_is_bayesian(r2_data):
    """Test Student-t R^2 uses the finite variance when nu exceeds two."""
    model = bmb.Model("y ~ x", r2_data, family="t")
    mu = np.random.default_rng(7).normal(size=(1, 3, len(r2_data)))
    nu = np.array([[3.0, 5.0, 10.0]])
    idata = make_idata({"mu": mu, "sigma": np.ones((1, 3)), "nu": nu})

    variance = np.broadcast_to((nu / (nu - 2))[..., np.newaxis], mu.shape)
    np.testing.assert_allclose(
        model.r2_score(idata, summary=False), manual_bayesian_r2(mu, variance)
    )


def test_r2_categorical_unsupported(r2_data):
    """Test categorical R^2 reports the unsupported family."""
    model = bmb.Model("category ~ x", r2_data, family="categorical")
    p = np.full((1, 2, len(r2_data), 3), 1 / 3)
    posterior = xr.Dataset({"p": (("chain", "draw", "__obs__", "category_dim"), p)})
    idata = xr.DataTree.from_dict({"posterior": posterior})
    with pytest.raises(NotImplementedError, match="'categorical' family"):
        model.r2_score(idata)


def test_r2_custom_family_unsupported(r2_data):
    """Test R^2 rejects custom families without implemented moments."""
    likelihood = bmb.Likelihood("Normal", params=["mu", "sigma"], parent="mu")
    family = bmb.Family("my_gaussian", likelihood, "identity")
    model = bmb.Model("y ~ x", r2_data, family=family, priors={"sigma": bmb.Prior("HalfNormal")})
    idata = make_idata({"mu": np.zeros((1, 2, len(r2_data))), "sigma": np.ones((1, 2))})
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

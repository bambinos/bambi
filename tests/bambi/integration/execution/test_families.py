from tests.bambi.integration.helpers import bounded_beta_model, cure_model

import pytest
import bambi as bmb

import numpy as np
import pandas as pd
import pytensor
import pymc as pm

import xarray as xr
from scipy import stats
from scipy.special import gamma
from tests.helpers import (
    assert_ip_dlogp,
    ordered_beta_reference_logp,
    zero_one_inflated_beta_reference_logp,
)


def predict_oos(model, idata, data=None):
    if data is None:
        data = model.data.head()
    return model.predict(idata, kind="response", data=data, inplace=False)


@pytest.fixture
def survival_data():
    return pd.DataFrame(
        {
            "time": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
            "x": [-1.0, 0.0, 1.0, -1.0, 0.0, 1.0],
            "status": ["none", "right", "left", "none", "right", "none"],
        }
    )


class BoundedBetaParent:
    def assert_predictions(self, model, idata):
        model.predict(idata, kind="response_params")
        model.predict(idata, kind="response")
        assert (0 < idata.posterior["mu"]).all() & (idata.posterior["mu"] < 1).all()
        y = idata.posterior_predictive["y"]
        assert ((0 <= y) & (y <= 1)).all()

        new_data = model.data.iloc[:20, :]
        model.predict(idata, kind="response_params", data=new_data)
        assert idata.predictions["mu"].shape[-1] == 20
        assert (0 < idata.predictions["mu"]).all() & (idata.predictions["mu"] < 1).all()
        model.predict(idata, kind="response", data=new_data)
        assert idata.predictions["y"].shape[-1] == 20
        assert ((0 <= idata.predictions["y"]) & (idata.predictions["y"] <= 1)).all()

    def get_parameter(self, model, idata, name):
        """Get a parameter with a trailing observation axis, wherever bambi keeps it."""
        if name in model.conditional_parameters:
            return idata.posterior[name].to_numpy()
        return idata.posterior[name].to_numpy()[..., np.newaxis]


@pytest.fixture
def cure_weibull_data():
    rng = np.random.default_rng(1234)
    x = rng.normal(size=100)
    cure = 1 / (1 + np.exp(-(-0.5 + 0.3 * x)))
    event_time = np.exp(0.3 * x) * rng.weibull(1.5, size=100)
    event_time[rng.uniform(size=100) < cure] = np.inf
    follow_up = rng.uniform(2, 8, size=100)
    time = np.minimum(event_time, follow_up)
    status = np.where(event_time > follow_up, "right", "none")
    status[time < 0.3] = "left"
    time = np.maximum(time, 0.3)
    data = pd.DataFrame({"time": time, "status": status, "x": x})
    # Keep the boundary cases used by conditional predictions and the survival plateau.
    data.loc[:3, ["time", "status", "x"]] = [
        [0.2, "none", -1.0],
        [1.0, "right", 0.0],
        [2.0, "left", 1.0],
        [1000.0, "right", 2.0],
    ]
    return data


@pytest.mark.usefixtures("mock_pymc_sample")
class TestGaussian:
    def test_intercept_only_model(self, data_crossed):
        model = bmb.Model("Y ~ 1", data_crossed)
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)
        result = predict_oos(model, idata)
        assert result.predictions["Y"].shape[-1] == 5

    def test_slope_only_model(self, data_crossed):
        model = bmb.Model("Y ~ 0 + continuous", data_crossed)
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)
        predict_oos(model, idata)

    def test_cell_means_parameterization(self, data_crossed):
        model = bmb.Model("Y ~ 0 + threecats", data_crossed)
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)
        assert list(idata.posterior.coords["threecats_dim"]) == ["a", "b", "c"]
        predict_oos(model, idata)

    def test_2_factors_saturated(self, data_crossed):
        model = bmb.Model("Y ~ threecats*fourcats", data_crossed)
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)
        assert set(idata.posterior.data_vars) == {
            "Intercept",
            "Intercept_centered",
            "threecats",
            "fourcats",
            "threecats:fourcats",
            "sigma",
        }
        assert list(idata.posterior.coords["threecats_dim_reduced"]) == ["b", "c"]
        assert list(idata.posterior.coords["fourcats_dim_reduced"]) == ["b", "c", "d"]
        assert idata.posterior["threecats:fourcats"].dims == (
            "chain",
            "draw",
            "threecats_dim_reduced",
            "fourcats_dim_reduced",
        )
        predict_oos(model, idata)

    def test_2_factors_no_intercept(self, data_crossed):
        model = bmb.Model("Y ~ 0 + threecats*fourcats", data_crossed)
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)
        assert set(idata.posterior.data_vars) == {
            "threecats",
            "fourcats",
            "threecats:fourcats",
            "sigma",
        }
        assert list(idata.posterior.coords["threecats_dim"]) == ["a", "b", "c"]
        assert list(idata.posterior.coords["fourcats_dim_reduced"]) == ["b", "c", "d"]
        assert idata.posterior["threecats:fourcats"].dims == (
            "chain",
            "draw",
            "threecats_dim_reduced",
            "fourcats_dim_reduced",
        )
        predict_oos(model, idata)

    def test_2_factors_cell_means(self, data_crossed):
        model = bmb.Model("Y ~ 0 + threecats:fourcats", data_crossed)
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)
        assert set(idata.posterior.data_vars) == {"threecats:fourcats", "sigma"}
        assert idata.posterior["threecats:fourcats"].dims == (
            "chain",
            "draw",
            "threecats_dim",
            "fourcats_dim",
        )
        assert list(idata.posterior.coords["threecats_dim"]) == ["a", "b", "c"]
        assert list(idata.posterior.coords["fourcats_dim"]) == ["a", "b", "c", "d"]
        predict_oos(model, idata)

    def test_cell_means_with_covariate(self, data_crossed):
        model = bmb.Model("Y ~ 0 + threecats + continuous", data_crossed)
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)
        assert set(idata.posterior.data_vars) == {"threecats", "continuous", "sigma"}
        assert list(idata.posterior.coords["threecats_dim"]) == ["a", "b", "c"]
        predict_oos(model, idata)

    def test_group_specific_categorical_interaction(self, data_crossed):
        model = bmb.Model("Y ~ continuous + (threecats:fourcats|site)", data_crossed)
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)
        predict_oos(model, idata)

        assert set(idata.posterior.data_vars) == {
            "Intercept",
            "Intercept_centered",
            "continuous",
            "sigma",
            "1|site_sigma",
            "threecats:fourcats|site_sigma",
            "1|site",
            "threecats:fourcats|site",
        }
        assert set(idata.posterior["threecats:fourcats|site"].coords) == {
            "chain",
            "draw",
            "site_dim",
            "threecats_dim_reduced",
            "fourcats_dim_reduced",
        }
        assert set(idata.posterior["1|site"].coords) == {"chain", "draw", "site_dim"}
        assert set(idata.posterior["1|site_sigma"].coords) == {"chain", "draw"}
        assert set(idata.posterior["threecats:fourcats|site_sigma"].coords) == {
            "chain",
            "draw",
            "threecats_dim_reduced",
            "fourcats_dim_reduced",
        }

        assert set(idata.posterior["threecats_dim_reduced"].values) == {"b", "c"}
        assert set(idata.posterior["fourcats_dim_reduced"].values) == {"b", "c", "d"}
        assert set(idata.posterior["site_dim"].values) == {"0", "1", "2", "3", "4"}

    def test_fit_include_mean(self, data_crossed):
        draws = 100
        model = bmb.Model("Y ~ continuous * threecats", data_crossed)
        idata = model.fit(tune=draws, draws=draws, chains=2, include_response_params=True)
        assert idata.posterior["mu"].shape[1:] == (draws, 120)

        # Compare with the mean obtained with `model.predict()`
        mean = idata.posterior["mu"].stack(sample=("chain", "draw")).values.mean(1)

        model.predict(idata)
        predicted_mean = idata.posterior["mu"].stack(sample=("chain", "draw")).values.mean(1)

        assert np.array_equal(mean, predicted_mean)

    def test_group_specific_splines(self):
        x_check = pd.DataFrame(
            {
                "x": [
                    82.0,
                    143.0,
                    426.0,
                    641.0,
                    1156.0,
                    986.0,
                    365.0,
                    187.0,
                    254.0,
                    550.0,
                    101.0,
                    661.0,
                    327.0,
                    119.0,
                ],
                "day": ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"] * 2,
                "y": [
                    571.0,
                    684.0,
                    1652.0,
                    2130.0,
                    2455.0,
                    1874.0,
                    1288.0,
                    1011.0,
                    1004.0,
                    1993.0,
                    593.0,
                    1986.0,
                    1503.0,
                    711.0,
                ],
            }
        )
        knots = np.array([191.0, 297.0, 512.5])

        model = bmb.Model("y ~ (bs(x, knots=knots, intercept=False, degree=1)|day)", data=x_check)
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)
        predict_oos(model, idata)

    @pytest.mark.parametrize("eta", [-20.0, 0.0, 20.0, 1000.0])
    def test_logexpm1_scale_link(self, data_n100, eta):
        model = bmb.Model(
            bmb.Formula("y1 ~ 0", "sigma ~ 1"),
            data_n100,
            link={"mu": "identity", "sigma": "logexpm1"},
        )
        model.build()
        backend = model.backend.model
        point = backend.initial_point()
        point["sigma_Intercept"] = np.asarray(eta)

        sigma = backend.compile_fn(backend["sigma"], inputs=backend.free_RVs)(point)
        np.testing.assert_allclose(sigma, np.logaddexp(0, eta))
        assert np.isfinite(backend.compile_logp()(point))
        assert np.isfinite(backend.compile_dlogp()(point)).all()


@pytest.mark.usefixtures("mock_pymc_sample")
class TestBernoulli:
    def assert_response_range(self, model, idata, group):
        y_name = model.response_term.label
        response = idata[group][y_name].to_numpy()
        assert set(np.unique(response)) == {0, 1}

    def assert_mean_range(self, idata, group):
        y_mean_name = "p"
        y_mean = idata[group][y_mean_name].to_numpy()
        assert ((0 < y_mean) & (y_mean < 1)).all()

    def test_bernoulli_empty_index(self, data_n100):
        model = bmb.Model("b1 ~ 1 + y1", data_n100, family="bernoulli")
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)
        model.predict(idata, kind="response")
        self.assert_mean_range(idata, "posterior")
        self.assert_response_range(model, idata, "posterior_predictive")

        # out of sample prediction
        idata = predict_oos(model, idata)
        self.assert_mean_range(idata, "predictions")
        self.assert_response_range(model, idata, "predictions")

    def test_categorical_group_specific(self, data_n100):
        # see https://github.com/bambinos/bambi/issues/447

        formula = "b1 ~ 0 + cat2 + y2 + (0 + cat2|cat5) + (0 + y2| cat4 + cat5)"
        model = bmb.Model(formula, data_n100, family="bernoulli")
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)
        idata = predict_oos(model, idata)

        self.assert_mean_range(idata, "predictions")
        self.assert_response_range(model, idata, "predictions")


@pytest.mark.usefixtures("mock_pymc_sample")
class TestBinomial:
    def assert_mean_range(self, idata, group):
        y_mean_name = "p"
        y_mean = idata[group][y_mean_name].to_numpy()
        assert ((0 < y_mean) & (y_mean < 1)).all()

    def test_binomial_regression(self, data_beetle):
        model = bmb.Model("prop(y, n) ~ x", data_beetle, family="binomial")
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)
        model.predict(idata, kind="response")
        self.assert_mean_range(idata, "posterior")
        y_reshaped = data_beetle["n"].to_numpy()[None, None, :]

        assert (idata.posterior_predictive["y"].to_numpy() <= y_reshaped).all()
        assert (0 <= idata.posterior_predictive["y"].to_numpy()).all()

        y_reshaped = data_beetle["n"].to_numpy()[None, None, :3]
        idata = predict_oos(model, idata, data=model.data.head(3))
        self.assert_mean_range(idata, "predictions")
        assert (idata.predictions["y"].to_numpy() <= y_reshaped).all()

        # Test log-likelihood computation
        model.compute_log_likelihood(idata)
        idata_2 = model.compute_log_likelihood(idata, data=data_beetle, inplace=False)
        assert (idata_2.log_likelihood["y"] == idata.log_likelihood["y"]).all().item()

    def test_binomial_regression_constant(self, data_beetle):
        # Uses a constant instead of variable in data frame
        model = bmb.Model("p(y, 62) ~ x", data_beetle, family="binomial")
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)
        model.predict(idata, kind="response")
        self.assert_mean_range(idata, "posterior")
        assert (idata.posterior_predictive["y"].to_numpy() <= 62).all()
        assert (0 <= idata.posterior_predictive["y"].to_numpy()).all()

        # Out of sample prediction
        idata = predict_oos(model, idata)
        self.assert_mean_range(idata, "predictions")
        assert (idata.predictions["y"].to_numpy() <= 62).all()

        # Test log-likelihood computation
        model.compute_log_likelihood(idata)
        idata_2 = model.compute_log_likelihood(idata, data=data_beetle, inplace=False)
        assert (idata_2.log_likelihood["y"] == idata.log_likelihood["y"]).all().item()

    def test_response_params_default_to_one_trial(self, data_beetle):
        model = bmb.Model("p(y, n) ~ x", data_beetle, family="binomial")
        idata = model.fit(tune=200, draws=200, chains=2)
        new_data = data_beetle[["x"]].head(3)

        with pytest.warns(UserWarning, match="Using n=1"):
            result = model.predict(idata, data=new_data, kind="response_params", inplace=False)

        assert result.predictions["p"].shape[-1] == len(new_data)

        with pytest.raises(ValueError, match=r"Required variables: \['n'\]"):
            model.predict(idata, data=new_data, kind="response", inplace=False)


@pytest.mark.usefixtures("mock_pymc_sample")
class TestPoisson:
    def assert_mean_range(self, idata, group):
        y_mean_name = "mu"
        y_mean = idata[group][y_mean_name].to_numpy()
        assert (y_mean > 0).all()

    def test_poisson_regression(self, data_crossed):
        data_crossed["count"] = (data_crossed["Y"] - data_crossed["Y"].min()).round()
        model1 = bmb.Model("count ~ threecats + continuous + dummy", data_crossed, family="poisson")

        model1.build()

        # Now test prior predictive
        pps = model1.prior_predictive(draws=200, random_seed=1234)

        keys = ["Intercept", "threecats", "continuous", "dummy"]
        shapes = [(1, 200), (1, 200, 2), (1, 200), (1, 200)]

        for key, shape in zip(keys, shapes):
            assert pps.prior[key].shape == shape

        assert pps.prior_predictive["count"].shape == (1, 200, 120)
        assert pps.observed_data["count"].shape == (120,)

        pps = model1.prior_predictive(draws=200, var_names=["count"], random_seed=1234)
        assert set(pps.children) == {"prior_predictive", "observed_data", "prior", "constant_data"}

        pps = model1.prior_predictive(draws=200, var_names=["Intercept"], random_seed=1234)
        assert set(pps.children) == {"prior_predictive", "observed_data", "prior", "constant_data"}

        # Now test posterior predictive
        idata = model1.fit(tune=50, draws=50, chains=2)
        predicted = predict_oos(model1, idata)
        self.assert_mean_range(predicted, "predictions")
        pps = model1.predict(idata, kind="response", inplace=False)
        assert pps.posterior_predictive["count"].shape == (2, 50, 120)

        pps = model1.predict(idata, kind="response", inplace=True)
        assert pps is None
        assert idata.posterior_predictive["count"].shape == (2, 50, 120)


@pytest.mark.usefixtures("mock_pymc_sample")
class TestNegativeBinomial:
    # To Do: Could be modified to follow the same format than the others
    def test_predict_negativebinomial(self, data_n100):

        model = bmb.Model("n1 ~ y1", data_n100, family="negativebinomial")
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)

        model.predict(idata, kind="response_params")
        assert (0 < idata.posterior["mu"]).all()

        model.predict(idata, kind="response")
        assert (np.equal(np.mod(idata.posterior_predictive["n1"].values, 1), 0)).all()

        model.predict(idata, kind="response_params", data=data_n100.iloc[:20, :])
        assert (0 < idata.predictions["mu"]).all()

        model.predict(idata, kind="response", data=data_n100.iloc[:20, :])
        assert (np.equal(np.mod(idata.predictions["n1"].values, 1), 0)).all()


@pytest.mark.usefixtures("mock_pymc_sample")
class TestLaplace:
    def test_laplace_regression(self, data_n100):
        model = bmb.Model("y1 ~ y2", data_n100, family="laplace")
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)
        assert set(idata.posterior.data_vars) == {"Intercept", "Intercept_centered", "y2", "b"}
        assert (idata.posterior["b"] > 0).all().item()

        idata = predict_oos(model, idata)
        assert "mu" in idata.predictions


@pytest.mark.usefixtures("mock_pymc_sample")
class TestGamma:
    def test_gamma_regression(self, data_n100):
        # Construct a positive variable
        data_n100["o"] = np.exp(data_n100["y1"])
        model = bmb.Model("o ~ y2 + y3 + n1 + cat4", data_n100, family="gamma", link="log")
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)
        assert set(idata.posterior.data_vars) == {
            "Intercept",
            "Intercept_centered",
            "y2",
            "y3",
            "n1",
            "cat4",
            "alpha",
        }
        idata = predict_oos(model, idata)
        assert (idata.predictions["o"] >= 0).all().item()

        # Compute log likelihood
        model.compute_log_likelihood(idata)
        idata_2 = model.compute_log_likelihood(idata, data=data_n100, inplace=False)
        assert (idata.log_likelihood["o"] == idata_2.log_likelihood["o"]).all().item()

    def test_gamma_regression_categoric(self, data_n100):
        data_n100["o"] = np.exp(data_n100["y1"])
        model = bmb.Model("o ~ 0 + cat2:cat4", data_n100, family="gamma", link="log")
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)
        assert set(idata.posterior.data_vars) == {"cat2:cat4", "alpha"}
        idata = predict_oos(model, idata)
        assert (idata.predictions["o"] >= 0).all().item()


@pytest.mark.usefixtures("mock_pymc_sample")
class TestBeta:
    def test_beta_regression(self, data_gasoline):
        model = bmb.Model(
            "yield ~  temp + batch", data_gasoline, family="beta", categorical="batch"
        )
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2, target_accept=0.9, random_seed=1234)

        # To Do: Could be adjusted but this is what we had before
        model.predict(idata, kind="response_params")
        model.predict(idata, kind="response")

        assert (0 < idata.posterior["mu"]).all() & (idata.posterior["mu"] < 1).all()
        assert (0 <= idata.posterior_predictive["yield"]).all() & (
            idata.posterior_predictive["yield"] <= 1
        ).all()

        model.predict(idata, kind="response_params", data=data_gasoline.iloc[:20, :])
        model.predict(idata, kind="response", data=data_gasoline.iloc[:20, :])

        assert (0 < idata.predictions["mu"]).all() & (idata.predictions["mu"] < 1).all()
        assert (0 <= idata.predictions["yield"]).all() & (idata.predictions["yield"] <= 1).all()


@pytest.mark.usefixtures("mock_pymc_sample")
class TestOrderedBeta(BoundedBetaParent):
    @pytest.mark.parametrize(
        "formula",
        [bmb.Formula("y ~ x"), bmb.Formula("y ~ x", "kappa ~ x")],
        ids=["mu", "mu_kappa"],
    )
    def test_ordered_beta_regression(self, zero_one_data, formula):
        model = bmb.Model(formula, zero_one_data, family="ordered_beta")
        idata = model.fit(tune=200, draws=200, chains=2, random_seed=1234)
        self.assert_predictions(model, idata)

    def test_ordered_beta_log_likelihood(self, zero_one_data):
        formula = bmb.Formula("y ~ x", "kappa ~ x")
        model = bmb.Model(formula, zero_one_data, family="ordered_beta")
        idata = model.fit(tune=200, draws=200, chains=2, random_seed=1234)
        model.predict(idata, kind="response_params")
        mu, kappa, cut0, logdelta = [
            self.get_parameter(model, idata, name) for name in ("mu", "kappa", "cut0", "logdelta")
        ]
        y = zero_one_data["y"].to_numpy()
        expected = ordered_beta_reference_logp(y, mu, kappa, cut0, cut0 + np.exp(logdelta))
        likelihood = model.compute_log_likelihood(idata, inplace=False)
        np.testing.assert_allclose(likelihood.log_likelihood["y"], expected, atol=1e-8)

    def test_ordered_beta_weighted(self, zero_one_data):
        formula = "weighted(y, w) ~ x"
        model = bmb.Model(formula, zero_one_data, family="ordered_beta")
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2, random_seed=1234)
        model.predict(idata, kind="response")
        model.predict(idata, kind="response", data=zero_one_data)


@pytest.mark.usefixtures("mock_pymc_sample")
class TestZeroOneInflatedBeta(BoundedBetaParent):
    @pytest.mark.parametrize(
        "formula",
        [
            bmb.Formula("y ~ x"),
            bmb.Formula("y ~ x", "kappa ~ x"),
            bmb.Formula("y ~ x", "coi ~ x"),
            bmb.Formula("y ~ x", "zoi ~ x", "coi ~ x"),
        ],
        ids=["mu", "mu_kappa", "mu_coi", "mu_zoi_coi"],
    )
    def test_zero_one_inflated_beta_regression(self, zero_one_data, formula):
        model = bmb.Model(formula, zero_one_data, family="zero_one_inflated_beta")
        idata = model.fit(tune=200, draws=200, chains=2, random_seed=1234)
        self.assert_predictions(model, idata)

    def test_zero_one_inflated_beta_log_likelihood(self, zero_one_data):
        formula = bmb.Formula("y ~ x", "zoi ~ x", "coi ~ x")
        model = bmb.Model(formula, zero_one_data, family="zero_one_inflated_beta")
        idata = model.fit(tune=200, draws=200, chains=2, random_seed=1234)
        model.predict(idata, kind="response_params")
        mu, kappa, zoi, coi = [
            self.get_parameter(model, idata, name) for name in ("mu", "kappa", "zoi", "coi")
        ]
        y = zero_one_data["y"].to_numpy()
        expected = zero_one_inflated_beta_reference_logp(y, mu, kappa, zoi, coi)
        likelihood = model.compute_log_likelihood(idata, inplace=False)
        np.testing.assert_allclose(likelihood.log_likelihood["y"], expected, atol=1e-8)

    def test_zero_one_inflated_beta_weighted(self, zero_one_data):
        formula = "weighted(y, w) ~ x"
        model = bmb.Model(formula, zero_one_data, family="zero_one_inflated_beta")
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2, random_seed=1234)
        model.predict(idata, kind="response")
        model.predict(idata, kind="response", data=zero_one_data)


@pytest.mark.usefixtures("mock_pymc_sample")
class TestStudentT:
    def test_t_regression(self, data_n100):
        model = bmb.Model("y1 ~ y2", data_n100, family="t")
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)
        assert set(idata.posterior.data_vars) == {
            "Intercept",
            "Intercept_centered",
            "y2",
            "nu",
            "sigma",
        }
        predict_oos(model, idata)


@pytest.mark.usefixtures("mock_pymc_sample")
class TestVonMises:
    @pytest.mark.parametrize("out_of_sample", [False, True])
    def test_modeled_kappa_predictions(self, out_of_sample):
        data = pd.DataFrame({"y": [-0.2, 0.0, 0.2], "x": [-1.0, 0.0, 1.0]})
        model = bmb.Model(
            bmb.Formula("y ~ x", "kappa ~ x"),
            data,
            family="vonmises",
            link={"mu": "identity", "kappa": "log"},
            center_predictors=False,
        )
        model.build()
        posterior = xr.Dataset(
            {
                name: (("chain", "draw"), [[value]])
                for name, value in {
                    "Intercept": 4.0,
                    "x": 0.5,
                    "kappa_Intercept": -1.0,
                    "kappa_x": 0.5,
                }.items()
            },
            coords={"chain": [0], "draw": [0]},
        )
        idata = xr.DataTree.from_dict({"posterior": posterior})
        new_data = pd.DataFrame({"x": [-2.0, 0.5, 3.0, 5.0]}) if out_of_sample else None
        x = (new_data if out_of_sample else data)["x"].to_numpy()
        predicted = model.predict(idata, data=new_data, inplace=False)
        prediction_group = "predictions" if out_of_sample else "posterior"

        np.testing.assert_allclose(
            predicted[prediction_group]["kappa"].values.ravel(), np.exp(-1.0 + 0.5 * x)
        )
        np.testing.assert_allclose(
            np.angle(np.exp(1j * predicted[prediction_group]["mu"].values.ravel())),
            np.angle(np.exp(1j * (4.0 + 0.5 * x))),
        )
        if not out_of_sample:
            graph = pm.compute_deterministics(
                posterior, var_names=["kappa"], model=model.backend.model
            )
            np.testing.assert_allclose(predicted[prediction_group]["kappa"], graph["kappa"])

        response = model.predict(idata, kind="response", data=new_data, inplace=False)
        response_draws = response["predictions" if out_of_sample else "posterior_predictive"]["y"]
        assert np.isfinite(response_draws).all().item()
        assert (response_draws.min() >= -np.pi).item()
        assert (response_draws.max() <= np.pi).item()

    def test_vonmises_regression(self):
        rng = np.random.default_rng(1234)
        data = pd.DataFrame({"y": rng.vonmises(0, 1, size=100), "x": rng.normal(size=100)})
        model = bmb.Model("y ~ x", data, family="vonmises")
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)
        assert set(idata.posterior.data_vars) == {"Intercept", "Intercept_centered", "x", "kappa"}
        idata = predict_oos(model, idata)
        assert (idata.predictions["y"].min() >= -np.pi).item() and (
            idata.predictions["y"].max() <= np.pi
        ).item()


@pytest.mark.usefixtures("mock_pymc_sample")
class TestExGaussian:
    def test_exgaussian_regression(self):
        rng = np.random.default_rng(1234)
        # Reaction time like data: Gaussian component plus exponential component
        x = rng.normal(size=100)
        y = 0.4 + 0.2 * x + rng.normal(0, 0.05, size=100) + rng.exponential(0.15, size=100)
        data = pd.DataFrame({"y": y, "x": x})
        model = bmb.Model("y ~ x", data, family="exgaussian")
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)
        assert set(idata.posterior.data_vars) == {
            "Intercept",
            "Intercept_centered",
            "x",
            "sigma",
            "nu",
        }
        idata = predict_oos(model, idata)
        assert "y" in idata["predictions"]


@pytest.mark.usefixtures("mock_pymc_sample")
class TestLogNormal:
    def test_lognormal_regression_rng(self):
        rng = np.random.default_rng(1234)
        # Positive, right-skewed outcome: exp of a linear predictor plus noise
        x = rng.normal(size=100)
        y = np.exp(0.4 + 0.2 * x + rng.normal(0, 0.2, size=100))
        data = pd.DataFrame({"y": y, "x": x})
        model = bmb.Model("y ~ x", data, family="lognormal")
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)
        assert set(idata.posterior.data_vars) == {"Intercept", "Intercept_centered", "x", "sigma"}
        idata = predict_oos(model, idata)
        assert "y" in idata["predictions"]


@pytest.mark.real_sampling
class TestAsymmetricLaplace:
    # This test doesn't follow the previous pattern but it works...
    def test_quantile_regression(self):
        rng = np.random.default_rng(1234)
        x = rng.uniform(2, 10, 100)
        y = 2 * x + rng.normal(0, 0.6 * x**0.75)
        data = pd.DataFrame({"x": x, "y": y})
        bmb_model0 = bmb.Model("y ~ x", data, family="asymmetriclaplace", priors={"kappa": 9})
        idata0 = bmb_model0.fit(chains=2, cores=1)
        bmb_model0.predict(idata0)

        bmb_model1 = bmb.Model("y ~ x", data, family="asymmetriclaplace", priors={"kappa": 0.1})
        idata1 = bmb_model1.fit(chains=2, cores=1)
        bmb_model1.predict(idata1)

        assert np.all(
            idata0.posterior["mu"].mean(("chain", "draw"))
            > idata1.posterior["mu"].mean(("chain", "draw"))
        )


@pytest.mark.usefixtures("mock_pymc_sample")
class TestCategorical:
    # assert pps.shape[-1] == inhaler.shape[0]
    def assert_mean_sum(self, model, idata):
        y_mean_name = "p"
        y_mean_predictions = idata.predictions[y_mean_name]
        assert np.allclose(y_mean_predictions.sum(y_mean_predictions.dims[-1]).to_numpy(), 1)

    def assert_mean_range(self, model, idata):
        y_mean_name = "p"
        y_mean_predictions = idata.predictions[y_mean_name].to_numpy()
        assert ((0 < y_mean_predictions) & (y_mean_predictions < 1)).all()

    def assert_predictions_range(self, model, idata, n):
        y_name = model.response_term.label
        response = idata.predictions[y_name].to_numpy()
        assert set(np.unique(response)).issubset(set(range(n)))

    def test_basic(self, data_inhaler):
        model = bmb.Model("rating ~ period + carry + treat", data_inhaler, family="categorical")
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)

        for name in ["Intercept", "period", "carry", "treat"]:
            assert list(idata.posterior[name].coords) == [
                "chain",
                "draw",
                "rating_dim_reduced",
            ]

        assert list(idata.posterior.coords["rating_dim_reduced"].values) == ["2", "3", "4"]

        idata = predict_oos(model, idata)
        assert list(idata.predictions["p"].coords) == [
            "chain",
            "draw",
            "__obs__",
            "rating_dim",
        ]
        assert list(idata.predictions.coords["rating_dim"].values) == ["1", "2", "3", "4"]
        self.assert_mean_range(model, idata)
        self.assert_mean_sum(model, idata)
        self.assert_predictions_range(model, idata, len(np.unique(data_inhaler["rating"])))

    def test_varying_intercept(self, data_inhaler):
        formula = "rating ~ period + carry + treat + (1|subject)"
        model = bmb.Model(formula, data_inhaler, family="categorical")
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)

        for name in ["Intercept", "period", "carry", "treat"]:
            assert set(idata.posterior[name].coords) == {
                "chain",
                "draw",
                "rating_dim_reduced",
            }

        assert set(idata.posterior["1|subject"].coords) == {
            "chain",
            "draw",
            "rating_dim_reduced",
            "subject_dim",
        }

        assert (
            idata.posterior["subject_dim"].values == np.unique(data_inhaler["subject"]).astype(str)
        ).all()

        assert list(idata.posterior.coords["rating_dim_reduced"].values) == ["2", "3", "4"]

        idata = predict_oos(model, idata)
        assert set(idata.predictions["p"].coords) == {
            "chain",
            "draw",
            "__obs__",
            "rating_dim",
        }
        assert list(idata.predictions.coords["rating_dim"].values) == ["1", "2", "3", "4"]
        self.assert_mean_range(model, idata)
        self.assert_mean_sum(model, idata)
        self.assert_predictions_range(model, idata, len(np.unique(data_inhaler["rating"])))

    def test_categorical_predictors(self, cat_response_cat_preds_data):
        formula = "response ~ group + city"
        model = bmb.Model(formula, cat_response_cat_preds_data, family="categorical")
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)

        assert set(idata.posterior["group"].coords) == {
            "chain",
            "draw",
            "response_dim_reduced",
            "group_dim_reduced",
        }
        assert set(idata.posterior["city"].coords) == {
            "chain",
            "draw",
            "response_dim_reduced",
            "city_dim_reduced",
        }
        assert list(idata.posterior["group_dim_reduced"].values) == ["group 2", "group 3"]
        assert list(idata.posterior["city_dim_reduced"].values) == ["Rosario", "San Luis"]
        assert list(idata.posterior["response_dim_reduced"].values) == ["B", "C", "D"]

        idata = predict_oos(model, idata)
        assert list(idata.predictions["response_dim"].values) == ["A", "B", "C", "D"]
        self.assert_mean_range(model, idata)
        self.assert_mean_sum(model, idata)
        self.assert_predictions_range(model, idata, 4)


@pytest.mark.usefixtures("mock_pymc_sample")
class TestZeroInflatedFamilies:
    @pytest.mark.parametrize(
        "formula, data_name, family, priors",
        [  # Zero Inflated Poisson
            (bmb.Formula("y ~ x"), "zi_count_data", "zero_inflated_poisson", None),
            (bmb.Formula("y ~ x", "psi ~ x"), "zi_count_data", "zero_inflated_poisson", None),
            # Zero Inflated Negative Binomial
            (
                bmb.Formula("y ~ x"),
                "zi_count_data",
                "zero_inflated_negativebinomial",
                {"alpha": bmb.Prior("HalfNormal", sigma=20)},
            ),
            (
                bmb.Formula("y ~ x", "psi ~ x"),
                "zi_count_data",
                "zero_inflated_negativebinomial",
                {"alpha": bmb.Prior("HalfNormal", sigma=20)},
            ),
            # Zero Inflated Binomial
            (bmb.Formula("p(y, 30) ~ 1"), "zi_bounded_count_data", "zero_inflated_binomial", None),
            (
                bmb.Formula("p(y, 30) ~ 1", "psi ~ x"),
                "zi_bounded_count_data",
                "zero_inflated_binomial",
                None,
            ),
        ],
    )
    def test_family(self, formula, data_name, family, priors, request):
        data = request.getfixturevalue(data_name)
        model = bmb.Model(formula, data, priors=priors, family=family)
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)
        predict_oos(model, idata)


@pytest.mark.usefixtures("mock_pymc_sample")
class TestHurdle:
    @pytest.mark.parametrize(
        "data_name, family",
        [
            ("zi_count_data", "hurdle_poisson"),
            ("zi_count_data", "hurdle_negativebinomial"),
            ("zi_continuous_data", "hurdle_gamma"),
            ("zi_continuous_data", "hurdle_lognormal"),
        ],
    )
    def test_hurlde_families(self, data_name, family, request):
        # To access 'data' which is a fixture
        data = request.getfixturevalue(data_name)
        model = bmb.Model("y ~ 1", data, family=family)
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2, random_seed=1234)
        predict_oos(model, idata)


@pytest.mark.usefixtures("mock_pymc_sample")
class TestOrdinal:
    @pytest.mark.parametrize(
        "family, link",
        [
            ("cumulative", "logit"),
            ("cumulative", "probit"),
            ("cumulative", "cloglog"),
            ("sratio", "logit"),
            ("sratio", "probit"),
            ("sratio", "cloglog"),
            ("cratio", "logit"),
            ("cratio", "probit"),
            ("cratio", "cloglog"),
            ("acat", "logit"),
            ("acat", "probit"),
            ("acat", "cloglog"),
            ("osm", "logit"),
        ],
    )
    def test_ordinal_families(self, data_inhaler, family, link):
        # To have both numeric and categoric predictors
        data_inhaler["carry"] = pd.Categorical(data_inhaler["carry"])
        model = bmb.Model("rating ~ period + carry + treat", data_inhaler, family=family, link=link)
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2, random_seed=1234)
        idata = predict_oos(model, idata)

        assert np.allclose(idata.predictions["p"].sum("rating_dim").to_numpy(), 1)
        assert set(np.unique(idata.predictions["rating"])).issubset({0, 1, 2, 3})

    def test_cumulative_family_priors(self, data_inhaler):
        priors = {
            "threshold": bmb.Prior(
                "Normal",
                mu=[-0.5, 0, 0.5],
                sigma=1.5,
                transform=pm.distributions.transforms.ordered,
            )
        }
        model = bmb.Model(
            "rating ~ 0 + period + carry + treat", data_inhaler, family="cumulative", priors=priors
        )
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2, random_seed=1234)
        predict_oos(model, idata)

    def test_ordered_stereotype_prior(self, data_inhaler):
        prior = bmb.Prior("Dirichlet", dist=pm.Dirichlet, a=[2, 2, 2])
        model = bmb.Model("rating ~ period", data_inhaler, family="osm", priors={"delta": prior})
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2, random_seed=1234)
        predict_oos(model, idata)


@pytest.mark.parametrize("is_censored", [False, True])
@pytest.mark.parametrize("model_shape", [False, True])
def test_weibull_ph_predict_and_log_likelihood(
    survival_data, mock_pymc_sample, is_censored, model_shape
):
    response = "censored(time, status)" if is_censored else "time"
    formula = f"{response} ~ x"
    if model_shape:
        formula = bmb.Formula(formula, "alpha ~ x")
    model = bmb.Model(formula, survival_data, family="weibull_ph")
    idata = model.fit(draws=4, chains=2, random_seed=1234)
    assert np.isfinite(
        model.backend.model.compile_dlogp()(model.backend.model.initial_point())
    ).all()
    new_data = survival_data.head(3)
    result = model.predict(idata, data=new_data, kind="response", inplace=False, random_seed=1234)
    assert result.predictions["lam"].shape == (2, 4, 3)
    assert result.predictions["time"].shape == (2, 4, 3)
    assert (result.predictions["time"] > 0).all()
    lam = result.predictions["lam"].to_numpy()
    alpha = (
        result.predictions["alpha"].to_numpy()
        if model_shape
        else idata.posterior["alpha"].to_numpy()[..., None]
    )
    time = new_data["time"].to_numpy()
    log_survival = -lam * time**alpha
    expected = np.log(alpha) + np.log(lam) + (alpha - 1) * np.log(time) + log_survival
    if is_censored:
        expected[..., 1] = log_survival[..., 1]
        expected[..., 2] = np.log(-np.expm1(log_survival[..., 2]))
    likelihood = model.compute_log_likelihood(idata, data=new_data, inplace=False)
    np.testing.assert_allclose(likelihood.log_likelihood["time"], expected, atol=1e-12)


@pytest.mark.parametrize("model_cure", [False, True])
@pytest.mark.parametrize("model_shape", [False, True])
def test_cure_weibull_predict_and_log_likelihood(
    cure_weibull_data, mock_pymc_sample, model_cure, model_shape
):
    additionals = []
    if model_cure:
        additionals.append("cure ~ x")

    if model_shape:
        additionals.append("alpha ~ x")

    priors = {}
    if model_shape:
        priors["alpha"] = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=0.2),
            "x": bmb.Prior("Normal", mu=0, sigma=0.2),
        }
    model = bmb.Model(
        bmb.Formula("censored(time, status) ~ x", *additionals),
        cure_weibull_data,
        family="cure_weibull",
        priors=priors,
    )
    assert model.family.link["cure"].name == "logit"
    idata = model.fit(draws=11, chains=2, random_seed=1234)
    assert np.isfinite(
        model.backend.model.compile_dlogp()(model.backend.model.initial_point())
    ).all()
    prediction = model.predict(
        idata, data=cure_weibull_data, kind="response", inplace=False, random_seed=1234
    )
    mu = prediction.predictions["mu"].to_numpy()
    cure = (
        prediction.predictions["cure"].to_numpy()
        if model_cure
        else idata.posterior["cure"].to_numpy()[..., None]
    )
    alpha = (
        prediction.predictions["alpha"].to_numpy()
        if model_shape
        else idata.posterior["alpha"].to_numpy()[..., None]
    )
    beta = mu / gamma(1 + 1 / alpha)
    time = cure_weibull_data["time"].to_numpy()
    log_susceptible_survival = -((time / beta) ** alpha)
    expected = (
        np.log1p(-cure)
        + np.log(alpha)
        - np.log(beta)
        + (alpha - 1) * np.log(time / beta)
        + log_susceptible_survival
    )
    log_survival = np.logaddexp(np.log(cure), np.log1p(-cure) + log_susceptible_survival)
    right = cure_weibull_data["status"].to_numpy() == "right"
    left = cure_weibull_data["status"].to_numpy() == "left"
    expected[..., right] = log_survival[..., right]
    expected[..., left] = (np.log1p(-cure) + np.log(-np.expm1(log_susceptible_survival)))[..., left]
    likelihood = model.compute_log_likelihood(idata, inplace=False)
    np.testing.assert_allclose(likelihood.log_likelihood["time"], expected, atol=1e-12)
    new_data = cure_weibull_data.head(2).drop(columns=["time", "status"])
    result = model.predict(idata, data=new_data, kind="response", inplace=False, random_seed=1234)
    assert result.predictions["time"].shape == (2, 11, 2)
    assert (result.predictions["time"] > 0).all()
    if model_cure:
        assert result.predictions["cure"].shape == (2, 11, 2)
        assert ((result.predictions["cure"] > 0) & (result.predictions["cure"] < 1)).all()


def test_cure_weibull_conditional_prediction(cure_weibull_data, mock_pymc_sample):
    model = bmb.Model(
        "censored(time, status) ~ 1",
        cure_weibull_data,
        family="cure_weibull",
        priors={
            "Intercept": bmb.Prior("Normal", mu=0, sigma=0.1),
            "alpha": bmb.Prior("Gamma", alpha=100, beta=100),
        },
    )
    idata = model.fit(draws=10, chains=2, random_seed=1234)
    result = model.predict(
        idata,
        data=cure_weibull_data.head(3),
        kind="response_conditional",
        inplace=False,
        random_seed=1234,
    )
    time = result.predictions["time"].to_numpy()
    assert (time[..., 1] >= 1.0).all()
    assert (time[..., 2] <= 2.0).all()
    assert np.isfinite(time[..., 2]).all()


@pytest.mark.parametrize(
    "family, parent, shape, model_cure, model_shape",
    [
        ("cure_exponential", "mu", None, False, False),
        ("cure_exponential", "mu", None, True, False),
        ("cure_gamma", "mu", "alpha", False, False),
        ("cure_gamma", "mu", "alpha", True, True),
        ("cure_gamma", "mu", "alpha", True, False),
        ("cure_lognormal", "mu", "sigma", False, False),
        ("cure_lognormal", "mu", "sigma", True, True),
        ("cure_lognormal", "mu", "sigma", False, True),
        ("cure_loglogistic", "mu", "alpha", False, False),
        ("cure_loglogistic", "mu", "alpha", True, True),
        ("cure_weibull_ph", "lam", "alpha", False, False),
        ("cure_weibull_ph", "lam", "alpha", True, True),
    ],
)
def test_cure_models_predict_and_log_likelihood(
    survival_data, mock_pymc_sample, family, parent, shape, model_cure, model_shape
):
    additionals = ["cure ~ x"] if model_cure else []
    priors = {
        "Intercept": bmb.Prior("Normal", mu=0, sigma=0.1),
        "x": bmb.Prior("Normal", mu=0, sigma=0.1),
    }
    if shape:
        if model_shape:
            additionals.append(f"{shape} ~ x")
            priors[shape] = {
                "Intercept": bmb.Prior("Normal", mu=0, sigma=0.1),
                "x": bmb.Prior("Normal", mu=0, sigma=0.1),
            }
        else:
            priors[shape] = bmb.Prior("Gamma", alpha=100, beta=100)
    model = bmb.Model(
        bmb.Formula("censored(time, status) ~ x", *additionals),
        survival_data,
        family=family,
        priors=priors,
    )
    idata = model.fit(draws=15, chains=2, random_seed=1234)
    prediction = model.predict(
        idata, data=survival_data, kind="response", inplace=False, random_seed=1234
    )
    mu = prediction.predictions[parent].to_numpy()
    cure = (
        prediction.predictions["cure"].to_numpy()
        if model_cure
        else idata.posterior["cure"].to_numpy()[..., None]
    )
    if shape:
        aux = (
            prediction.predictions[shape].to_numpy()
            if model_shape
            else idata.posterior[shape].to_numpy()[..., None]
        )
    if family == "cure_exponential":
        reference = stats.expon(scale=mu)
    elif family == "cure_gamma":
        reference = stats.gamma(a=aux, scale=mu / aux)
    elif family == "cure_lognormal":
        reference = stats.lognorm(s=aux, scale=np.exp(mu))
    elif family == "cure_loglogistic":
        reference = stats.fisk(c=1 / aux, scale=np.exp(mu))
    else:
        reference = stats.weibull_min(c=aux, scale=mu ** (-1 / aux))
    time = survival_data["time"].to_numpy()
    expected = np.log1p(-cure) + reference.logpdf(time)
    right = survival_data["status"].to_numpy() == "right"
    left = survival_data["status"].to_numpy() == "left"
    expected[..., right] = np.logaddexp(np.log(cure), np.log1p(-cure) + reference.logsf(time))[
        ..., right
    ]
    expected[..., left] = (np.log1p(-cure) + reference.logcdf(time))[..., left]
    likelihood = model.compute_log_likelihood(idata, inplace=False)
    np.testing.assert_allclose(likelihood.log_likelihood["time"], expected, atol=1e-10)

    new_data = survival_data.head(3)
    prediction = model.predict(
        idata,
        data=new_data.drop(columns=["time", "status"]),
        kind="response",
        inplace=False,
        random_seed=1234,
    )
    draws = prediction.predictions["time"].to_numpy()
    assert draws.shape == (2, 15, 3)
    assert (draws > 0).all()
    assert np.isinf(draws).any()
    assert np.isfinite(draws).any()

    conditional = (
        model.predict(
            idata, data=new_data, kind="response_conditional", inplace=False, random_seed=1234
        )
        .predictions["time"]
        .to_numpy()
    )
    assert (conditional[..., 1] >= 1.0).all()
    assert (conditional[..., 2] <= 1.5).all()
    assert np.isfinite(conditional[..., 2]).all()


@pytest.mark.usefixtures("mock_pymc_sample")
class TestCensoredResponses:
    @pytest.mark.parametrize("family", ["weibull", "weibull_ph"])
    def test_model_with_intercept(self, data_kidney, family):
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "sex": bmb.Prior("Normal", mu=0, sigma=2),
            "age": bmb.Prior("Normal", mu=0, sigma=1),
            "alpha": bmb.Prior("Gamma", alpha=3, beta=5),
        }
        model = bmb.Model(
            "censored(time, status) ~ 1 + sex + age",
            data_kidney,
            family=family,
            link="log",
            priors=priors,
        )
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2, random_seed=121195)
        predict_oos(model, idata)
        # Assert response is censored
        assert isinstance(model.backend.model.observed_RVs[0].owner.op, pm.Censored.rv_type)

    @pytest.mark.parametrize("family", ["weibull", "weibull_ph"])
    def test_model_without_intercept(self, data_kidney, family):
        priors = {
            "sex": bmb.Prior("Normal", mu=0, sigma=2),
            "age": bmb.Prior("Normal", mu=0, sigma=1),
            "alpha": bmb.Prior("Gamma", alpha=3, beta=5),
        }
        model = bmb.Model(
            "censored(time, status) ~ 0 + sex + age",
            data_kidney,
            family=family,
            link="log",
            priors=priors,
        )
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2, random_seed=121195)
        predict_oos(model, idata)
        # Assert response is censored
        assert isinstance(model.backend.model.observed_RVs[0].owner.op, pm.Censored.rv_type)

    @pytest.mark.parametrize("family", ["weibull", "weibull_ph"])
    def test_model_with_group_specific_effects(self, data_kidney, family):
        # Model 3, with group-specific effects
        priors = {
            "alpha": bmb.Prior("Gamma", alpha=3, beta=5),
            "sex": bmb.Prior("Normal", mu=0, sigma=1),
            "age": bmb.Prior("Normal", mu=0, sigma=1),
            "1|patient": bmb.Prior(
                "Normal", mu=0, sigma=bmb.Prior("InverseGamma", alpha=5, beta=10)
            ),
        }
        model = bmb.Model(
            "censored(time, status) ~ 1 + sex + age + (1|patient)",
            data_kidney,
            family=family,
            link="log",
            priors=priors,
        )
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2, random_seed=121195)
        predict_oos(model, idata)
        # Assert response is censored
        assert isinstance(model.backend.model.observed_RVs[0].owner.op, pm.Censored.rv_type)


@pytest.mark.usefixtures("mock_pymc_sample")
class TestTruncatedResponse:
    def test_truncated_response(self, truncated_data):
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "x": bmb.Prior("Normal", mu=0, sigma=1),
            "sigma": bmb.Prior("HalfNormal", sigma=1),
        }
        model = bmb.Model("truncated(y, -5, 5) ~ x", truncated_data, priors=priors)
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2, random_seed=121195)
        predict_oos(model, idata)
        # PyMC seems to automatically dispatch to TruncatedNormal
        assert isinstance(model.backend.model.observed_RVs[0].owner.op, pm.TruncatedNormal.rv_type)


@pytest.mark.usefixtures("mock_pymc_sample")
class TestConstrainedResponse:
    def test_constrained_response(self, truncated_data):
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "x": bmb.Prior("Normal", mu=0, sigma=1),
            "sigma": bmb.Prior("HalfNormal", sigma=1),
        }
        model = bmb.Model("constrained(y, -5) ~ x", truncated_data, priors=priors)
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2, random_seed=121195)
        idata = predict_oos(model, idata)
        assert idata.predictions["y"].to_numpy().min() > -5

        model = bmb.Model("constrained(y, ub=5) ~ x", truncated_data, priors=priors)
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2, random_seed=121195)
        idata = predict_oos(model, idata)
        assert idata.predictions["y"].to_numpy().max() < 5

        model = bmb.Model("constrained(y, -5, 5) ~ x", truncated_data, priors=priors)
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2, random_seed=121195)
        idata = predict_oos(model, idata)
        assert idata.predictions["y"].to_numpy().min() > -5
        assert idata.predictions["y"].to_numpy().max() < 5

    def test_constrained_response_respects_random_seed(self, truncated_data):
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "x": bmb.Prior("Normal", mu=0, sigma=1),
            "sigma": bmb.Prior("HalfNormal", sigma=1),
        }
        model = bmb.Model("constrained(y, -5, 5) ~ x", truncated_data, priors=priors)
        idata = model.fit(tune=200, draws=200, chains=2, random_seed=121195)
        data = model.data.head()
        first = model.predict(idata, kind="response", data=data, inplace=False, random_seed=1234)
        second = model.predict(idata, kind="response", data=data, inplace=False, random_seed=1234)
        name = model.response_term.label
        np.testing.assert_array_equal(
            first.predictions[name].to_numpy(),
            second.predictions[name].to_numpy(),
        )


@pytest.mark.usefixtures("mock_pymc_sample")
class TestMultinomial:
    def assert_predictions(self, model, idata):
        y_name = model.response_term.label
        response = idata.predictions[y_name].to_numpy()
        assert (response.sum(-1).var((0, 1)) == 0).all()

    def test_intercept_only(self, data_multinomial):
        model = bmb.Model("counts(y1, y2, y3, y4) ~ 1", data_multinomial, family="multinomial")
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2, random_seed=121195)
        idata = predict_oos(model, idata, data=model.data)
        self.assert_predictions(model, idata)

        # Out of sample with different number of rows, see issue #845
        idata = predict_oos(model, idata, data=model.data.sample(frac=0.8, random_state=1211))
        self.assert_predictions(model, idata)

    def test_numerical_predictors(self, data_multinomial):
        model = bmb.Model(
            "counts(y1, y2, y3, y4) ~ treat + carry",
            data_multinomial,
            family="multinomial",
        )
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2, random_seed=121195)
        idata = predict_oos(model, idata, data=model.data)
        self.assert_predictions(model, idata)

        # Log likelihood computation
        model.compute_log_likelihood(idata)
        idata_2 = model.compute_log_likelihood(idata, data=data_multinomial, inplace=False)
        name = "y1_y2_y3_y4"
        assert (idata.log_likelihood[name] == idata_2.log_likelihood[name]).all().item()

    def test_categorical_predictors(self, data_multinomial):
        data_multinomial["treat"] = data_multinomial["treat"].replace({-0.5: "A", 0.5: "B"})
        data_multinomial["carry"] = data_multinomial["carry"].replace({-1: "a", 0: "b", 1: "c"})

        model = bmb.Model(
            "counts(y1, y2, y3, y4) ~ treat + carry",
            data_multinomial,
            family="multinomial",
        )
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2, random_seed=121195)
        idata = predict_oos(model, idata, data=model.data)
        self.assert_predictions(model, idata)

    def test_group_specific_effects(self):
        data = pd.DataFrame(
            {
                "state": ["A", "B", "C"],
                "y1": [35298, 1885, 5775],
                "y2": [167328, 20731, 21564],
                "y3": [212682, 37716, 20222],
                "y4": [37966, 5196, 3277],
            }
        )

        model = bmb.Model(
            "counts(y1, y2, y3, y4) ~ 1 + (1 | state)",
            data,
            family="multinomial",
            noncentered=False,
        )
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2, random_seed=121195)
        idata = predict_oos(model, idata, data=model.data)
        self.assert_predictions(model, idata)


@pytest.mark.usefixtures("mock_pymc_sample")
class TestDirichletMultinomial:
    def assert_predictions(self, model, idata):
        y_name = model.response_term.label
        response = idata.predictions[y_name].to_numpy()
        assert (response.sum(-1).var((0, 1)) == 0).all()

    def test_intercept_only(self, data_multinomial):
        model = bmb.Model(
            "counts(y1, y2, y3, y4) ~ 1", data_multinomial, family="dirichlet_multinomial"
        )
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)
        idata = predict_oos(model, idata, model.data)
        self.assert_predictions(model, idata)

        # Out of sample with different number of rows, see issue #845
        idata = predict_oos(model, idata, data=model.data.sample(frac=0.8, random_state=1211))
        self.assert_predictions(model, idata)

    def test_predictor(self, data_multinomial):
        model = bmb.Model(
            "counts(y1, y2, y3, y4) ~ 0 + treat",
            data_multinomial,
            family="dirichlet_multinomial",
        )
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)
        idata = predict_oos(model, idata, model.data)
        self.assert_predictions(model, idata)


@pytest.mark.usefixtures("mock_pymc_sample")
class TestBetaBinomial:
    def test_basic(self, data_beetle):
        model = bmb.Model("prop(y, n) ~ x", data_beetle, family="beta_binomial")
        model.build()
        assert_ip_dlogp(model)
        idata = model.fit(tune=200, draws=200, chains=2)
        idata = predict_oos(model, idata, model.data)
        n = data_beetle["n"].to_numpy()
        assert np.all(idata.predictions["y"].values <= n[np.newaxis, np.newaxis, :])


def test_wald_family(data_n100, mock_pymc_sample):
    data_n100["y"] = np.exp(data_n100["y1"])
    priors = {"common": bmb.Prior("Normal", mu=0, sigma=1)}
    model = bmb.Model("y ~ y2", data_n100, family="wald", link="log", priors=priors)
    model.build()
    assert_ip_dlogp(model)
    idata = model.fit(chains=2)

    model.predict(idata, kind="response_params")
    model.predict(idata, kind="response")

    assert (0 < idata.posterior["mu"]).all()
    assert (0 < idata.posterior_predictive["y"]).all()

    model.predict(idata, kind="response_params", data=data_n100.iloc[:20, :])
    model.predict(idata, kind="response", data=data_n100.iloc[:20, :])

    assert (0 < idata.predictions["mu"]).all()
    assert (0 < idata.predictions["y"]).all()


@pytest.mark.real_sampling
def test_competing_risks_predictions():
    data = pd.DataFrame(
        {
            "time": [1.0, 2.0, 3.0, 4.0],
            "status": ["right", "event", "event", "right"],
            "cause": ["none", "cause_b", "cause_a", "none"],
            "x": [0.0, 1.0, 2.0, 3.0],
        }
    )
    model = bmb.Model("risks(time, status, cause) ~ x", data, family="exponential")
    idata = model.fit(draws=200, tune=200, chains=2, cores=1, random_seed=1234)
    response = model.response_term.label

    in_sample = model.predict(idata, kind="response", inplace=False, random_seed=1234)
    assert in_sample.posterior_predictive[response].shape == (2, 200, len(data))

    in_sample_conditional = model.predict(
        idata, kind="response_conditional", inplace=False, random_seed=1234
    )
    conditional_times = in_sample_conditional.posterior_predictive[response]
    assert conditional_times.shape == (2, 200, len(data))
    assert (conditional_times[..., [0, 3]] >= data["time"].to_numpy()[[0, 3]] - 1e-3).all()

    in_sample_time_and_cause = model.predict(
        idata, kind="time_and_cause", inplace=False, random_seed=1234
    )
    event_times = in_sample_time_and_cause.posterior_predictive[f"{response}_time"]
    assert event_times.shape == (2, 200, len(data))
    assert (event_times > 0).all()
    causes = in_sample_time_and_cause.posterior_predictive[f"{response}_cause"]
    assert causes.shape == (2, 200, len(data))
    assert np.isin(causes, [1, 2]).all()

    new_data = pd.DataFrame({"x": [4.0, 5.0]})
    out_of_sample = model.predict(
        idata, data=new_data, kind="response", inplace=False, random_seed=1234
    )
    assert out_of_sample.predictions[response].shape == (2, 200, len(new_data))

    with pytest.raises(ValueError, match="Conditional competing-risks predictions require"):
        model.predict(idata, data=new_data, kind="response_conditional", inplace=False)

    out_of_sample_conditional = model.predict(
        idata, data=data, kind="response_conditional", inplace=False, random_seed=1234
    )
    conditional_times = out_of_sample_conditional.predictions[response]
    assert conditional_times.shape == (2, 200, len(data))
    assert (conditional_times[..., [0, 3]] >= data["time"].to_numpy()[[0, 3]] - 1e-3).all()

    out_of_sample_time_and_cause = model.predict(
        idata, data=new_data, kind="time_and_cause", inplace=False, random_seed=1234
    )
    assert out_of_sample_time_and_cause.predictions[f"{response}_time"].shape == (
        2,
        200,
        len(new_data),
    )
    causes = out_of_sample_time_and_cause.predictions[f"{response}_cause"]
    assert causes.shape == (2, 200, len(new_data))
    assert np.isin(causes, [1, 2]).all()

    log_likelihood = model.compute_log_likelihood(idata, data=data, inplace=False)
    assert log_likelihood.log_likelihood[response].shape == (2, 200, len(data))

    with pytest.raises(ValueError, match="requires variables 'time', 'status', 'cause'"):
        model.compute_log_likelihood(idata, data=new_data, inplace=False)

    non_cr_model = bmb.Model("y ~ 1", pd.DataFrame({"y": [0.0]}))

    with pytest.raises(ValueError, match="only available for competing-risks"):
        non_cr_model.predict(None, kind="time_and_cause")

    with pytest.raises(ValueError, match="only available for censored, truncated"):
        non_cr_model.predict(None, kind="response_conditional")


def test_competing_risks_time_and_cause_predictions_match_exponential_distribution():
    data = pd.DataFrame(
        {
            "time": [1.0, 2.0, 3.0, 4.0],
            "status": ["right", "event", "event", "right"],
            "cause": ["none", "cause_b", "cause_a", "none"],
        }
    )
    model = bmb.Model("risks(time, status, cause) ~ 1", data, family="exponential")
    model.build()

    response = model.response_term.label
    response_dim = f"{response}_dim"
    # The exponential family models the mean, so these intercepts correspond to
    # cause-specific rates 2 and 3. The first event is Exp(5), and cause 1 wins
    # with probability 2 / 5.
    posterior = xr.Dataset(
        {
            "Intercept": (
                ("chain", "draw", response_dim),
                np.broadcast_to(np.log([1 / 2, 1 / 3]), (1, 1000, 2)),
            )
        }
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})

    result = model.predict(idata, kind="time_and_cause", inplace=False, random_seed=1234)
    times = result.posterior_predictive[f"{response}_time"]
    causes = result.posterior_predictive[f"{response}_cause"]

    np.testing.assert_allclose(times.mean(), 1 / 5, atol=0.015)
    np.testing.assert_allclose((causes == 1).mean(), 2 / 5, atol=0.03)


def test_weighted(mock_pymc_sample):
    weights = 1 + np.random.poisson(lam=3, size=100)
    y = np.random.exponential(scale=3, size=100)
    data = pd.DataFrame({"w": weights, "y": y})
    model = bmb.Model("weighted(y, w) ~ 1", data, family="exponential")
    model.build()
    assert_ip_dlogp(model)
    idata = model.fit(chains=2)
    model.predict(idata, kind="response")
    model.predict(idata, kind="response", data=data)


@pytest.mark.parametrize(
    "family, shape, model_cure, model_shape",
    [
        ("cure_weibull", "alpha", False, False),
        ("cure_weibull", "alpha", True, True),
        ("cure_exponential", None, False, False),
        ("cure_exponential", None, True, False),
        ("cure_gamma", "alpha", False, False),
        ("cure_gamma", "alpha", True, True),
        ("cure_gamma", "alpha", True, False),
        ("cure_lognormal", "sigma", False, False),
        ("cure_lognormal", "sigma", True, True),
        ("cure_lognormal", "sigma", False, True),
        ("cure_loglogistic", "alpha", False, False),
        ("cure_loglogistic", "alpha", True, True),
        ("cure_weibull_ph", "alpha", False, False),
        ("cure_weibull_ph", "alpha", True, True),
    ],
)
def test_cure_model_initial_log_density(model_cure, model_shape, family, shape):
    model = cure_model(model_cure, model_shape, family, shape)
    point = model.backend.model.initial_point()
    assert np.isfinite(model.backend.model.compile_logp()(point))
    assert np.isfinite(model.backend.model.compile_dlogp()(point)).all()


@pytest.mark.parametrize("model_kappa", [False, True])
@pytest.mark.parametrize(
    "family, others",
    [
        ("ordered_beta", []),
        ("zero_one_inflated_beta", []),
        ("zero_one_inflated_beta", ["coi"]),
        ("zero_one_inflated_beta", ["zoi", "coi"]),
    ],
)
def test_bounded_beta_model_initial_log_density(zero_one_data, family, others, model_kappa):
    model = bounded_beta_model(zero_one_data, family, others, model_kappa)
    point = model.backend.model.initial_point()
    assert np.isfinite(model.backend.model.compile_logp()(point))
    assert np.isfinite(model.backend.model.compile_dlogp()(point)).all()


@pytest.mark.parametrize("coi", [0.0, 1.0])
def test_zero_one_inflated_beta_fixed_coi(zero_one_data, coi):
    # Fixing 'coi' gives a zero-inflated (coi = 0) or one-inflated (coi = 1) beta.
    boundary = 1 - coi
    data = zero_one_data[zero_one_data["y"] != boundary]
    model = bmb.Model("y ~ x", data, family="zero_one_inflated_beta", priors={"coi": coi})
    model.build()
    pm_model = model.backend.model
    assert "coi" not in {rv.name for rv in pm_model.free_RVs}
    assert "coi" in {var.name for var in pm_model.data_vars}
    point = pm_model.initial_point()
    assert np.isfinite(pm_model.compile_logp()(point))


def test_offset_contributes_to_linear_predictor():
    data = pd.DataFrame({"events": [1, 1], "exposure": [1.0, 100.0]})
    model = bmb.Model("events ~ offset(np.log(exposure))", data, family="poisson")
    model.build()

    with model.backend.model:
        mu = pm.draw(model.backend.model["mu"], draws=1, random_seed=121195)

    np.testing.assert_allclose(mu[1] / mu[0], 100)

    new_data = pd.DataFrame({"events": [1, 1], "exposure": [10.0, 1000.0]})
    prediction_data, _, _ = model.backend._build_new_data(
        new_data, purpose="prediction", kind="response_params"
    )
    np.testing.assert_allclose(
        prediction_data["offset(np.log(exposure))_data"], np.log(new_data["exposure"])
    )


def test_ordered_beta_response_receives_transformed_cutpoints(zero_one_data):
    model = bmb.Model("y ~ x", zero_one_data, family="ordered_beta")
    model.build()
    pm_model = model.backend.model
    response_node = pm_model["y"].owner
    _, _, c0, c1 = response_node.op.dist_params(response_node)
    cut0 = pm_model.rvs_to_values[pm_model["cut0"]]
    logdelta = pm_model.rvs_to_values[pm_model["logdelta"]]
    outputs = pm_model.replace_rvs_by_values([c0, c1])
    evaluate = pytensor.function([cut0, logdelta], outputs, on_unused_input="ignore")
    c0, c1 = evaluate(-1.5, 0.7)
    np.testing.assert_allclose(np.squeeze(c0), -1.5)
    np.testing.assert_allclose(np.squeeze(c1), -1.5 + np.exp(0.7))

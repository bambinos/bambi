# Scope
# - DATA_TYPE = NUMERIC, RESPONSE_NDIM = 0, all parameter ndim = 0
# - cure families and event-time cases belong in test_survival.py
# - cover configurations across families, e.g. t for interactions, LogNormal for splines
#
# Model configurations
# - common effects: intercept only, predictor zero, slope only, categorical only,
#   numeric + categorical, cell means with a covariate
# - interactions: numeric x numeric, numeric x categorical, categorical x categorical
#   - full factorial with and without intercept, interaction-only cell means
#   - treatment and sum coding, e.g. S(race) * S(object) + (S(race) * S(object) | subject)
#   - center_predictors=False, integer predictor designated categorical
# - group-specific only and common + group-specific
#   - varying intercepts, numeric and categorical slopes, varying interaction
#   - crossed and nested groups, slopes with and without a group intercept
#   - 0 + floor + log_u + (0 + floor | county)
#   - implicit vs split group intercept, e.g. (x | g) and (1 | g) + (0 + x | g)
#   - sparse vs dense, mixed centered and noncentered terms and parameters
# - common and group-specific offsets, e.g. log exposure for counts
# - poly(x, 2), piecewise linear with a fixed knot
# - bs() as a common or varying effect
# - cr(), cc(), tp(): centered and uncentered, by-group with shared or separate curvature parameters
# - HSGP: one and two predictors, grouped and ungrouped, multiple terms in one formula
#   - shared vs group-specific covariance, isotropic vs anisotropic
# - distributional formulas: marginal, intercept-only, fixed and predictor-dependent
#   parameters, distinct predictors and links, group effects on an auxiliary parameter
#   - different spline bases for location and scale
# - nonlinear formulas: additive + nonlinear terms, shared coefficients, parameter chains
#   - marginal and modeled coefficients, varying coefficient, nonlinear auxiliary used by parent
# - dropna across parent, auxiliary, and response-side inputs
# - censored: left, right, uncensored
# - truncated and constrained: lower, upper, two-sided; column bounds for truncation
# - weighted responses
# - bounded counts: constant or varying trials
# - mixtures: fixed or modeled hurdle/inflation probability, both zero and nonzero outcomes
#   - beta with boundary mass: 0, interior, 1, with modeled precision or inflation
# - circular response: modeled concentration and observations near the wraparound
# - optional custom scalar likelihood with fit and prediction
#
# What to test for every fitted model
# - fit builds the model on first call; reuse the same fit for downstream checks
# - posterior output: coefficient and observation coordinates, include_response_params,
#   omit_offsets, nonlinear intermediates filtered, fitted rows aligned after dropna
# - response parameters and response draws in and out of sample
#   - fit with include_response_params vs predict() from the same posterior
#   - new rows with predictors only; changed trials or bounds where required
#   - known and unseen groups, repeated unseen labels, group effects disabled
#   - reuse fitted spline/HSGP bases on new rows
#   - ordinary vs conditional draws for censored and truncated responses
#   - support for bounded, constrained, circular, and mixture responses
# - compute_log_likelihood() and compute_log_prior() from fit output
#   - pointwise likelihood on fitted and new observations, including response-side data
# - r2_score(): adds missing response parameters or raises for unsupported responses
# - real_sampling for recovery, e.g. a nonlinear coefficient or asymmetric Laplace quantile
#
# What to test elsewhere
# - construction: priors for each term type and aliases reaching the PyMC model
# - construction: formula validation and graph values
# - without fitting: initial density and gradient
# - fixed draws: numerical predictions, log densities, moments, R² formulas and fallbacks
# - prior predictive needs a built model
# - once across the suite: sampler selection, generic prediction options, deprecations


import numpy as np
import pandas as pd
import pymc as pm
import pytest
from scipy.stats import laplace_asymmetric

import bambi as bmb


class FittedModelChecks:
    @staticmethod
    def check_fitted_model(model, idata, new_data, *, predictors, r2_supported=True):
        response = model.response_term.label
        parent = model.family.likelihood.parent

        fitted_params = model.predict(idata, kind="response_params", inplace=False)
        new_params = model.predict(
            idata, data=predictors, kind="response_params", inplace=False, random_seed=321
        )
        fitted = model.predict(idata, kind="response", inplace=False, random_seed=321)
        predicted = model.predict(
            idata, data=predictors, kind="response", inplace=False, random_seed=321
        )

        model.compute_log_likelihood(fitted)
        model.compute_log_likelihood(predicted, data=new_data)
        prior = model.compute_log_prior(idata, inplace=False).log_prior

        if r2_supported:
            r2_idata = idata.copy()
            r2 = model.r2_score(r2_idata, summary=False)
        else:
            with pytest.raises(NotImplementedError, match="R² is not available"):
                model.r2_score(idata)

        chains = idata.posterior.sizes["chain"]
        draws = idata.posterior.sizes["draw"]
        prediction_cases = (
            (
                fitted.posterior_predictive[response],
                fitted_params.posterior[parent],
                fitted.log_likelihood[response],
                idata.observed_data.sizes["__obs__"],
            ),
            (
                predicted.predictions[response],
                new_params.predictions[parent],
                predicted.log_likelihood[response],
                len(new_data),
            ),
        )
        for samples, params, likelihood, n_obs in prediction_cases:
            assert samples.dims == params.dims == likelihood.dims == ("chain", "draw", "__obs__")
            assert samples.shape == params.shape == likelihood.shape == (chains, draws, n_obs)
            assert np.isfinite(samples).all()
            assert np.isfinite(params).all()
            assert np.isfinite(likelihood).all()

        np.testing.assert_allclose(fitted.posterior[parent], fitted_params.posterior[parent])
        np.testing.assert_allclose(predicted.predictions[parent], new_params.predictions[parent])
        if r2_supported:
            assert parent in r2_idata.posterior
            assert r2.shape == (chains * draws,)
            assert np.all((0 <= r2) & (r2 <= 1))

        assert len(prior.data_vars) > 0
        for log_prior in prior.values():
            assert log_prior.dims[:2] == ("chain", "draw")
            assert log_prior.shape[:2] == (chains, draws)
            assert np.isfinite(log_prior).all()

        return fitted, predicted


@pytest.mark.usefixtures("mock_pymc_sample")
class TestGaussian(FittedModelChecks):
    @pytest.mark.parametrize(
        "rhs, coefficients",
        [
            ("0", ()),
            ("1", ("Intercept",)),
            ("0 + continuous", ("continuous",)),
            ("continuous", ("Intercept", "continuous")),
            ("threecats", ("Intercept", "threecats")),
            ("0 + threecats + continuous", ("threecats", "continuous")),
        ],
    )
    def test_common_effects(self, data_crossed, rhs, coefficients):
        rows = [5, 2, 8]
        new_data = data_crossed.iloc[rows]
        predictors = [name for name in coefficients if name != "Intercept"]

        model = bmb.Model(f"Y ~ {rhs}", data_crossed, center_predictors=False)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        fitted, predicted = self.check_fitted_model(
            model, idata, new_data, predictors=new_data[predictors]
        )

        assert set(idata.posterior) == {*coefficients, "sigma"}
        np.testing.assert_allclose(
            predicted.predictions["mu"], fitted.posterior["mu"].isel(__obs__=rows)
        )

    @pytest.mark.parametrize("sparse_dot", [False, True], ids=["dense", "sparse"])
    def test_crossed_groups(self, data_crossed, monkeypatch, sparse_dot):
        monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)
        data = data_crossed.assign(site=data_crossed.site.astype(str))
        first = data.iloc[0]
        new_data = data.iloc[[0, 12, 25]]
        unseen_data = pd.DataFrame(
            {
                "Y": [first.Y] * 3,
                "continuous": [first.continuous] * 3,
                "subj": [first.subj] * 3,
                "site": [first.site, "new", "new"],
            }
        )
        unseen_predictors = unseen_data.drop(columns="Y")

        model = bmb.Model("Y ~ continuous + (1 | site) + (0 + continuous | subj)", data)
        idata = model.fit(draws=100, chains=2, random_seed=123, omit_offsets=True)
        fixed = model.predict(
            idata, data=unseen_predictors, include_group_specific=False, inplace=False
        )
        predicted = model.predict(idata, data=unseen_predictors, inplace=False, random_seed=321)
        self.check_fitted_model(model, idata, new_data, predictors=new_data.drop(columns="Y"))

        with pytest.raises(ValueError, match="Cannot compute log likelihood for new groups"):
            model.compute_log_likelihood(idata, data=unseen_data, inplace=False)

        mean = predicted.predictions["mu"]
        posterior = idata.posterior
        expected_fixed = posterior["Intercept"] + posterior["continuous"] * first.continuous
        expected_known = (
            expected_fixed
            + posterior["1|site"].sel(site_dim=first.site)
            + posterior["continuous|subj"].sel(subj_dim=first.subj) * first.continuous
        )

        assert set(posterior["1|site"].coords["site_dim"].values) == set(data.site)
        assert "1|site_offset" not in posterior
        assert "continuous|subj_offset" not in posterior
        np.testing.assert_allclose(fixed.predictions["mu"].isel(__obs__=0), expected_fixed)
        np.testing.assert_allclose(mean.isel(__obs__=0), expected_known)
        np.testing.assert_allclose(mean.isel(__obs__=1), mean.isel(__obs__=2))

    def test_hsgp_prediction(self, data_1d_single_group):
        data = data_1d_single_group
        rows = [len(data) - 1, 0, len(data) // 2]
        new_data = data.iloc[rows]

        model = bmb.Model("y ~ 0 + hsgp(x, m=5, c=1.5)", data)
        idata = model.fit(draws=100, chains=2, random_seed=123, include_response_params=True)
        _, predicted = self.check_fitted_model(model, idata, new_data, predictors=new_data[["x"]])

        np.testing.assert_allclose(
            predicted.predictions["mu"], idata.posterior["mu"].isel(__obs__=rows)
        )

    def test_nonlinear_parameters(self):
        data = pd.DataFrame(
            {
                "distance": [0.0, 0.5, 1.0, 1.5],
                "attempts": [20, 40, 80, 160],
                "success_rate": [0.42, 0.38, 0.33, 0.29],
            }
        )
        rows = [2, 0]
        new_data = data.iloc[rows]

        formula = bmb.Formula(
            "success_rate ~ p_angle * p_distance",
            "sigma ~ 0.5 * log(1 + mu ** 2 / attempts + sigma_y ** 2)",
            "p_distance ~ 1 + distance",
            nlpars=("p_angle", "p_distance", "sigma_y"),
        )
        model = bmb.Model(formula, data, center_predictors=False)
        idata = model.fit(draws=100, chains=2, random_seed=123, include_response_params=True)
        _, predicted = self.check_fitted_model(
            model, idata, new_data, predictors=new_data[["distance", "attempts"]]
        )

        assert {"mu", "sigma", "p_angle", "p_distance_Intercept", "sigma_y"} <= set(idata.posterior)
        assert "p_distance" not in idata.posterior

        parameters = ("mu", "sigma")
        for parameter in parameters:
            np.testing.assert_allclose(
                predicted.predictions[parameter], idata.posterior[parameter].isel(__obs__=rows)
            )

    def test_censored_prediction(self):
        data = pd.DataFrame(
            {
                "x": [-1.0, 0.0, 1.0],
                "y": [-0.5, 0.0, 0.5],
                "status": ["left", "none", "right"],
            }
        )
        new_data = data.assign(x=[-0.9, 0.1, 0.9], y=[-0.75, 0.0, 0.75])

        model = bmb.Model("censored(y, status) ~ x", data)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        fitted_conditional = model.predict(
            idata, kind="response_conditional", inplace=False, random_seed=321
        )
        new_conditional = model.predict(
            idata, data=new_data, kind="response_conditional", inplace=False, random_seed=321
        )
        fitted, predicted = self.check_fitted_model(
            model, idata, new_data, predictors=new_data[["x"]], r2_supported=False
        )

        prediction_cases = (
            (
                fitted.posterior_predictive["y"],
                fitted_conditional.posterior_predictive["y"],
                data.y,
            ),
            (predicted.predictions["y"], new_conditional.predictions["y"], new_data.y),
        )
        for ordinary, conditional, limits in prediction_cases:
            assert conditional.shape == ordinary.shape
            assert (conditional.isel(__obs__=0) <= limits.iloc[0]).all()
            assert (conditional.isel(__obs__=2) >= limits.iloc[2]).all()
            assert (ordinary.isel(__obs__=0) > limits.iloc[0]).any()
            assert (ordinary.isel(__obs__=2) < limits.iloc[2]).any()

    def test_truncated_prediction(self):
        data = pd.DataFrame(
            {
                "x": [-1.0, 0.0, 1.0],
                "y": [-0.5, 0.0, 0.5],
                "lower": [-1.0, -1.5, -2.0],
                "upper": [1.0, 1.5, 2.0],
            }
        )
        new_data = data.iloc[[2, 0]].assign(lower=-0.75, upper=0.75)

        model = bmb.Model("truncated(y, lower, upper) ~ x", data)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        fitted_conditional = model.predict(
            idata, kind="response_conditional", inplace=False, random_seed=321
        )
        new_conditional = model.predict(
            idata, data=new_data, kind="response_conditional", inplace=False, random_seed=321
        )
        fitted, predicted = self.check_fitted_model(
            model, idata, new_data, predictors=new_data[["x"]], r2_supported=False
        )

        prediction_cases = (
            (fitted.posterior_predictive["y"], fitted_conditional.posterior_predictive["y"], data),
            (predicted.predictions["y"], new_conditional.predictions["y"], new_data),
        )
        for ordinary, conditional, bounds in prediction_cases:
            lower = bounds.lower.to_numpy()
            upper = bounds.upper.to_numpy()
            assert conditional.shape == ordinary.shape
            assert ((conditional >= lower) & (conditional <= upper)).all()
            assert ((ordinary < lower) | (ordinary > upper)).any()

    @pytest.mark.parametrize(
        "bounds, lower, upper",
        [
            ("lb=-0.75", -0.75, np.inf),
            ("ub=0.75", -np.inf, 0.75),
            ("-0.75, 0.75", -0.75, 0.75),
        ],
        ids=["lower", "upper", "two-sided"],
    )
    def test_constrained_prediction(self, bounds, lower, upper):
        data = pd.DataFrame({"x": [-1.0, 0.0, 1.0], "y": [-0.5, 0.0, 0.5]})
        new_data = pd.DataFrame({"x": [0.25, -0.25], "y": [0.1, -0.1]})

        model = bmb.Model(f"constrained(y, {bounds}) ~ x", data)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        fitted, predicted = self.check_fitted_model(
            model, idata, new_data, predictors=new_data[["x"]], r2_supported=False
        )

        response_draws = (fitted.posterior_predictive["y"], predicted.predictions["y"])
        for draws in response_draws:
            assert ((draws >= lower) & (draws <= upper)).all()


@pytest.mark.usefixtures("mock_pymc_sample")
class TestStudentT(FittedModelChecks):
    @pytest.mark.parametrize(
        "rhs, interaction",
        [
            ("threecats * fourcats", "threecats:fourcats"),
            ("continuous * dummy", "continuous:dummy"),
            ("continuous * threecats", "continuous:threecats"),
        ],
    )
    def test_interactions(self, data_crossed, rhs, interaction):
        rows = [24, 15, 72]
        new_data = data_crossed.iloc[rows]

        model = bmb.Model(f"Y ~ {rhs}", data_crossed, family="t")
        idata = model.fit(draws=100, chains=2, random_seed=123, include_response_params=True)
        _, predicted = self.check_fitted_model(
            model, idata, new_data, predictors=new_data.drop(columns="Y")
        )

        assert {interaction, "mu", "sigma", "nu"} <= set(idata.posterior)
        assert (idata.posterior["nu"] > 0).all()
        np.testing.assert_allclose(
            predicted.predictions["mu"], idata.posterior["mu"].isel(__obs__=rows)
        )

    def test_group_specific_cell_means(self, data_crossed):
        data = data_crossed.assign(site=data_crossed.site.astype(str))
        new_data = data.iloc[[0, 15, 72]]
        predictors = new_data[["threecats", "site"]]

        model = bmb.Model("Y ~ 0 + (0 + threecats | site)", data, family="t")
        idata = model.fit(draws=100, chains=2, random_seed=123, omit_offsets=False)
        _, predicted = self.check_fitted_model(model, idata, new_data, predictors=predictors)

        coefficients = idata.posterior["threecats|site"]
        assert "threecats|site_offset" in idata.posterior
        assert list(coefficients.coords["threecats_dim"].values) == ["a", "b", "c"]
        for i, row in enumerate(predictors.itertuples(index=False)):
            np.testing.assert_allclose(
                predicted.predictions["mu"].isel(__obs__=i),
                coefficients.sel(threecats_dim=row.threecats, site_dim=row.site),
            )

    def test_distributional_group_effects_with_missing_data(self, data_random_n100):
        data = data_random_n100.copy()
        data.loc[1, "continuous2"] = np.nan
        data.loc[3, "continuous3"] = np.nan
        retained = data.drop(index=[1, 3])
        rows = [5, 0, 1]
        new_data = retained.iloc[rows]
        predictors = new_data[["continuous2", "continuous3", "binary_cat"]]

        formula = bmb.Formula(
            "continuous1 ~ continuous2 + (1 | binary_cat)",
            "sigma ~ continuous3 + (1 | binary_cat)",
        )
        model = bmb.Model(formula, data, family="t", dropna=True, noncentered={"sigma": False})
        idata = model.fit(
            draws=100, chains=2, random_seed=123, omit_offsets=False, include_response_params=True
        )
        _, predicted = self.check_fitted_model(model, idata, new_data, predictors=predictors)

        posterior = idata.posterior
        assert "1|binary_cat_offset" in posterior
        assert "sigma_1|binary_cat_offset" not in posterior
        np.testing.assert_array_equal(idata.observed_data["continuous1"], retained["continuous1"])
        parameters = ("mu", "sigma")
        for parameter in parameters:
            np.testing.assert_allclose(
                predicted.predictions[parameter], posterior[parameter].isel(__obs__=rows)
            )


@pytest.mark.usefixtures("mock_pymc_sample")
class TestLaplace(FittedModelChecks):
    def test_polynomial_and_piecewise_predictors(self, data_n100):
        rows = [5, 2, 8]
        new_data = data_n100.iloc[rows]
        knot_data = pd.DataFrame({"y2": [0.5, 0.5, 0.5], "y3": [-0.25, 0.25, 0.75]})

        formula = "y1 ~ poly(y2, 2) + y2:y3 + I(abs(y3 - 0.25))"
        model = bmb.Model(formula, data_n100, family="laplace")
        idata = model.fit(draws=100, chains=2, random_seed=123, include_response_params=True)
        at_knot = model.predict(idata, data=knot_data, inplace=False).predictions["mu"]
        _, predicted = self.check_fitted_model(
            model, idata, new_data, predictors=new_data[["y2", "y3"]]
        )

        second_difference = (
            at_knot.isel(__obs__=0) + at_knot.isel(__obs__=2) - (2 * at_knot.isel(__obs__=1))
        )

        np.testing.assert_allclose(
            predicted.predictions["mu"], idata.posterior["mu"].isel(__obs__=rows)
        )
        np.testing.assert_allclose(second_difference, idata.posterior["I(abs(y3 - 0.25))"])

    def test_distributional_scale(self, data_n100):
        data = data_n100
        new_data = data.iloc[[5, 2, 8]].assign(y2=[-0.2, 0.1, 0.3])
        formula = bmb.Formula("y1 ~ y2", "b ~ 1")

        model = bmb.Model(formula, data, family="laplace")
        idata = model.fit(draws=100, chains=2, random_seed=123)
        _, predicted = self.check_fitted_model(model, idata, new_data, predictors=new_data[["y2"]])

        scale = predicted.predictions["b"]
        expected = np.exp(idata.posterior["b_Intercept"].to_numpy())[..., None]
        np.testing.assert_allclose(scale, np.broadcast_to(expected, scale.shape))


@pytest.mark.usefixtures("mock_pymc_sample")
class TestExGaussian(FittedModelChecks):
    def test_sum_coded_varying_interaction(self, data_crossed):
        data = data_crossed
        rows = [24, 15, 72]
        new_data = data.iloc[rows]
        predictors = new_data[["threecats", "fourcats", "site", "subj"]]
        formula = "Y ~ S(threecats) * S(fourcats) + " "(S(threecats):S(fourcats) | site:subj)"

        model = bmb.Model(formula, data, family="exgaussian")
        idata = model.fit(draws=100, chains=2, random_seed=123, include_response_params=True)
        _, predicted = self.check_fitted_model(model, idata, new_data, predictors=predictors)

        assert "S(threecats):S(fourcats)|site:subj" in idata.posterior
        assert (idata.posterior["nu"] > 0).all()
        np.testing.assert_allclose(
            predicted.predictions["mu"], idata.posterior["mu"].isel(__obs__=rows)
        )


class TestAsymmetricLaplace(FittedModelChecks):
    @pytest.mark.real_sampling
    def test_recovers_upper_quantile(self):
        rng = np.random.default_rng(123)
        x = np.linspace(-1, 1, 240)
        kappa = np.sqrt(3)
        noise = laplace_asymmetric.rvs(kappa, scale=0.3, size=len(x), random_state=rng)
        data = pd.DataFrame({"x": x, "y": 0.4 + 0.8 * x + noise})
        new_data = data.iloc[[15, 75, 120]]

        model = bmb.Model(
            "y ~ x", data, family="asymmetriclaplace", priors={"kappa": kappa, "b": 1 / 0.3}
        )
        idata = model.fit(
            draws=100, tune=300, chains=2, cores=1, random_seed=123, inference_method="pymc"
        )
        self.check_fitted_model(model, idata, new_data, predictors=new_data[["x"]])

        assert idata.posterior["Intercept"].mean().item() == pytest.approx(0.4, abs=0.15)
        assert idata.posterior["x"].mean().item() == pytest.approx(0.8, abs=0.2)


@pytest.mark.usefixtures("mock_pymc_sample")
class TestExponential(FittedModelChecks):
    def test_weighted_offset_with_missing_weights(self, data_n100):
        data = data_n100.assign(
            y=np.exp(0.3 * data_n100.y1),
            weight=np.linspace(0.5, 1.5, len(data_n100)),
        )
        data.loc[1, "weight"] = np.nan
        retained = data.drop(index=1)
        rows = [5, 2, 8]
        new_data = retained.iloc[rows]
        predictors = new_data[["y2", "y3"]]

        model = bmb.Model(
            "weighted(y, weight) ~ y2 + offset(y3)", data, family="exponential", dropna=True
        )
        idata = model.fit(draws=100, chains=2, random_seed=123)
        reweighted = model.compute_log_likelihood(
            idata, data=new_data.assign(weight=2 * new_data.weight), inplace=False
        )
        fitted, predicted = self.check_fitted_model(model, idata, new_data, predictors=predictors)

        np.testing.assert_array_equal(idata.observed_data["y"], retained.y)
        log_likelihood = fitted.log_likelihood["y"].isel(__obs__=rows)
        np.testing.assert_allclose(predicted.log_likelihood["y"], log_likelihood)
        np.testing.assert_allclose(reweighted.log_likelihood["y"], 2 * log_likelihood)
        assert (predicted.predictions["y"] > 0).all()


@pytest.mark.usefixtures("mock_pymc_sample")
class TestGamma(FittedModelChecks):
    def test_varying_b_spline(self, grouped_smooth_data):
        data = grouped_smooth_data.assign(y=np.exp(0.3 * grouped_smooth_data.y))
        rows = [12, 4, 20]
        new_data = data.iloc[rows]

        model = bmb.Model(
            "y ~ group + (0 + bs(x, df=4) | group)",
            data,
            family="gamma",
            link="log",
            priors={"alpha": 3.0},
        )
        idata = model.fit(draws=100, chains=2, random_seed=123, include_response_params=True)
        _, predicted = self.check_fitted_model(
            model, idata, new_data, predictors=new_data[["x", "group"]]
        )

        np.testing.assert_allclose(
            predicted.predictions["mu"], idata.posterior["mu"].isel(__obs__=rows)
        )
        assert (predicted.predictions["y"] > 0).all()

    def test_factorial_without_intercept(self, data_crossed):
        data = data_crossed.assign(y=np.exp(0.2 * data_crossed.Y))
        new_data = data.iloc[[24, 15, 72]]

        model = bmb.Model(
            "y ~ 0 + threecats * fourcats",
            data,
            family="gamma",
            link="log",
            priors={"alpha": 3.0},
        )
        idata = model.fit(draws=100, chains=2, random_seed=123)
        _, predicted = self.check_fitted_model(
            model, idata, new_data, predictors=new_data[["threecats", "fourcats"]]
        )

        assert list(idata.posterior.coords["threecats_dim"].values) == ["a", "b", "c"]
        assert "threecats:fourcats" in idata.posterior
        assert (predicted.predictions["y"] > 0).all()


@pytest.mark.usefixtures("mock_pymc_sample")
class TestLogNormal(FittedModelChecks):
    def test_distributional_splines(self, smooth_data):
        data = smooth_data.assign(y=np.exp(0.2 * smooth_data.y))
        rows = [12, 4, 20]
        new_data = data.iloc[rows]

        formula = bmb.Formula("y ~ bs(x, df=5)", "sigma ~ cr(x, df=4)")
        model = bmb.Model(
            formula, data, family="lognormal", link={"mu": "identity", "sigma": "logexpm1"}
        )
        idata = model.fit(draws=100, chains=2, random_seed=123, include_response_params=True)
        fitted, predicted = self.check_fitted_model(
            model, idata, new_data, predictors=new_data[["x"]]
        )

        parameters = ("mu", "sigma")
        for parameter in parameters:
            np.testing.assert_allclose(fitted.posterior[parameter], idata.posterior[parameter])
            np.testing.assert_allclose(
                predicted.predictions[parameter], idata.posterior[parameter].isel(__obs__=rows)
            )

    def test_cell_means_with_varying_categorical_slope(self, data_crossed):
        data = pd.DataFrame(
            {
                "y": np.exp(0.2 * data_crossed.Y),
                "floor": data_crossed.threecats,
                "log_u": data_crossed.continuous,
                "county": data_crossed.site.astype(str),
            }
        )
        rows = [24, 15, 72]
        new_data = data.iloc[rows]

        model = bmb.Model("y ~ 0 + floor + log_u + (0 + floor | county)", data, family="lognormal")
        idata = model.fit(draws=100, chains=2, random_seed=123, include_response_params=True)
        _, predicted = self.check_fitted_model(
            model, idata, new_data, predictors=new_data[["floor", "log_u", "county"]]
        )

        assert idata.posterior["floor|county"].dims == ("chain", "draw", "county_dim", "floor_dim")
        np.testing.assert_allclose(
            predicted.predictions["mu"], idata.posterior["mu"].isel(__obs__=rows)
        )


@pytest.mark.usefixtures("mock_pymc_sample")
class TestLogLogistic(FittedModelChecks):
    def test_two_grouped_hsgp_terms(self, data_2d_multiple_groups):
        data = data_2d_multiple_groups
        data = data.assign(outcome=np.exp(0.2 * np.tanh(data.outcome)))
        rows = [len(data) - 1, 0, len(data) // 2]
        new_data = data.iloc[rows]
        formula = (
            "outcome ~ x + hsgp(x, y, by=group, m=3, c=1.5, share_cov=False, iso=False)"
            " + hsgp(x, y, by=group, m=2, c=1.5)"
        )

        model = bmb.Model(formula, data, family="loglogistic", priors={"alpha": 0.25})
        idata = model.fit(draws=100, chains=2, random_seed=123, include_response_params=True)
        _, predicted = self.check_fitted_model(
            model, idata, new_data, predictors=new_data[["x", "y", "group"]]
        )

        np.testing.assert_allclose(
            predicted.predictions["mu"], idata.posterior["mu"].isel(__obs__=rows)
        )
        assert (predicted.predictions["outcome"] > 0).all()


@pytest.mark.usefixtures("mock_pymc_sample")
class TestWald(FittedModelChecks):
    def test_inverse_squared_link(self, data_n100):
        data = data_n100.assign(y=np.exp(0.3 * data_n100.y1), y2=np.tanh(data_n100.y2))
        new_data = data.iloc[[4, 12, 28]].assign(y2=[-0.5, 0.0, 0.5])
        priors = {
            "Intercept": bmb.Prior("Normal", mu=1, sigma=0.1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.1),
            "lam": 2.0,
        }

        model = bmb.Model("y ~ y2", data, family="wald", priors=priors, center_predictors=False)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        _, predicted = self.check_fitted_model(model, idata, new_data, predictors=new_data[["y2"]])

        intercept = idata.posterior["Intercept"].to_numpy()[..., None]
        slope = idata.posterior["y2"].to_numpy()[..., None]
        expected = 1 / np.sqrt(intercept + slope * new_data.y2.to_numpy())
        np.testing.assert_allclose(predicted.predictions["mu"], expected)
        assert (predicted.predictions["y"] > 0).all()


@pytest.mark.usefixtures("mock_pymc_sample")
class TestWeibull(FittedModelChecks):
    def test_shared_uncentered_group_smooth(self, grouped_smooth_data):
        data = grouped_smooth_data.assign(y=np.exp(0.2 * grouped_smooth_data.y))
        rows = [12, 4, 20]
        new_data = data.iloc[rows]
        formula = "y ~ 0 + cr(x, df=5, by=group, center=False, shared=True)"

        model = bmb.Model(formula, data, family="weibull", priors={"alpha": 2.0})
        idata = model.fit(draws=100, chains=2, random_seed=123, include_response_params=True)
        _, predicted = self.check_fitted_model(
            model, idata, new_data, predictors=new_data[["x", "group"]]
        )

        np.testing.assert_allclose(
            predicted.predictions["mu"], idata.posterior["mu"].isel(__obs__=rows)
        )
        assert (predicted.predictions["y"] > 0).all()


@pytest.mark.usefixtures("mock_pymc_sample")
class TestWeibullPH(FittedModelChecks):
    def test_modeled_shape(self, data_n100):
        data = data_n100.assign(y=np.exp(0.2 * data_n100.y1))
        new_data = data.iloc[[2, 4, 8]].assign(y3=[-0.5, 0.0, 0.5])
        formula = bmb.Formula("y ~ y2", "alpha ~ y3")
        priors = {
            "common": bmb.Prior("Normal", mu=0, sigma=0.25),
            "alpha": {
                "Intercept": bmb.Prior("Normal", mu=np.log(2), sigma=0.15),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.15),
            },
        }

        model = bmb.Model(formula, data, family="weibull_ph", priors=priors)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        _, predicted = self.check_fitted_model(
            model, idata, new_data, predictors=new_data[["y2", "y3"]]
        )

        assert (predicted.predictions["lam"] > 0).all()
        assert (predicted.predictions["alpha"] > 0).all()
        assert (predicted.predictions["y"] > 0).all()


@pytest.mark.usefixtures("mock_pymc_sample")
class TestHurdleGamma(FittedModelChecks):
    def test_cyclic_smooth(self, zi_continuous_data):
        data = zi_continuous_data
        new_data = data.iloc[[4, 45]].copy()
        periodic_rows = new_data.assign(x=new_data.x + 4)
        new_data = pd.concat([new_data, periodic_rows], ignore_index=True)

        model = bmb.Model(
            "y ~ cc(x, period=4, df=5)",
            data,
            family="hurdle_gamma",
            priors={"alpha": 2.0, "psi": 0.6},
        )
        idata = model.fit(draws=100, chains=2, random_seed=123)
        _, predicted = self.check_fitted_model(model, idata, new_data, predictors=new_data[["x"]])

        mean = predicted.predictions["mu"].to_numpy()
        samples = predicted.predictions["y"]
        np.testing.assert_allclose(mean[..., :2], mean[..., 2:])
        assert (samples >= 0).all()
        assert (samples == 0).any() and (samples > 0).any()


@pytest.mark.usefixtures("mock_pymc_sample")
class TestHurdleLogNormal(FittedModelChecks):
    def test_modeled_hurdle_probability(self, zi_continuous_data):
        data = zi_continuous_data
        new_data = data.iloc[[4, 45, 65]]
        formula = bmb.Formula("y ~ x", "psi ~ x")

        model = bmb.Model(formula, data, family="hurdle_lognormal")
        idata = model.fit(draws=100, chains=2, random_seed=123)
        _, predicted = self.check_fitted_model(model, idata, new_data, predictors=new_data[["x"]])

        probability = predicted.predictions["psi"]
        samples = predicted.predictions["y"]
        assert ((0 < probability) & (probability < 1)).all()
        assert (samples >= 0).all()
        assert (samples == 0).any() and (samples > 0).any()


@pytest.mark.usefixtures("mock_pymc_sample")
class TestBeta(FittedModelChecks):
    def test_probit_with_modeled_precision(self, data_n100):
        data = pd.DataFrame({"y": 0.5 + 0.25 * np.tanh(data_n100.y1), "x": data_n100.y2})
        new_data = data.iloc[[4, 12, 28]].assign(x=[-0.5, 0.0, 0.5])
        formula = bmb.Formula("y ~ x", "kappa ~ x")
        priors = {"common": bmb.Prior("Normal", mu=0, sigma=0.5)}

        model = bmb.Model(formula, data, family="beta", link="probit", priors=priors)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        _, predicted = self.check_fitted_model(model, idata, new_data, predictors=new_data[["x"]])

        samples = predicted.predictions["y"]
        assert ((0 <= samples) & (samples <= 1)).all()
        assert (predicted.predictions["kappa"] > 0).all()


@pytest.mark.usefixtures("mock_pymc_sample")
class TestOrderedBeta(FittedModelChecks):
    def test_modeled_precision_with_boundary_mass(self, zero_one_data):
        data = zero_one_data
        new_data = data.iloc[[0, 10, 30]]
        formula = bmb.Formula("y ~ x", "kappa ~ x")

        model = bmb.Model(formula, data, family="ordered_beta")
        idata = model.fit(draws=100, chains=2, random_seed=123)
        _, predicted = self.check_fitted_model(model, idata, new_data, predictors=new_data[["x"]])

        samples = predicted.predictions["y"]
        assert ((0 <= samples) & (samples <= 1)).all()
        assert (samples == 0).any() and (samples == 1).any()
        assert ((0 < samples) & (samples < 1)).any()


@pytest.mark.usefixtures("mock_pymc_sample")
class TestZeroOneInflatedBeta(FittedModelChecks):
    def test_modeled_boundary_probability(self, zero_one_data):
        data = zero_one_data
        new_data = data.iloc[[0, 10, 30]]
        formula = bmb.Formula("y ~ x", "zoi ~ x")

        model = bmb.Model(formula, data, family="zero_one_inflated_beta", priors={"coi": 0.4})
        idata = model.fit(draws=100, chains=2, random_seed=123)
        _, predicted = self.check_fitted_model(model, idata, new_data, predictors=new_data[["x"]])

        samples = predicted.predictions["y"]
        assert ((0 <= samples) & (samples <= 1)).all()
        assert (samples == 0).any() and (samples == 1).any()
        assert ((0 < samples) & (samples < 1)).any()


@pytest.mark.usefixtures("mock_pymc_sample")
class TestVonMises(FittedModelChecks):
    def test_modeled_concentration_across_wraparound(self):
        x = np.linspace(-1, 1, 30)
        angles = (np.pi + 0.4 * x + np.pi) % (2 * np.pi) - np.pi
        data = pd.DataFrame({"x": x, "angle": angles})
        new_data = pd.DataFrame({"x": [-0.2, 0.2], "angle": [3.1, -3.1]})
        formula = bmb.Formula("angle ~ x", "kappa ~ x")

        model = bmb.Model(formula, data, family="vonmises")
        idata = model.fit(draws=100, chains=2, random_seed=123)
        _, predicted = self.check_fitted_model(model, idata, new_data, predictors=new_data[["x"]])

        samples = predicted.predictions["angle"]
        assert ((-np.pi <= samples) & (samples <= np.pi)).all()
        assert (predicted.predictions["kappa"] > 0).all()


@pytest.mark.usefixtures("mock_pymc_sample")
class TestPoisson(FittedModelChecks):
    @pytest.mark.parametrize(
        "group_terms",
        ["(continuous2 | categorical1)", "(1 | categorical1) + (0 + continuous2 | categorical1)"],
        ids=["implicit-intercept", "split-intercept"],
    )
    def test_grouped_model_with_log_exposure(self, data_random_n100, group_terms):
        data = data_random_n100.assign(exposure=0.5 + data_random_n100.count2)
        rows = [4, 12, 28]
        new_data = data.iloc[rows].copy()
        new_data["exposure"] *= 2
        formula = f"count1 ~ binary_num + offset(log(exposure)) + {group_terms}"

        model = bmb.Model(formula, data, family="poisson", categorical=["binary_num"])
        idata = model.fit(draws=100, chains=2, random_seed=123)
        fitted, predicted = self.check_fitted_model(
            model,
            idata,
            new_data,
            predictors=new_data[["binary_num", "exposure", "continuous2", "categorical1"]],
        )

        assert "binary_num_dim_reduced" in idata.posterior.coords
        np.testing.assert_allclose(
            predicted.predictions["mu"], 2 * fitted.posterior["mu"].isel(__obs__=rows)
        )
        assert (predicted.predictions["count1"] >= 0).all()


@pytest.mark.usefixtures("mock_pymc_sample")
class TestNegativeBinomial(FittedModelChecks):
    def test_cell_means_for_categorical_interaction(self, data_crossed):
        data = data_crossed.assign(count=np.rint(np.exp(0.25 * data_crossed.Y)).astype(int))
        new_data = data.iloc[[24, 15, 72]]

        model = bmb.Model("count ~ 0 + threecats:fourcats", data, family="negativebinomial")
        idata = model.fit(draws=100, chains=2, random_seed=123)
        _, predicted = self.check_fitted_model(
            model, idata, new_data, predictors=new_data[["threecats", "fourcats"]]
        )

        coefficient = idata.posterior["threecats:fourcats"]
        assert coefficient.dims == ("chain", "draw", "threecats_dim", "fourcats_dim")
        assert (predicted.predictions["count"] >= 0).all()


@pytest.mark.usefixtures("mock_pymc_sample")
class TestHurdlePoisson(FittedModelChecks):
    def test_fixed_hurdle_probability(self, zi_count_data):
        data = zi_count_data
        new_data = data.iloc[[4, 45, 65]]
        priors = {
            "Intercept": bmb.Prior("Normal", mu=np.log(3), sigma=0.25),
            "x": bmb.Prior("Normal", mu=0, sigma=0.25),
            "psi": 0.55,
        }

        model = bmb.Model("y ~ x", data, family="hurdle_poisson", priors=priors)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        _, predicted = self.check_fitted_model(model, idata, new_data, predictors=new_data[["x"]])

        samples = predicted.predictions["y"]
        assert (samples == 0).any() and (samples > 0).any()
        assert (samples >= 0).all()


@pytest.mark.usefixtures("mock_pymc_sample")
class TestHurdleNegativeBinomial(FittedModelChecks):
    def test_modeled_dispersion_and_hurdle_probability(self, zi_count_data):
        data = zi_count_data
        new_data = data.iloc[[4, 45, 65]]
        formula = bmb.Formula("y ~ x", "alpha ~ 1", "psi ~ x")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=np.log(3), sigma=0.25),
            "x": bmb.Prior("Normal", mu=0, sigma=0.25),
            "alpha": {"Intercept": bmb.Prior("Normal", mu=np.log(2), sigma=0.25)},
        }

        model = bmb.Model(formula, data, family="hurdle_negativebinomial", priors=priors)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        _, predicted = self.check_fitted_model(model, idata, new_data, predictors=new_data[["x"]])

        samples = predicted.predictions["y"]
        assert (samples == 0).any() and (samples > 0).any()
        assert (predicted.predictions["alpha"] > 0).all()


@pytest.mark.usefixtures("mock_pymc_sample")
class TestZeroInflatedPoisson(FittedModelChecks):
    def test_centered_thin_plate_smooth_by_group(self, grouped_smooth_data):
        data = grouped_smooth_data.assign(count=np.rint(3 * (1 + grouped_smooth_data.y)).clip(0))
        rows = [12, 4, 20]
        new_data = data.iloc[rows]
        formula = "count ~ group + tp(x, df=4, by=group)"

        model = bmb.Model(formula, data, family="zero_inflated_poisson")
        idata = model.fit(draws=100, chains=2, random_seed=123, include_response_params=True)
        _, predicted = self.check_fitted_model(
            model, idata, new_data, predictors=new_data[["x", "group"]]
        )

        samples = predicted.predictions["count"]
        assert (samples == 0).any() and (samples > 0).any()
        np.testing.assert_allclose(
            predicted.predictions["mu"], idata.posterior["mu"].isel(__obs__=rows)
        )


@pytest.mark.usefixtures("mock_pymc_sample")
class TestZeroInflatedNegativeBinomial(FittedModelChecks):
    def test_shared_nonlinear_coefficient(self, zi_count_data):
        data = zi_count_data.assign(z=np.linspace(-1, 1, len(zi_count_data)))
        new_data = data.iloc[[4, 45, 65]]
        formula = bmb.Formula(
            "y ~ z + nl(a * x)",
            "psi ~ nl(a + z)",
            nlpars=("a",),
        )

        model = bmb.Model(
            formula,
            data,
            family="zero_inflated_negativebinomial",
            priors={"alpha": 2.0, "a": bmb.Prior("Normal", mu=0, sigma=0.4)},
        )
        idata = model.fit(draws=100, chains=2, random_seed=123)
        _, predicted = self.check_fitted_model(
            model, idata, new_data, predictors=new_data[["x", "z"]]
        )

        probability = predicted.predictions["psi"]
        samples = predicted.predictions["y"]
        assert "a" in idata.posterior
        assert ((0 < probability) & (probability < 1)).all()
        assert (samples == 0).any() and (samples > 0).any()


@pytest.mark.usefixtures("mock_pymc_sample")
class TestBinomial(FittedModelChecks):
    def test_changing_trial_counts(self, data_beetle):
        data = data_beetle
        rows = [0, 2, 4]
        new_data = data.iloc[rows].assign(n=[7, 19, 53])

        model = bmb.Model("p(y, n) ~ x", data, family="binomial")
        idata = model.fit(draws=100, chains=2, random_seed=123)
        fitted, predicted = self.check_fitted_model(
            model, idata, new_data, predictors=new_data[["x", "n"]]
        )
        probability_only = model.predict(idata, data=new_data[["x"]], inplace=False)

        draws = predicted.predictions["y"]
        assert ((0 <= draws) & (draws <= new_data.n.to_numpy())).all()
        np.testing.assert_allclose(probability_only.predictions["p"], predicted.predictions["p"])
        np.testing.assert_allclose(
            fitted.posterior["p"].isel(__obs__=rows), predicted.predictions["p"]
        )


@pytest.mark.usefixtures("mock_pymc_sample")
class TestBetaBinomial(FittedModelChecks):
    def test_literal_trials_with_nonlinear_varying_coefficient(self, data_beetle):
        data = data_beetle.assign(
            x=data_beetle.x - data_beetle.x.mean(),
            group=["a", "b"] * 4,
            shift=np.linspace(-0.2, 0.2, len(data_beetle)),
        )
        new_data = data.iloc[[0, 2, 4]].assign(group=["a", "b", "a"])
        formula = bmb.Formula(
            "p(y, 62) ~ a * x",
            "a ~ 1 + offset(shift) + (1 | group)",
            nlpars=("a",),
        )

        model = bmb.Model(formula, data, family="beta_binomial", priors={"kappa": 10.0})
        idata = model.fit(draws=100, chains=2, random_seed=123)
        _, predicted = self.check_fitted_model(
            model, idata, new_data, predictors=new_data[["x", "group", "shift"]]
        )

        samples = predicted.predictions["y"]
        assert "a_1|group" in idata.posterior
        assert ((0 <= samples) & (samples <= 62)).all()


@pytest.mark.usefixtures("mock_pymc_sample")
class TestZeroInflatedBinomial(FittedModelChecks):
    def test_modeled_inflation_with_literal_trials(self, zi_bounded_count_data):
        data = zi_bounded_count_data
        new_data = data.iloc[[4, 45, 65]]
        formula = bmb.Formula("p(y, 30) ~ 1", "psi ~ x")

        model = bmb.Model(formula, data, family="zero_inflated_binomial")
        idata = model.fit(draws=100, chains=2, random_seed=123)
        _, predicted = self.check_fitted_model(model, idata, new_data, predictors=new_data[["x"]])

        samples = predicted.predictions["y"]
        assert ((0 <= samples) & (samples <= 30)).all()
        assert (samples == 0).any() and (samples > 0).any()


@pytest.mark.usefixtures("mock_pymc_sample")
class TestCustomLikelihood(FittedModelChecks):
    def test_logistic(self, data_n100):
        data = data_n100
        new_data = data.iloc[[4, 12, 28]]
        likelihood = bmb.Likelihood("Logistic", params=["mu", "s"], parent="mu", dist=pm.Logistic)
        family = bmb.Family("logistic", likelihood, "identity")

        model = bmb.Model("y1 ~ y2", data, family=family, priors={"s": 1.0})
        idata = model.fit(draws=100, chains=2, random_seed=123)
        self.check_fitted_model(
            model, idata, new_data, predictors=new_data[["y2"]], r2_supported=False
        )

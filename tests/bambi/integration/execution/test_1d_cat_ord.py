import pytest

import bambi as bmb
import numpy as np
import pandas as pd
import pymc as pm

from scipy.special import expit

LEVELS = ["low", "mid", "high", "top"]


@pytest.fixture
def data_cat_ord():
    rng = np.random.default_rng(121195)
    size = 120
    return pd.DataFrame(
        {
            "x": rng.normal(size=size),
            "category": pd.Categorical(rng.choice(["a", "b", "c"], size=size)),
            "group": rng.choice(["g1", "g2", "g3", "g4", "g5", "g6"], size=size),
            "y": pd.Categorical(
                np.tile(LEVELS, size // len(LEVELS)), categories=LEVELS, ordered=True
            ),
        }
    )


def pytest_generate_tests(metafunc):
    if "link" in metafunc.fixturenames:
        metafunc.parametrize("link", metafunc.cls.LINKS)


class FittedModelChecks:
    @staticmethod
    def check_r2_unsupported(model, idata):
        with pytest.raises(NotImplementedError, match="R² is not available"):
            model.r2_score(idata.copy())

    @staticmethod
    def check_fitted_model(model, idata, rows):
        random_seed = sum(map(ord, "check fitted model"))
        response = model.response_term.label
        # Row positions refer to the data retained by the model after dropna.
        new_data = model.data.iloc[rows]

        # 'response' also performs the computation of 'response_params' but it does not hurt
        # to double check.
        idata_params = model.predict(
            idata, kind="response_params", inplace=False, random_seed=random_seed
        )
        idata_response = model.predict(
            idata, kind="response", inplace=False, random_seed=random_seed
        )
        idata_params_new = model.predict(
            idata, kind="response_params", data=new_data, inplace=False, random_seed=random_seed
        )
        idata_response_new = model.predict(
            idata, kind="response", data=new_data, inplace=False, random_seed=random_seed
        )

        # Log likelihood can be computed in-sample and out-of-sample
        model.compute_log_likelihood(idata_response)
        model.compute_log_likelihood(idata_response_new, data=new_data)

        # Log prior is only in-sample
        log_prior = model.compute_log_prior(idata, inplace=False).log_prior

        chains = idata.posterior.sizes["chain"]
        draws = idata.posterior.sizes["draw"]
        n_obs_in = idata.observed_data.sizes["__obs__"]
        n_obs_out = len(new_data)
        levels = list(model.response_term.levels)
        n_levels = len(levels)
        response_dim = f"{response}_dim"

        # The probability of each level, in-sample and out-of-sample
        p_in = idata_params.posterior["p"]
        p_out = idata_params_new.predictions["p"]
        for p_in_sample, p_out_of_sample in (
            (p_in, p_out),
            (idata_response.posterior["p"], idata_response_new.predictions["p"]),
        ):
            for values, n_obs in ((p_in_sample, n_obs_in), (p_out_of_sample, n_obs_out)):
                assert values.dims == ("chain", "draw", "__obs__", response_dim)
                assert values.shape == (chains, draws, n_obs, n_levels)
                assert np.isfinite(values).all()
                assert ((0 <= values) & (values <= 1)).all()
                np.testing.assert_allclose(values.sum(response_dim), 1)
                assert list(values.coords[response_dim].values) == levels
            np.testing.assert_allclose(p_out_of_sample, p_in_sample.isel(__obs__=rows))
        np.testing.assert_allclose(p_in, idata_response.posterior["p"])
        np.testing.assert_allclose(p_out, idata_response_new.predictions["p"])

        predictive = idata_response.posterior_predictive[response]
        predictive_new = idata_response_new.predictions[response]
        log_likelihood = idata_response.log_likelihood[response]
        log_likelihood_new = idata_response_new.log_likelihood[response]

        for ds_in_sample in (predictive, log_likelihood):
            assert np.isfinite(ds_in_sample).all()
            assert ds_in_sample.dims == ("chain", "draw", "__obs__")
            assert ds_in_sample.shape == (chains, draws, n_obs_in)

        for ds_out_of_sample in (predictive_new, log_likelihood_new):
            assert np.isfinite(ds_out_of_sample).all()
            assert ds_out_of_sample.dims == ("chain", "draw", "__obs__")
            assert ds_out_of_sample.shape == (chains, draws, n_obs_out)

        # Predictions are the integer codes of the response levels
        for values in (predictive, predictive_new):
            np.testing.assert_array_equal(values, np.floor(values))
            assert ((0 <= values) & (values <= n_levels - 1)).all()

        assert (log_likelihood <= 0).all()
        np.testing.assert_allclose(log_likelihood_new, log_likelihood.isel(__obs__=rows))

        assert len(log_prior.data_vars) > 0
        for log_prior_value in log_prior.values():
            assert log_prior_value.dims[:2] == ("chain", "draw")
            assert log_prior_value.shape[:2] == (chains, draws)
            assert np.isfinite(log_prior_value).all()

        return idata_response, idata_response_new


@pytest.mark.usefixtures("mock_pymc_sample")
class CategoricalOrdinalTests(FittedModelChecks):
    """Tests shared by all the scalar categorical and ordinal families.

    Subclasses define:

    * FAMILY: name of the family.
    * LINKS: links supported by the family, the first one is the default.
    * COEF_DIMS: dimensions that the family adds to the coefficients of the linear predictor.
    * AUX_PARAMS: parameters that are not coefficients, with their dimension and size.
    """

    FAMILY = None
    LINKS = None
    COEF_DIMS = ()
    AUX_PARAMS = None

    def fit(self, formula, data, link=None, draws=50, **kwargs):
        model = bmb.Model(formula, data, family=self.FAMILY, link=link, **kwargs)
        idata = model.fit(draws=draws, chains=2, random_seed=123)
        return model, idata

    def check_auxiliary_params(self, idata):
        for name, (dim, size) in self.AUX_PARAMS.items():
            assert idata.posterior[name].dims == ("chain", "draw", dim)
            assert idata.posterior[name].sizes[dim] == size

    # Common effects and links

    def test_common_and_group_specific_effects(self, data_cat_ord, link):
        priors = {
            "common": bmb.Prior("Normal", mu=0, sigma=0.5),
            "group_specific": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=0.1)),
        }
        model, idata = self.fit(
            "y ~ x + category + (1 + x | group)",
            data_cat_ord,
            link=link,
            priors=priors,
            center_predictors=False,
        )
        self.check_fitted_model(model, idata, [5, 2, 8])
        self.check_r2_unsupported(model, idata)
        self.check_auxiliary_params(idata)

        coef_dims = ("chain", "draw", *self.COEF_DIMS)
        assert idata.posterior["x"].dims == coef_dims
        assert idata.posterior["category"].dims == (
            "chain",
            "draw",
            "category_dim_reduced",
            *self.COEF_DIMS,
        )
        assert list(idata.posterior["category_dim_reduced"].values) == ["b", "c"]
        for name in ("1|group", "x|group"):
            assert idata.posterior[name].dims == ("chain", "draw", "group_dim", *self.COEF_DIMS)
            assert idata.posterior[f"{name}_sigma"].dims == coef_dims
        assert list(idata.posterior["group_dim"].values) == sorted(data_cat_ord.group.unique())

        expected = {"x", "category", "1|group", "1|group_sigma", "x|group", "x|group_sigma"}
        assert set(idata.posterior) == expected | set(self.AUX_PARAMS) | self.intercepts()

    def intercepts(self):
        return {"Intercept"} if not self.AUX_PARAMS else set()

    def test_interaction(self, data_cat_ord):
        priors = {"common": bmb.Prior("Normal", mu=0, sigma=0.5)}
        model, idata = self.fit(
            "y ~ x * category", data_cat_ord, priors=priors, center_predictors=False
        )
        self.check_fitted_model(model, idata, [5, 2, 8])

        assert idata.posterior["x:category"].dims == (
            "chain",
            "draw",
            "category_dim_reduced",
            *self.COEF_DIMS,
        )
        assert list(idata.posterior["category_dim_reduced"].values) == ["b", "c"]

    def test_custom_common_prior(self, data_cat_ord):
        prior = bmb.Prior("Uniform", lower=-0.1, upper=0.1)
        model, idata = self.fit("y ~ x", data_cat_ord, priors={"x": prior})
        self.check_fitted_model(model, idata, [5, 2, 8])

        assert ((-0.1 <= idata.posterior["x"]) & (idata.posterior["x"] <= 0.1)).all()

    @pytest.mark.parametrize("missing", ["y", "x"], ids=["response", "predictor"])
    def test_missing_data(self, data_cat_ord, missing):
        data = data_cat_ord.copy()
        if missing == "y":
            data["y"] = data["y"].astype(object)
        data.loc[[3, 10], missing] = np.nan
        if missing == "y":
            data["y"] = pd.Categorical(data["y"], categories=LEVELS, ordered=True)

        model, idata = self.fit("y ~ x + category", data, dropna=True)
        self.check_fitted_model(model, idata, [5, 2, 8])

        assert idata.observed_data.sizes["__obs__"] == len(data) - 2
        assert len(model.data) == len(data) - 2

    def test_response_levels(self, data_cat_ord):
        # Integer levels are mapped to the same positions as string levels
        data = data_cat_ord.assign(
            y=pd.Categorical(data_cat_ord.y.cat.codes + 1, categories=[1, 2, 3, 4], ordered=True)
        )
        model, idata = self.fit("y ~ x", data)
        _, predicted = self.check_fitted_model(model, idata, [5, 2, 8])

        assert list(predicted.predictions["y_dim"].values) == ["1", "2", "3", "4"]

    # Non-linear terms

    def test_basis_spline(self, data_cat_ord):
        model, idata = self.fit("y ~ bs(x, df=4)", data_cat_ord)
        self.check_fitted_model(model, idata, [5, 2, 8])
        self.check_r2_unsupported(model, idata)

        assert idata.posterior["bs(x, df=4)"].dims == (
            "chain",
            "draw",
            "bs(x, df=4)_dim",
            *self.COEF_DIMS,
        )
        assert idata.posterior["bs(x, df=4)"].sizes["bs(x, df=4)_dim"] == 4

    def test_smooth(self, data_cat_ord):
        model, idata = self.fit("y ~ cr(x, df=5)", data_cat_ord)
        self.check_fitted_model(model, idata, [5, 2, 8])

        assert idata.posterior["cr(x, df=5)"].dims == (
            "chain",
            "draw",
            "cr(x, df=5)_dim",
            *self.COEF_DIMS,
        )

    def test_hsgp(self, data_cat_ord):
        model, idata = self.fit("y ~ hsgp(x, m=10, c=1.5)", data_cat_ord)
        self.check_fitted_model(model, idata, [5, 2, 8])

        weights = idata.posterior["hsgp(x, m=10, c=1.5)_weights"]
        assert weights.dims == (
            "chain",
            "draw",
            "hsgp(x, m=10, c=1.5)_weights_dim",
            *self.COEF_DIMS,
        )
        assert weights.sizes["hsgp(x, m=10, c=1.5)_weights_dim"] == 10


class ThresholdTests:
    """Tests for the ordinal families parametrized with a vector of thresholds."""

    def test_ordered_threshold_prior(self, data_cat_ord):
        prior = bmb.Prior(
            "Normal",
            mu=[-0.5, 0, 0.5],
            sigma=0.05,
            transform=pm.distributions.transforms.ordered,
        )
        model, idata = self.fit("y ~ 0 + x + category", data_cat_ord, priors={"threshold": prior})
        self.check_fitted_model(model, idata, [5, 2, 8])

        assert "threshold_ordered__" in [v.name for v in model.backend.model.value_vars]
        assert (np.diff(idata.posterior["threshold"], axis=-1) > 0).all()


class TestCategorical(CategoricalOrdinalTests):
    FAMILY = "categorical"
    LINKS = ["softmax"]
    COEF_DIMS = ("y_dim_reduced",)
    AUX_PARAMS = {}

    def intercepts(self):
        return {"Intercept"}

    def test_smooth(self, data_cat_ord):
        with pytest.raises(NotImplementedError, match="Smooths require scalar"):
            self.fit("y ~ cr(x, df=5)", data_cat_ord)

    def test_reference_level(self, data_cat_ord):
        model, idata = self.fit("y ~ x", data_cat_ord)
        _, predicted = self.check_fitted_model(model, idata, [5, 2, 8])

        # The first level is the reference: only the remaining levels have coefficients.
        assert list(idata.posterior["y_dim_reduced"].values) == LEVELS[1:]
        assert list(predicted.predictions["y_dim"].values) == LEVELS

        # Softmax with the reference level fixed at zero.
        new_data = model.data.iloc[[5, 2, 8]]
        eta = (
            idata.posterior["Intercept"].to_numpy()[:, :, None, :]
            + idata.posterior["x"].to_numpy()[:, :, None, :]
            * new_data.x.to_numpy()[None, None, :, None]
        )
        eta = np.concatenate([np.zeros_like(eta[..., :1]), eta], axis=-1)
        expected = np.exp(eta) / np.exp(eta).sum(-1, keepdims=True)
        np.testing.assert_allclose(predicted.predictions["p"], expected)


class TestCumulative(ThresholdTests, CategoricalOrdinalTests):
    FAMILY = "cumulative"
    LINKS = ["logit", "probit", "cloglog"]
    AUX_PARAMS = {"threshold": ("threshold_dim", 3)}

    def fit(self, formula, data, link=None, priors=None, **kwargs):
        # Prior predictive draws ignore the 'ordered' transform. Unordered thresholds produce
        # negative cumulative probabilities, so the default prior is replaced by an ordered one.
        ordered = bmb.Prior("Normal", mu=[-1, 0, 1], sigma=0.05)
        priors = {"threshold": ordered, **(priors or {})}
        return super().fit(formula, data, link=link, priors=priors, **kwargs)

    def test_cumulative_probabilities(self, data_cat_ord):
        model, idata = self.fit("y ~ 0 + x", data_cat_ord, link="logit")
        _, predicted = self.check_fitted_model(model, idata, [5, 2, 8])

        new_data = model.data.iloc[[5, 2, 8]]
        eta = idata.posterior["x"].to_numpy()[:, :, None] * new_data.x.to_numpy()
        cumulative = expit(idata.posterior["threshold"].to_numpy()[:, :, None, :] - eta[..., None])
        cumulative = np.concatenate([cumulative, np.ones_like(cumulative[..., :1])], axis=-1)
        expected = np.diff(cumulative, prepend=0, axis=-1)
        np.testing.assert_allclose(predicted.predictions["p"], expected, atol=1e-6)


class TestStoppingRatio(ThresholdTests, CategoricalOrdinalTests):
    FAMILY = "sratio"
    LINKS = ["logit", "probit", "cloglog"]
    AUX_PARAMS = {"threshold": ("threshold_dim", 3)}


class TestContinuationRatio(ThresholdTests, CategoricalOrdinalTests):
    FAMILY = "cratio"
    LINKS = ["logit", "probit", "cloglog"]
    AUX_PARAMS = {"threshold": ("threshold_dim", 3)}


class TestAdjacentCategory(ThresholdTests, CategoricalOrdinalTests):
    FAMILY = "acat"
    LINKS = ["logit", "probit", "cloglog"]
    AUX_PARAMS = {"threshold": ("threshold_dim", 3)}


class TestOrderedStereotype(CategoricalOrdinalTests):
    FAMILY = "osm"
    LINKS = ["logit"]
    AUX_PARAMS = {"alpha": ("y_dim_reduced", 3), "delta": ("delta_dim", 3)}

    def test_dirichlet_delta_prior(self, data_cat_ord):
        prior = bmb.Prior("Dirichlet", dist=pm.Dirichlet, a=[2, 2, 2])
        model, idata = self.fit("y ~ x", data_cat_ord, priors={"delta": prior})
        self.check_fitted_model(model, idata, [5, 2, 8])

        np.testing.assert_allclose(idata.posterior["delta"].sum("delta_dim"), 1)

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import bambi as bmb
from tests.helpers import assert_ip_dlogp


class TestGaussian:
    def test_intercept_only_model_initial_gradient(self, data_crossed):
        model = bmb.Model("Y ~ 1", data_crossed)
        model.build()
        assert_ip_dlogp(model)

    def test_slope_only_model_initial_gradient(self, data_crossed):
        model = bmb.Model("Y ~ 0 + continuous", data_crossed)
        model.build()
        assert_ip_dlogp(model)

    def test_cell_means_parameterization_initial_gradient(self, data_crossed):
        model = bmb.Model("Y ~ 0 + threecats", data_crossed)
        model.build()
        assert_ip_dlogp(model)

    def test_2_factors_saturated_initial_gradient(self, data_crossed):
        model = bmb.Model("Y ~ threecats*fourcats", data_crossed)
        model.build()
        assert_ip_dlogp(model)

    def test_2_factors_no_intercept_initial_gradient(self, data_crossed):
        model = bmb.Model("Y ~ 0 + threecats*fourcats", data_crossed)
        model.build()
        assert_ip_dlogp(model)

    def test_2_factors_cell_means_initial_gradient(self, data_crossed):
        model = bmb.Model("Y ~ 0 + threecats:fourcats", data_crossed)
        model.build()
        assert_ip_dlogp(model)

    def test_cell_means_with_covariate_initial_gradient(self, data_crossed):
        model = bmb.Model("Y ~ 0 + threecats + continuous", data_crossed)
        model.build()
        assert_ip_dlogp(model)

    def test_group_specific_categorical_interaction_initial_gradient(self, data_crossed):
        model = bmb.Model("Y ~ continuous + (threecats:fourcats|site)", data_crossed)
        model.build()
        assert_ip_dlogp(model)

    def test_group_specific_splines_initial_gradient(self):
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


class TestBernoulli:
    def test_bernoulli_empty_index_initial_gradient(self, data_n100):
        model = bmb.Model("b1 ~ 1 + y1", data_n100, family="bernoulli")
        model.build()
        assert_ip_dlogp(model)

    def test_categorical_group_specific_initial_gradient(self, data_n100):
        # see https://github.com/bambinos/bambi/issues/447

        formula = "b1 ~ 0 + cat2 + y2 + (0 + cat2|cat5) + (0 + y2| cat4 + cat5)"
        model = bmb.Model(formula, data_n100, family="bernoulli")
        model.build()
        assert_ip_dlogp(model)


class TestBinomial:
    def test_binomial_regression_initial_gradient(self, data_beetle):
        model = bmb.Model("prop(y, n) ~ x", data_beetle, family="binomial")
        model.build()
        assert_ip_dlogp(model)

    def test_binomial_regression_constant_initial_gradient(self, data_beetle):
        # Uses a constant instead of variable in data frame
        model = bmb.Model("p(y, 62) ~ x", data_beetle, family="binomial")
        model.build()
        assert_ip_dlogp(model)


class TestNegativeBinomial:
    def test_predict_negativebinomial_initial_gradient(self, data_n100):

        model = bmb.Model("n1 ~ y1", data_n100, family="negativebinomial")
        model.build()
        assert_ip_dlogp(model)


class TestLaplace:
    def test_laplace_regression_initial_gradient(self, data_n100):
        model = bmb.Model("y1 ~ y2", data_n100, family="laplace")
        model.build()
        assert_ip_dlogp(model)


class TestGamma:
    def test_gamma_regression_initial_gradient(self, data_n100):
        # Construct a positive variable
        data_n100["o"] = np.exp(data_n100["y1"])
        model = bmb.Model("o ~ y2 + y3 + n1 + cat4", data_n100, family="gamma", link="log")
        model.build()
        assert_ip_dlogp(model)

    def test_gamma_regression_categoric_initial_gradient(self, data_n100):
        data_n100["o"] = np.exp(data_n100["y1"])
        model = bmb.Model("o ~ 0 + cat2:cat4", data_n100, family="gamma", link="log")
        model.build()
        assert_ip_dlogp(model)


class TestBeta:
    def test_beta_regression_initial_gradient(self, data_gasoline):
        model = bmb.Model(
            "yield ~  temp + batch", data_gasoline, family="beta", categorical="batch"
        )
        model.build()
        assert_ip_dlogp(model)


class TestOrderedBeta:
    @pytest.mark.parametrize(
        "formula",
        [bmb.Formula("y ~ x"), bmb.Formula("y ~ x", "kappa ~ x")],
        ids=["mu", "mu_kappa"],
    )
    def test_ordered_beta_regression_initial_gradient(self, zero_one_continuous_data, formula):
        model = bmb.Model(formula, zero_one_continuous_data, family="ordered_beta")
        model.build()
        assert_ip_dlogp(model)

    def test_ordered_beta_weighted_initial_gradient(self, zero_one_continuous_data):
        formula = "weighted(y, w) ~ x"
        model = bmb.Model(formula, zero_one_continuous_data, family="ordered_beta")
        model.build()
        assert_ip_dlogp(model)


class TestZeroOneInflatedBeta:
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
    def test_zero_one_inflated_beta_regression_initial_gradient(
        self, zero_one_continuous_data, formula
    ):
        model = bmb.Model(formula, zero_one_continuous_data, family="zero_one_inflated_beta")
        model.build()
        assert_ip_dlogp(model)

    def test_zero_one_inflated_beta_weighted_initial_gradient(self, zero_one_continuous_data):
        formula = "weighted(y, w) ~ x"
        model = bmb.Model(formula, zero_one_continuous_data, family="zero_one_inflated_beta")
        model.build()
        assert_ip_dlogp(model)


class TestStudentT:
    def test_t_regression_initial_gradient(self, data_n100):
        model = bmb.Model("y1 ~ y2", data_n100, family="t")
        model.build()
        assert_ip_dlogp(model)


class TestVonMises:
    def test_vonmises_regression_initial_gradient(self):
        rng = np.random.default_rng(1234)
        data = pd.DataFrame({"y": rng.vonmises(0, 1, size=100), "x": rng.normal(size=100)})
        model = bmb.Model("y ~ x", data, family="vonmises")
        model.build()
        assert_ip_dlogp(model)


class TestExGaussian:
    def test_exgaussian_regression_initial_gradient(self):
        rng = np.random.default_rng(1234)
        # Reaction time like data: Gaussian component plus exponential component
        x = rng.normal(size=100)
        y = 0.4 + 0.2 * x + rng.normal(0, 0.05, size=100) + rng.exponential(0.15, size=100)
        data = pd.DataFrame({"y": y, "x": x})
        model = bmb.Model("y ~ x", data, family="exgaussian")
        model.build()
        assert_ip_dlogp(model)


class TestLogNormal:
    def test_lognormal_regression_rng_initial_gradient(self):
        rng = np.random.default_rng(1234)
        # Positive, right-skewed outcome: exp of a linear predictor plus noise
        x = rng.normal(size=100)
        y = np.exp(0.4 + 0.2 * x + rng.normal(0, 0.2, size=100))
        data = pd.DataFrame({"y": y, "x": x})
        model = bmb.Model("y ~ x", data, family="lognormal")
        model.build()
        assert_ip_dlogp(model)


class TestCategorical:
    def test_basic_initial_gradient(self, data_inhaler):
        model = bmb.Model("rating ~ period + carry + treat", data_inhaler, family="categorical")
        model.build()
        assert_ip_dlogp(model)

    def test_varying_intercept_initial_gradient(self, data_inhaler):
        formula = "rating ~ period + carry + treat + (1|subject)"
        model = bmb.Model(formula, data_inhaler, family="categorical")
        model.build()
        assert_ip_dlogp(model)

    def test_categorical_predictors_initial_gradient(self, cat_response_cat_preds_data):
        formula = "response ~ group + city"
        model = bmb.Model(formula, cat_response_cat_preds_data, family="categorical")
        model.build()
        assert_ip_dlogp(model)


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
    def test_family_initial_gradient(self, formula, data_name, family, priors, request):
        data = request.getfixturevalue(data_name)
        model = bmb.Model(formula, data, priors=priors, family=family)
        model.build()
        assert_ip_dlogp(model)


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
    def test_hurlde_families_initial_gradient(self, data_name, family, request):
        # To access 'data' which is a fixture
        data = request.getfixturevalue(data_name)
        model = bmb.Model("y ~ 1", data, family=family)
        model.build()
        assert_ip_dlogp(model)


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
    def test_ordinal_families_initial_gradient(self, data_inhaler, family, link):
        # To have both numeric and categoric predictors
        data_inhaler["carry"] = pd.Categorical(data_inhaler["carry"])
        model = bmb.Model("rating ~ period + carry + treat", data_inhaler, family=family, link=link)
        model.build()
        assert_ip_dlogp(model)

    def test_cumulative_family_priors_initial_gradient(self, data_inhaler):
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

    def test_ordered_stereotype_prior_initial_gradient(self, data_inhaler):
        prior = bmb.Prior("Dirichlet", dist=pm.Dirichlet, a=[2, 2, 2])
        model = bmb.Model("rating ~ period", data_inhaler, family="osm", priors={"delta": prior})
        model.build()
        assert_ip_dlogp(model)


class TestCensoredResponses:
    @pytest.mark.parametrize("family", ["weibull", "weibull_ph"])
    def test_model_with_intercept_initial_gradient(self, data_kidney, family):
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

    @pytest.mark.parametrize("family", ["weibull", "weibull_ph"])
    def test_model_without_intercept_initial_gradient(self, data_kidney, family):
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

    @pytest.mark.parametrize("family", ["weibull", "weibull_ph"])
    def test_model_with_group_specific_effects_initial_gradient(self, data_kidney, family):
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


class TestTruncatedResponse:
    def test_truncated_response_initial_gradient(self, truncated_data):
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "x": bmb.Prior("Normal", mu=0, sigma=1),
            "sigma": bmb.Prior("HalfNormal", sigma=1),
        }
        model = bmb.Model("truncated(y, -5, 5) ~ x", truncated_data, priors=priors)
        model.build()
        assert_ip_dlogp(model)


class TestConstrainedResponse:
    @pytest.mark.parametrize(
        "response", ["constrained(y, -5)", "constrained(y, ub=5)", "constrained(y, -5, 5)"]
    )
    def test_constrained_response_initial_gradient(self, truncated_data, response):
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "x": bmb.Prior("Normal", mu=0, sigma=1),
            "sigma": bmb.Prior("HalfNormal", sigma=1),
        }
        model = bmb.Model(f"{response} ~ x", truncated_data, priors=priors)
        model.build()
        assert_ip_dlogp(model)


class TestMultinomial:
    def test_intercept_only_initial_gradient(self, data_multinomial):
        model = bmb.Model("counts(y1, y2, y3, y4) ~ 1", data_multinomial, family="multinomial")
        model.build()
        assert_ip_dlogp(model)

    def test_numerical_predictors_initial_gradient(self, data_multinomial):
        model = bmb.Model(
            "counts(y1, y2, y3, y4) ~ treat + carry",
            data_multinomial,
            family="multinomial",
        )
        model.build()
        assert_ip_dlogp(model)

    def test_categorical_predictors_initial_gradient(self, data_multinomial):
        data_multinomial["treat"] = data_multinomial["treat"].replace({-0.5: "A", 0.5: "B"})
        data_multinomial["carry"] = data_multinomial["carry"].replace({-1: "a", 0: "b", 1: "c"})

        model = bmb.Model(
            "counts(y1, y2, y3, y4) ~ treat + carry",
            data_multinomial,
            family="multinomial",
        )
        model.build()
        assert_ip_dlogp(model)

    def test_group_specific_effects_initial_gradient(self):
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


class TestDirichletMultinomial:
    def test_intercept_only_initial_gradient(self, data_multinomial):
        model = bmb.Model(
            "counts(y1, y2, y3, y4) ~ 1", data_multinomial, family="dirichlet_multinomial"
        )
        model.build()
        assert_ip_dlogp(model)

    def test_predictor_initial_gradient(self, data_multinomial):
        model = bmb.Model(
            "counts(y1, y2, y3, y4) ~ 0 + treat",
            data_multinomial,
            family="dirichlet_multinomial",
        )
        model.build()
        assert_ip_dlogp(model)


class TestBetaBinomial:
    def test_basic_initial_gradient(self, data_beetle):
        model = bmb.Model("prop(y, n) ~ x", data_beetle, family="beta_binomial")
        model.build()
        assert_ip_dlogp(model)

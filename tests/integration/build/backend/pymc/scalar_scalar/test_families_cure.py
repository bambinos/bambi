import numpy as np
import pymc as pm
import pytensor.tensor as pt

import bambi as bmb
from bambi.backend.pymc.links import cloglog, logit, probit
from bambi.backend.pymc.utils import (
    CureExponential,
    CureGamma,
    CureLogLogistic,
    CureLogNormal,
    CureWeibull,
)

from tests.integration.build.backend.pymc.helpers import ModelComparison


def reference_predictor(name, mu, sigma, data, values, slope, *, center):
    if data.ndim == 1:
        data = data[:, None]
        slope = slope[None]

    if not center:
        intercept = pm.Normal(name, np.float64(mu), np.float64(sigma), shape=())
        return intercept + pt.dot(data, slope)

    mean = np.atleast_1d(values.mean(axis=0))
    intercept = pm.Normal(f"{name}_centered", np.float64(mu), np.float64(sigma), shape=())
    pm.Deterministic(name, intercept - pt.sum(mean * slope))
    return intercept + pt.dot(data - mean, slope)


class TestExponential(ModelComparison):
    data_fixture = "event_times_with_cure"
    model_kwargs = {"center_predictors": False}

    @classmethod
    def make_bambi_model(cls, data):
        formula = "y1 ~ cat2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "cat2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        model = bmb.Model(
            formula, data, family="cure_exponential", priors=priors, **cls.model_kwargs
        )
        return model

    @classmethod
    def make_pymc_model(cls, data):
        center = cls.model_kwargs.get("center_predictors", True)
        y = data["y1"].to_numpy()
        contrast = data["cat2"].eq("b").to_numpy(dtype=float)[:, None]
        dim = "cat2_dim_reduced"
        coords = {"__obs__": range(len(y)), dim: ["b"]}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            contrast_data = pm.Data("cat2_data", contrast, dims=("__obs__", dim))

            slope = pm.Normal("cat2", np.zeros(1), np.full(1, 0.5), dims=dim)
            predictor = reference_predictor(
                "Intercept", 0, 1, contrast_data, contrast, slope, center=center
            )
            mu_value = pt.exp(predictor)
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            cure = pm.Beta("cure", alpha=np.float64(2), beta=np.float64(2), shape=())

            rate = 1 / mu

            CureExponential("y1", lam=rate, cure=cure, observed=observed, dims="__obs__")

        return model


class TestExponentialCentered(TestExponential):
    model_kwargs = {}


class TestExponentialCensored(ModelComparison):
    data_fixture = "right_censored_times"
    model_kwargs = {"center_predictors": False}
    link = {"mu": "log", "cure": "logit"}
    inverse_link = staticmethod(logit)

    @classmethod
    def make_bambi_model(cls, data):
        formula = bmb.Formula("censored(y1, status) ~ y2", "cure ~ y3")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "cure": {
                "Intercept": bmb.Prior("Normal", mu=-0.4, sigma=1),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.75),
            },
        }
        model = bmb.Model(
            formula,
            data,
            family="cure_exponential",
            link=cls.link,
            priors=priors,
            **cls.model_kwargs,
        )
        return model

    @classmethod
    def make_pymc_model(cls, data):
        center = cls.model_kwargs.get("center_predictors", True)
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        z = data["y3"].to_numpy()
        status = data["status"].eq("right").to_numpy(dtype=float)
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")
            cure_data = pm.Data("cure_y3_data", z, dims="__obs__")
            status_data = pm.Data("status_data", status, dims="__obs__")

            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = reference_predictor("Intercept", 0, 1, x_data, x, slope, center=center)
            mu_value = pt.exp(predictor)
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            cure_slope = pm.Normal("cure_y3", np.float64(0), np.float64(0.75), shape=())
            cure_predictor = reference_predictor(
                "cure_Intercept", -0.4, 1, cure_data, z, cure_slope, center=center
            )
            probability = cls.inverse_link(cure_predictor)
            cure = pm.Deterministic("cure", probability, dims="__obs__")

            rate = 1 / mu

            base = CureExponential.dist(lam=rate, cure=cure)
            lower = pt.switch(pt.eq(status_data, -1), observed, -np.inf)
            upper = pt.switch(pt.eq(status_data, 1), observed, np.inf)
            pm.Censored("y1", base, lower=lower, upper=upper, observed=observed, dims="__obs__")

        return model


class TestExponentialCenteredCensored(TestExponentialCensored):
    model_kwargs = {}


class TestExponentialProbit(TestExponentialCenteredCensored):
    link = {"mu": "log", "cure": "probit"}
    inverse_link = staticmethod(probit)


class TestExponentialFixedCure(ModelComparison):
    data_fixture = "event_times_with_cure"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "cure": 0.35,
        }
        model = bmb.Model(
            formula, data, family="cure_exponential", priors=priors, center_predictors=False
        )
        return model

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            mu_value = pt.exp(predictor)
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            cure = pm.Data("cure", 0.35)

            rate = 1 / mu

            CureExponential("y1", lam=rate, cure=cure, observed=observed, dims="__obs__")

        return model


class TestGamma(ModelComparison):
    data_fixture = "event_times_with_cure"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        model = bmb.Model(
            formula, data, family="cure_gamma", priors=priors, center_predictors=False
        )
        return model

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            mu_value = pt.exp(predictor)
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            alpha = pm.HalfCauchy("alpha", beta=np.float64(1), shape=())
            cure = pm.Beta("cure", alpha=np.float64(2), beta=np.float64(2), shape=())

            sigma = mu / alpha**0.5

            CureGamma("y1", mu=mu, sigma=sigma, cure=cure, observed=observed, dims="__obs__")

        return model


class TestGammaCensored(ModelComparison):
    data_fixture = "right_censored_times"
    model_kwargs = {"center_predictors": False}
    link = {"mu": "log", "alpha": "log", "cure": "logit"}
    inverse_link = staticmethod(logit)

    @classmethod
    def make_bambi_model(cls, data):
        formula = bmb.Formula("censored(y1, status) ~ y2", "alpha ~ y3", "cure ~ cat4")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "alpha": {
                "Intercept": bmb.Prior("Normal", mu=0.25, sigma=0.5),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
            "cure": {
                "Intercept": bmb.Prior("Normal", mu=-0.4, sigma=1),
                "cat4": bmb.Prior("Normal", mu=0, sigma=0.75),
            },
        }
        model = bmb.Model(
            formula, data, family="cure_gamma", link=cls.link, priors=priors, **cls.model_kwargs
        )
        return model

    @classmethod
    def make_pymc_model(cls, data):
        center = cls.model_kwargs.get("center_predictors", True)
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        status = data["status"].eq("right").to_numpy(dtype=float)
        z = data["y3"].to_numpy()
        levels = ["N", "O", "P"]
        contrasts = (data["cat4"].to_numpy()[:, None] == levels).astype(float)
        dim = "cure_cat4_dim_reduced"
        coords = {"__obs__": range(len(y)), dim: levels}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")
            status_data = pm.Data("status_data", status, dims="__obs__")
            alpha_data = pm.Data("alpha_y3_data", z, dims="__obs__")
            cure_data = pm.Data("cure_cat4_data", contrasts, dims=("__obs__", dim))

            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = reference_predictor("Intercept", 0, 1, x_data, x, slope, center=center)
            mu_value = pt.exp(predictor)
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            alpha_slope = pm.Normal("alpha_y3", np.float64(0), np.float64(0.25), shape=())
            alpha_predictor = reference_predictor(
                "alpha_Intercept", 0.25, 0.5, alpha_data, z, alpha_slope, center=center
            )
            alpha_value = pt.exp(alpha_predictor)
            alpha = pm.Deterministic("alpha", alpha_value, dims="__obs__")

            cure_slope = pm.Normal(
                "cure_cat4", np.zeros(len(levels)), np.full(len(levels), 0.75), dims=dim
            )
            cure_predictor = reference_predictor(
                "cure_Intercept", -0.4, 1, cure_data, contrasts, cure_slope, center=center
            )
            probability = cls.inverse_link(cure_predictor)
            cure = pm.Deterministic("cure", probability, dims="__obs__")

            sigma = mu / alpha**0.5

            base = CureGamma.dist(mu=mu, sigma=sigma, cure=cure)
            lower = pt.switch(pt.eq(status_data, -1), observed, -np.inf)
            upper = pt.switch(pt.eq(status_data, 1), observed, np.inf)
            pm.Censored("y1", base, lower=lower, upper=upper, observed=observed, dims="__obs__")

        return model


class TestGammaCentered(TestGammaCensored):
    model_kwargs = {}


class TestGammaCloglog(TestGammaCentered):
    link = {"mu": "log", "alpha": "log", "cure": "cloglog"}
    inverse_link = staticmethod(cloglog)


class TestGammaFixed(ModelComparison):
    data_fixture = "event_times_with_cure"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "alpha": 2.5,
            "cure": 0.35,
        }
        model = bmb.Model(
            formula, data, family="cure_gamma", priors=priors, center_predictors=False
        )
        return model

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            mu_value = pt.exp(predictor)
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            alpha = pm.Data("alpha", 2.5)
            cure = pm.Data("cure", 0.35)

            sigma = mu / alpha**0.5

            CureGamma("y1", mu=mu, sigma=sigma, cure=cure, observed=observed, dims="__obs__")

        return model


class TestLogNormal(ModelComparison):
    data_fixture = "event_times_with_cure"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        model = bmb.Model(
            formula, data, family="cure_lognormal", priors=priors, center_predictors=False
        )
        return model

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            mu = pm.Deterministic("mu", predictor, dims="__obs__")

            sigma = pm.HalfNormal("sigma", sigma=np.float64(1), shape=())
            cure = pm.Beta("cure", alpha=np.float64(2), beta=np.float64(2), shape=())

            CureLogNormal("y1", mu=mu, sigma=sigma, cure=cure, observed=observed, dims="__obs__")

        return model


class TestLogNormalCensored(ModelComparison):
    data_fixture = "right_censored_times"
    model_kwargs = {"center_predictors": False}
    link = {"mu": "identity", "sigma": "log", "cure": "logit"}
    inverse_link = staticmethod(pt.exp)

    @classmethod
    def make_bambi_model(cls, data):
        formula = bmb.Formula("censored(y1, status) ~ y2", "sigma ~ y3")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "sigma": {
                "Intercept": bmb.Prior("Normal", mu=0.25, sigma=0.5),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
            "cure": 0.35,
        }
        model = bmb.Model(
            formula, data, family="cure_lognormal", link=cls.link, priors=priors, **cls.model_kwargs
        )
        return model

    @classmethod
    def make_pymc_model(cls, data):
        center = cls.model_kwargs.get("center_predictors", True)
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        status = data["status"].eq("right").to_numpy(dtype=float)
        z = data["y3"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")
            status_data = pm.Data("status_data", status, dims="__obs__")
            sigma_data = pm.Data("sigma_y3_data", z, dims="__obs__")

            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = reference_predictor("Intercept", 0, 1, x_data, x, slope, center=center)
            mu = pm.Deterministic("mu", predictor, dims="__obs__")

            cure = pm.Data("cure", 0.35)

            sigma_slope = pm.Normal("sigma_y3", np.float64(0), np.float64(0.25), shape=())
            sigma_predictor = reference_predictor(
                "sigma_Intercept", 0.25, 0.5, sigma_data, z, sigma_slope, center=center
            )
            sigma_value = cls.inverse_link(sigma_predictor)
            sigma = pm.Deterministic("sigma", sigma_value, dims="__obs__")

            base = CureLogNormal.dist(mu=mu, sigma=sigma, cure=cure)
            lower = pt.switch(pt.eq(status_data, -1), observed, -np.inf)
            upper = pt.switch(pt.eq(status_data, 1), observed, np.inf)
            pm.Censored("y1", base, lower=lower, upper=upper, observed=observed, dims="__obs__")

        return model


class TestLogNormalCentered(TestLogNormalCensored):
    model_kwargs = {}


class TestLogNormalSoftplus(TestLogNormalCentered):
    link = {"mu": "identity", "sigma": "logexpm1", "cure": "logit"}
    inverse_link = staticmethod(pt.softplus)


class TestLogLogistic(ModelComparison):
    data_fixture = "event_times_with_cure"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        model = bmb.Model(
            formula, data, family="cure_loglogistic", priors=priors, center_predictors=False
        )
        return model

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            mu = pm.Deterministic("mu", predictor, dims="__obs__")

            alpha = pm.HalfNormal("alpha", sigma=np.float64(1), shape=())
            cure = pm.Beta("cure", alpha=np.float64(2), beta=np.float64(2), shape=())

            CureLogLogistic("y1", mu=mu, alpha=alpha, cure=cure, observed=observed, dims="__obs__")

        return model


class TestLogLogisticCensored(ModelComparison):
    data_fixture = "right_censored_times"
    link = {"mu": "identity", "alpha": "log", "cure": "logit"}
    inverse_link = staticmethod(logit)

    @classmethod
    def make_bambi_model(cls, data):
        formula = bmb.Formula("censored(y1, status) ~ y2", "cure ~ y3")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "alpha": 0.7,
            "cure": {
                "Intercept": bmb.Prior("Normal", mu=-0.4, sigma=1),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.75),
            },
        }
        model = bmb.Model(
            formula,
            data,
            family="cure_loglogistic",
            link=cls.link,
            priors=priors,
            center_predictors=False,
        )
        return model

    @classmethod
    def make_pymc_model(cls, data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        status = data["status"].eq("right").to_numpy(dtype=float)
        z = data["y3"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")
            status_data = pm.Data("status_data", status, dims="__obs__")
            cure_data = pm.Data("cure_y3_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            mu = pm.Deterministic("mu", predictor, dims="__obs__")

            alpha = pm.Data("alpha", 0.7)

            cure_intercept = pm.Normal("cure_Intercept", np.float64(-0.4), np.float64(1), shape=())
            cure_slope = pm.Normal("cure_y3", np.float64(0), np.float64(0.75), shape=())
            cure_predictor = cure_intercept + cure_data * cure_slope
            probability = cls.inverse_link(cure_predictor)
            cure = pm.Deterministic("cure", probability, dims="__obs__")

            base = CureLogLogistic.dist(mu=mu, alpha=alpha, cure=cure)
            lower = pt.switch(pt.eq(status_data, -1), observed, -np.inf)
            upper = pt.switch(pt.eq(status_data, 1), observed, np.inf)
            pm.Censored("y1", base, lower=lower, upper=upper, observed=observed, dims="__obs__")

        return model


class TestLogLogisticProbit(TestLogLogisticCensored):
    link = {"mu": "identity", "alpha": "log", "cure": "probit"}
    inverse_link = staticmethod(probit)


class TestWeibull(ModelComparison):
    data_fixture = "event_times_with_cure"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        model = bmb.Model(
            formula, data, family="cure_weibull", priors=priors, center_predictors=False
        )
        return model

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            mu_value = pt.exp(predictor)
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            alpha = pm.HalfCauchy("alpha", beta=np.float64(1), shape=())
            cure = pm.Beta("cure", alpha=np.float64(2), beta=np.float64(2), shape=())

            mean_scale_ratio = pt.gamma(1 + 1 / alpha)
            beta = mu / mean_scale_ratio

            CureWeibull("y1", alpha=alpha, beta=beta, cure=cure, observed=observed, dims="__obs__")

        return model


class TestWeibullCensored(ModelComparison):
    data_fixture = "right_censored_times"
    link = {"mu": "log", "alpha": "log", "cure": "logit"}
    inverse_link = staticmethod(logit)

    @classmethod
    def make_bambi_model(cls, data):
        formula = bmb.Formula("censored(y1, status) ~ y2", "alpha ~ y3", "cure ~ y3")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "alpha": {
                "Intercept": bmb.Prior("Normal", mu=0.25, sigma=0.5),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
            "cure": {
                "Intercept": bmb.Prior("Normal", mu=-0.4, sigma=1),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.75),
            },
        }
        model = bmb.Model(
            formula,
            data,
            family="cure_weibull",
            link=cls.link,
            priors=priors,
            center_predictors=False,
        )
        return model

    @classmethod
    def make_pymc_model(cls, data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        status = data["status"].eq("right").to_numpy(dtype=float)
        z = data["y3"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")
            status_data = pm.Data("status_data", status, dims="__obs__")
            alpha_data = pm.Data("alpha_y3_data", z, dims="__obs__")
            cure_data = pm.Data("cure_y3_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            mu_value = pt.exp(predictor)
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            alpha_intercept = pm.Normal(
                "alpha_Intercept", np.float64(0.25), np.float64(0.5), shape=()
            )
            alpha_slope = pm.Normal("alpha_y3", np.float64(0), np.float64(0.25), shape=())
            alpha_predictor = alpha_intercept + alpha_data * alpha_slope
            alpha_value = pt.exp(alpha_predictor)
            alpha = pm.Deterministic("alpha", alpha_value, dims="__obs__")

            cure_intercept = pm.Normal("cure_Intercept", np.float64(-0.4), np.float64(1), shape=())
            cure_slope = pm.Normal("cure_y3", np.float64(0), np.float64(0.75), shape=())
            cure_predictor = cure_intercept + cure_data * cure_slope
            probability = cls.inverse_link(cure_predictor)
            cure = pm.Deterministic("cure", probability, dims="__obs__")

            mean_scale_ratio = pt.gamma(1 + 1 / alpha)
            beta = mu / mean_scale_ratio

            base = CureWeibull.dist(alpha=alpha, beta=beta, cure=cure)
            lower = pt.switch(pt.eq(status_data, -1), observed, -np.inf)
            upper = pt.switch(pt.eq(status_data, 1), observed, np.inf)
            pm.Censored("y1", base, lower=lower, upper=upper, observed=observed, dims="__obs__")

        return model


class TestWeibullCloglog(TestWeibullCensored):
    link = {"mu": "log", "alpha": "log", "cure": "cloglog"}
    inverse_link = staticmethod(cloglog)


class TestWeibullPH(ModelComparison):
    data_fixture = "event_times_with_cure"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        model = bmb.Model(
            formula, data, family="cure_weibull_ph", priors=priors, center_predictors=False
        )
        return model

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            lam_value = pt.exp(predictor)
            lam = pm.Deterministic("lam", lam_value, dims="__obs__")

            alpha = pm.HalfCauchy("alpha", beta=np.float64(1), shape=())
            cure = pm.Beta("cure", alpha=np.float64(2), beta=np.float64(2), shape=())

            beta = lam ** (-1 / alpha)

            CureWeibull("y1", alpha=alpha, beta=beta, cure=cure, observed=observed, dims="__obs__")

        return model


class TestWeibullPHCensored(ModelComparison):
    data_fixture = "right_censored_times"
    link = {"lam": "log", "alpha": "log", "cure": "logit"}
    inverse_link = staticmethod(pt.exp)

    @classmethod
    def make_bambi_model(cls, data):
        formula = bmb.Formula("censored(y1, status) ~ y2", "cure ~ y3")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "alpha": 2.5,
            "cure": {
                "Intercept": bmb.Prior("Normal", mu=-0.4, sigma=1),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.75),
            },
        }
        model = bmb.Model(
            formula,
            data,
            family="cure_weibull_ph",
            link=cls.link,
            priors=priors,
            center_predictors=False,
        )
        return model

    @classmethod
    def make_pymc_model(cls, data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        status = data["status"].eq("right").to_numpy(dtype=float)
        z = data["y3"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")
            status_data = pm.Data("status_data", status, dims="__obs__")
            cure_data = pm.Data("cure_y3_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            lam_value = cls.inverse_link(predictor)
            lam = pm.Deterministic("lam", lam_value, dims="__obs__")

            alpha = pm.Data("alpha", 2.5)

            cure_intercept = pm.Normal("cure_Intercept", np.float64(-0.4), np.float64(1), shape=())
            cure_slope = pm.Normal("cure_y3", np.float64(0), np.float64(0.75), shape=())
            cure_predictor = cure_intercept + cure_data * cure_slope
            probability = logit(cure_predictor)
            cure = pm.Deterministic("cure", probability, dims="__obs__")

            beta = lam ** (-1 / alpha)

            base = CureWeibull.dist(alpha=alpha, beta=beta, cure=cure)
            lower = pt.switch(pt.eq(status_data, -1), observed, -np.inf)
            upper = pt.switch(pt.eq(status_data, 1), observed, np.inf)
            pm.Censored("y1", base, lower=lower, upper=upper, observed=observed, dims="__obs__")

        return model


class TestWeibullPHSoftplus(TestWeibullPHCensored):
    link = "logexpm1"
    inverse_link = staticmethod(pt.softplus)

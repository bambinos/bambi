import numpy as np
import pymc as pm
import pytensor.tensor as pt

import bambi as bmb

from tests.integration.build.backend.pymc.helpers import ModelComparison, centered_linear_predictor


class TestMeanToScale(ModelComparison):
    data_fixture = "positive_response"
    link = "log"
    inverse_link = staticmethod(pt.exp)

    @classmethod
    def make_bambi_model(cls, data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        model = bmb.Model(formula, data, family="weibull", link=cls.link, priors=priors)
        return model

    @classmethod
    def make_pymc_model(cls, data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        x_mean = np.array([x.mean()])
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            intercept = intercept + pt.sum(x_mean * slope[None])
            predictor = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            mu_value = cls.inverse_link(predictor)
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            alpha = pm.HalfCauchy("alpha", beta=np.float64(1), shape=())

            mean_scale_ratio = pt.gamma(1 + 1 / alpha)
            beta = mu / mean_scale_ratio

            pm.Weibull("y1", alpha=alpha, beta=beta, observed=observed, dims="__obs__")

        return model


class TestSoftplusLink(TestMeanToScale):
    link = "logexpm1"
    inverse_link = staticmethod(pt.softplus)


class TestFixedShape(ModelComparison):
    data_fixture = "positive_response"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "alpha": 2.5,
        }
        model = bmb.Model(formula, data, family="weibull", priors=priors)
        return model

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        x_mean = np.array([x.mean()])
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            intercept = intercept + pt.sum(x_mean * slope[None])
            predictor = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            mu_value = pt.exp(predictor)
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            alpha = pm.Data("alpha", 2.5)

            mean_scale_ratio = pt.gamma(1 + 1 / alpha)
            beta = mu / mean_scale_ratio

            pm.Weibull("y1", alpha=alpha, beta=beta, observed=observed, dims="__obs__")

        return model


class TestModeledShape(ModelComparison):
    data_fixture = "positive_response"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("y1 ~ y2", "alpha ~ y3")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "alpha": {
                "Intercept": bmb.Prior("Normal", mu=0, sigma=0.5),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
        }
        return bmb.Model(formula, data, family="weibull", priors=priors)

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        z = data["y3"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")
            z_data = pm.Data("alpha_y3_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = centered_linear_predictor(intercept, x_data, slope, x.mean())
            mu_value = pt.exp(predictor)
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            alpha_intercept = pm.Normal("alpha_Intercept", np.float64(0), np.float64(0.5), shape=())
            alpha_slope = pm.Normal("alpha_y3", np.float64(0), np.float64(0.25), shape=())
            alpha_predictor = centered_linear_predictor(
                alpha_intercept, z_data, alpha_slope, z.mean()
            )
            alpha_value = pt.exp(alpha_predictor)
            alpha = pm.Deterministic("alpha", alpha_value, dims="__obs__")

            mean_scale_ratio = pt.gamma(1 + 1 / alpha)
            beta = mu / mean_scale_ratio

            pm.Weibull("y1", alpha=alpha, beta=beta, observed=observed, dims="__obs__")

        return model

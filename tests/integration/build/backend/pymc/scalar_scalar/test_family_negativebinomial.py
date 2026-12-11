import numpy as np
import pymc as pm
import pytensor.tensor as pt

import bambi as bmb

from tests.integration.build.backend.pymc.helpers import ModelComparison, centered_linear_predictor


class TestDispersionPrior(ModelComparison):
    data_fixture = "data_n100"

    @staticmethod
    def make_bambi_model(data):
        formula = "n1 ~ y2"

        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        model = bmb.Model(formula, data, family="negativebinomial", priors=priors)
        return model

    @staticmethod
    def make_pymc_model(data):
        y = data["n1"].to_numpy()
        x = data["y2"].to_numpy()

        x_mean = np.array([x.mean()])
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("n1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = pt.add(
                intercept,
                pt.sum(x_mean * slope[None]),
                pt.dot(x_data[:, None] - x_mean, slope[None]),
            )
            mean = pt.exp(predictor)
            mu = pm.Deterministic("mu", mean, dims="__obs__")
            alpha = pm.HalfCauchy("alpha", beta=np.float64(1), shape=())
            pm.NegativeBinomial("n1", mu=mu, alpha=alpha, observed=observed, dims="__obs__")

        return model


class TestFixedDispersion(ModelComparison):
    data_fixture = "data_n100"
    link = "log"
    inverse_link = staticmethod(pt.exp)

    @classmethod
    def make_bambi_model(cls, data):
        formula = "n1 ~ y2"

        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "alpha": 3,
        }
        model = bmb.Model(formula, data, family="negativebinomial", link=cls.link, priors=priors)
        return model

    @classmethod
    def make_pymc_model(cls, data):
        y = data["n1"].to_numpy()
        x = data["y2"].to_numpy()

        x_mean = np.array([x.mean()])
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("n1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = pt.add(
                intercept,
                pt.sum(x_mean * slope[None]),
                pt.dot(x_data[:, None] - x_mean, slope[None]),
            )
            mean = cls.inverse_link(predictor)
            mu = pm.Deterministic("mu", mean, dims="__obs__")
            alpha = pm.Data("alpha", 3)
            pm.NegativeBinomial("n1", mu=mu, alpha=alpha, observed=observed, dims="__obs__")

        return model


class TestSoftplusLink(TestFixedDispersion):
    link = "logexpm1"
    inverse_link = staticmethod(pt.softplus)


class TestModeledDispersion(ModelComparison):
    data_fixture = "data_n100"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("n1 ~ y2", "alpha ~ y3")

        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "alpha": {
                "Intercept": bmb.Prior("Normal", mu=0, sigma=0.5),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
        }
        return bmb.Model(formula, data, family="negativebinomial", priors=priors)

    @staticmethod
    def make_pymc_model(data):
        y = data["n1"].to_numpy()
        x = data["y2"].to_numpy()
        z = data["y3"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("n1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")
            z_data = pm.Data("alpha_y3_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = centered_linear_predictor(intercept, x_data, slope, x.mean())
            mean = pt.exp(predictor)
            mu = pm.Deterministic("mu", mean, dims="__obs__")
            alpha_intercept = pm.Normal("alpha_Intercept", np.float64(0), np.float64(0.5), shape=())
            alpha_slope = pm.Normal("alpha_y3", np.float64(0), np.float64(0.25), shape=())
            alpha_predictor = centered_linear_predictor(
                alpha_intercept, z_data, alpha_slope, z.mean()
            )
            alpha_value = pt.exp(alpha_predictor)
            alpha = pm.Deterministic("alpha", alpha_value, dims="__obs__")
            pm.NegativeBinomial("n1", mu=mu, alpha=alpha, observed=observed, dims="__obs__")

        return model

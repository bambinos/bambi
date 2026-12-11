import numpy as np
import pymc as pm
import pytensor.tensor as pt

import bambi as bmb

from tests.integration.build.backend.pymc.helpers import ModelComparison, centered_linear_predictor


class TestConcentrationPrior(ModelComparison):
    data_fixture = "angular_response"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        model = bmb.Model(formula, data, family="vonmises", priors=priors)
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
            mu = pm.Deterministic("mu", predictor, dims="__obs__")

            kappa = pm.HalfStudentT("kappa", nu=np.float64(4), sigma=np.float64(1), shape=())

            pm.VonMises("y1", mu=mu, kappa=kappa, observed=observed, dims="__obs__")

        return model


class TestFixedConcentration(ModelComparison):
    data_fixture = "angular_response"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "kappa": 2.5,
        }
        model = bmb.Model(formula, data, family="vonmises", priors=priors)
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
            mu = pm.Deterministic("mu", predictor, dims="__obs__")

            kappa = pm.Data("kappa", 2.5)

            pm.VonMises("y1", mu=mu, kappa=kappa, observed=observed, dims="__obs__")

        return model


class TestModeledConcentration(ModelComparison):
    data_fixture = "angular_response"
    link = {"mu": "identity", "kappa": "log"}
    inverse_link = staticmethod(pt.exp)

    @classmethod
    def make_bambi_model(cls, data):
        formula = bmb.Formula("y1 ~ y2", "kappa ~ y3")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "kappa": {
                "Intercept": bmb.Prior("Normal", mu=0, sigma=0.5),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
        }
        model = bmb.Model(formula, data, family="vonmises", link=cls.link, priors=priors)
        return model

    @classmethod
    def make_pymc_model(cls, data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        z = data["y3"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")
            z_data = pm.Data("kappa_y3_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = centered_linear_predictor(intercept, x_data, slope, x.mean())
            mu = pm.Deterministic("mu", predictor, dims="__obs__")

            kappa_intercept = pm.Normal("kappa_Intercept", np.float64(0), np.float64(0.5), shape=())
            kappa_slope = pm.Normal("kappa_y3", np.float64(0), np.float64(0.25), shape=())
            kappa_predictor = centered_linear_predictor(
                kappa_intercept, z_data, kappa_slope, z.mean()
            )
            kappa_value = cls.inverse_link(kappa_predictor)
            kappa = pm.Deterministic("kappa", kappa_value, dims="__obs__")

            pm.VonMises("y1", mu=mu, kappa=kappa, observed=observed, dims="__obs__")

        return model


class TestSoftplusLink(TestModeledConcentration):
    link = {"mu": "identity", "kappa": "logexpm1"}
    inverse_link = staticmethod(pt.softplus)

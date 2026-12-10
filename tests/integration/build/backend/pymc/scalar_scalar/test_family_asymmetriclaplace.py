import numpy as np
import pymc as pm
import pytensor.tensor as pt

import bambi as bmb

from tests.integration.build.backend.pymc.helpers import ModelComparison


class TestPriors(ModelComparison):
    data_fixture = "data_n100"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        model = bmb.Model(formula, data, family="asymmetriclaplace", priors=priors)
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

            intercept = pm.Normal("Intercept_centered", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            pm.Deterministic("Intercept", intercept - pt.sum(x_mean * slope[None]))
            predictor = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            mu = pm.Deterministic("mu", predictor, dims="__obs__")

            b = pm.HalfNormal("b", sigma=np.float64(1), shape=())
            kappa = pm.HalfNormal("kappa", sigma=np.float64(1), shape=())

            pm.AsymmetricLaplace("y1", mu=mu, b=b, kappa=kappa, observed=observed, dims="__obs__")

        return model


class TestModeledAsymmetry(ModelComparison):
    data_fixture = "data_n100"
    link = {"mu": "identity", "b": "log", "kappa": "log"}
    inverse_link = staticmethod(pt.exp)

    @classmethod
    def make_bambi_model(cls, data):
        formula = bmb.Formula("y1 ~ y2", "kappa ~ y3")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "b": 0.7,
            "kappa": {
                "Intercept": bmb.Prior("Normal", mu=0, sigma=0.5),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
        }
        model = bmb.Model(formula, data, family="asymmetriclaplace", link=cls.link, priors=priors)
        return model

    @classmethod
    def make_pymc_model(cls, data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        z = data["y3"].to_numpy()
        x_mean = np.array([x.mean()])
        z_mean = np.array([z.mean()])
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")
            z_data = pm.Data("kappa_y3_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept_centered", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            pm.Deterministic("Intercept", intercept - pt.sum(x_mean * slope[None]))
            predictor = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            mu = pm.Deterministic("mu", predictor, dims="__obs__")

            b = pm.Data("b", 0.7)

            kappa_intercept = pm.Normal(
                "kappa_Intercept_centered", np.float64(0), np.float64(0.5), shape=()
            )
            kappa_slope = pm.Normal("kappa_y3", np.float64(0), np.float64(0.25), shape=())
            pm.Deterministic(
                "kappa_Intercept", kappa_intercept - pt.sum(z_mean * kappa_slope[None])
            )
            kappa_predictor = kappa_intercept + pt.dot(z_data[:, None] - z_mean, kappa_slope[None])
            kappa_value = cls.inverse_link(kappa_predictor)
            kappa = pm.Deterministic("kappa", kappa_value, dims="__obs__")

            pm.AsymmetricLaplace("y1", mu=mu, b=b, kappa=kappa, observed=observed, dims="__obs__")

        return model


class TestSoftplusLink(TestModeledAsymmetry):
    link = {"mu": "identity", "b": "log", "kappa": "logexpm1"}
    inverse_link = staticmethod(pt.softplus)


class TestModeledScale(ModelComparison):
    data_fixture = "data_n100"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("y1 ~ y2", "b ~ y3")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "b": {
                "Intercept": bmb.Prior("Normal", mu=0, sigma=0.5),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
            "kappa": 1.5,
        }
        model = bmb.Model(
            formula, data, family="asymmetriclaplace", priors=priors, center_predictors=False
        )
        return model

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
            z_data = pm.Data("b_y3_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            mu = pm.Deterministic("mu", predictor, dims="__obs__")

            b_intercept = pm.Normal("b_Intercept", np.float64(0), np.float64(0.5), shape=())
            b_slope = pm.Normal("b_y3", np.float64(0), np.float64(0.25), shape=())
            b_predictor = b_intercept + z_data * b_slope
            b_value = pt.exp(b_predictor)
            b = pm.Deterministic("b", b_value, dims="__obs__")
            kappa = pm.Data("kappa", 1.5)

            pm.AsymmetricLaplace("y1", mu=mu, b=b, kappa=kappa, observed=observed, dims="__obs__")

        return model

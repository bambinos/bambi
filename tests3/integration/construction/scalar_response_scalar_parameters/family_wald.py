import numpy as np
import pymc as pm
import pytensor.tensor as pt

import bambi as bmb

from tests3.integration.construction.helpers import ModelComparison


class TestInverseSquaredMeanLinkWithDefaultShapePrior(ModelComparison):
    data_fixture = "positive_response"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ n1"
        priors = {
            "Intercept": bmb.Prior("HalfNormal", sigma=1),
            "n1": bmb.Prior("HalfNormal", sigma=0.5),
        }
        return bmb.Model(formula, data, family="wald", priors=priors, center_predictors=False)

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        x = data["n1"].to_numpy(dtype=float)
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("n1_data", x, dims="__obs__")

            intercept = pm.HalfNormal("Intercept", sigma=np.float64(1), shape=())
            slope = pm.HalfNormal("n1", sigma=np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            mu_value = pt.reciprocal(pt.sqrt(predictor))
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            lam = pm.HalfCauchy("lam", beta=np.float64(1), shape=())

            pm.Wald("y1", mu=mu, lam=lam, observed=observed, dims="__obs__")

        return model


class TestLogMeanLinkWithFixedShape(ModelComparison):
    data_fixture = "positive_response"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "lam": 2.5,
        }
        return bmb.Model(
            formula, data, family="wald", link="log", priors=priors, center_predictors=False
        )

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

            lam = pm.Data("lam", 2.5)

            pm.Wald("y1", mu=mu, lam=lam, observed=observed, dims="__obs__")

        return model


class TestModeledShapeAndMean(ModelComparison):
    data_fixture = "positive_response"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("y1 ~ y2", "lam ~ y3")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "lam": {
                "Intercept": bmb.Prior("Normal", mu=0, sigma=0.5),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
        }
        return bmb.Model(
            formula,
            data,
            family="wald",
            link={"mu": "log", "lam": "log"},
            priors=priors,
            center_predictors=False,
        )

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
            z_data = pm.Data("lam_y3_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            mu_value = pt.exp(predictor)
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            lam_intercept = pm.Normal("lam_Intercept", np.float64(0), np.float64(0.5), shape=())
            lam_slope = pm.Normal("lam_y3", np.float64(0), np.float64(0.25), shape=())
            lam_predictor = lam_intercept + z_data * lam_slope
            lam_value = pt.exp(lam_predictor)
            lam = pm.Deterministic("lam", lam_value, dims="__obs__")

            pm.Wald("y1", mu=mu, lam=lam, observed=observed, dims="__obs__")

        return model

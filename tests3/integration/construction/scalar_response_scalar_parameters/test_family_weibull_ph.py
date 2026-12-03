import numpy as np
import pymc as pm
import pytensor.tensor as pt

import bambi as bmb

from tests3.integration.construction.helpers import ModelComparison


class TestHazardToScaleWithDefaultShapePrior(ModelComparison):
    data_fixture = "positive_response"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        return bmb.Model(formula, data, family="weibull_ph", priors=priors, center_predictors=False)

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

            beta = lam ** (-1 / alpha)

            pm.Weibull("y1", alpha=alpha, beta=beta, observed=observed, dims="__obs__")

        return model


class TestHazardToScaleWithFixedShape(ModelComparison):
    data_fixture = "positive_response"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "alpha": 2.5,
        }
        return bmb.Model(formula, data, family="weibull_ph", priors=priors, center_predictors=False)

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

            alpha = pm.Data("alpha", 2.5)

            beta = lam ** (-1 / alpha)

            pm.Weibull("y1", alpha=alpha, beta=beta, observed=observed, dims="__obs__")

        return model


class TestHazardToScaleWithModeledShape(ModelComparison):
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
        return bmb.Model(formula, data, family="weibull_ph", priors=priors, center_predictors=False)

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
            predictor = intercept + x_data * slope
            lam_value = pt.exp(predictor)
            lam = pm.Deterministic("lam", lam_value, dims="__obs__")

            alpha_intercept = pm.Normal("alpha_Intercept", np.float64(0), np.float64(0.5), shape=())
            alpha_slope = pm.Normal("alpha_y3", np.float64(0), np.float64(0.25), shape=())
            alpha_predictor = alpha_intercept + z_data * alpha_slope
            alpha_value = pt.exp(alpha_predictor)
            alpha = pm.Deterministic("alpha", alpha_value, dims="__obs__")

            beta = lam ** (-1 / alpha)

            pm.Weibull("y1", alpha=alpha, beta=beta, observed=observed, dims="__obs__")

        return model

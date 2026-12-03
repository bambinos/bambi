from sys import float_info

import numpy as np
import pymc as pm
import pytensor.tensor as pt
from pymc.distributions.dist_math import check_parameters

import bambi as bmb

from tests3.integration.construction.helpers import ModelComparison


def zero_one_inflated_beta_reference_logp(y, mu, kappa, zoi, coi):
    zero_logp = pt.log(zoi) + pt.log1p(-coi)
    one_logp = pt.log(zoi) + pt.log(coi)

    beta_value = pt.where((y > 0) & (y < 1), y, 0.5)
    alpha = mu * kappa
    beta = (1 - mu) * kappa
    beta_logp = pm.logp(pm.Beta.dist(alpha=alpha, beta=beta), beta_value)
    interior_logp = pt.log1p(-zoi) + beta_logp

    logp = pt.switch(pt.eq(y, 0), zero_logp, pt.switch(pt.eq(y, 1), one_logp, interior_logp))
    logp = pt.switch((y >= 0) & (y <= 1), logp, -np.inf)
    return check_parameters(
        logp,
        kappa > 0,
        zoi >= 0,
        zoi <= 1,
        coi >= 0,
        coi <= 1,
        msg="kappa > 0, 0 <= zoi <= 1, 0 <= coi <= 1",
    )


class TestDefaultPrecisionAndInflationPriors(ModelComparison):
    data_fixture = "zero_one_data"

    @staticmethod
    def make_bambi_model(data):
        formula = "y ~ x"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "x": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        return bmb.Model(
            formula, data, family="zero_one_inflated_beta", priors=priors, center_predictors=False
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["y"].to_numpy()
        x = data["x"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y_data", y, dims="__obs__")
            x_data = pm.Data("x_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("x", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            probability = pt.sigmoid(predictor)
            eps = float_info.epsilon
            probability = pt.switch(pt.eq(probability, 0), eps, probability)
            probability = pt.switch(pt.eq(probability, 1), 1 - eps, probability)
            mu = pm.Deterministic("mu", probability, dims="__obs__")

            kappa = pm.HalfCauchy("kappa", beta=np.float64(1), shape=())
            zoi = pm.Beta("zoi", alpha=np.float64(1), beta=np.float64(1), shape=())
            coi = pm.Beta("coi", alpha=np.float64(1), beta=np.float64(1), shape=())

            logp = zero_one_inflated_beta_reference_logp(observed, mu, kappa, zoi, coi)
            pm.Potential("y", logp, dims="__obs__")

        return model


class TestModeledInflationWithFixedPrecision(ModelComparison):
    data_fixture = "bounded_beta_data"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("y ~ x", "zoi ~ z", "coi ~ z")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "x": bmb.Prior("Normal", mu=0, sigma=0.5),
            "kappa": 4.0,
            "zoi": {
                "Intercept": bmb.Prior("Normal", mu=-0.5, sigma=1),
                "z": bmb.Prior("Normal", mu=0, sigma=0.5),
            },
            "coi": {
                "Intercept": bmb.Prior("Normal", mu=0.25, sigma=0.75),
                "z": bmb.Prior("Normal", mu=0, sigma=0.35),
            },
        }
        return bmb.Model(
            formula, data, family="zero_one_inflated_beta", priors=priors, center_predictors=False
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["y"].to_numpy()
        x = data["x"].to_numpy()
        z = data["z"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y_data", y, dims="__obs__")
            x_data = pm.Data("x_data", x, dims="__obs__")
            zoi_data = pm.Data("zoi_z_data", z, dims="__obs__")
            coi_data = pm.Data("coi_z_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("x", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            probability = pt.sigmoid(predictor)
            eps = float_info.epsilon
            probability = pt.switch(pt.eq(probability, 0), eps, probability)
            probability = pt.switch(pt.eq(probability, 1), 1 - eps, probability)
            mu = pm.Deterministic("mu", probability, dims="__obs__")

            kappa = pm.Data("kappa", 4.0)

            zoi_intercept = pm.Normal("zoi_Intercept", np.float64(-0.5), np.float64(1), shape=())
            zoi_slope = pm.Normal("zoi_z", np.float64(0), np.float64(0.5), shape=())
            zoi_predictor = zoi_intercept + zoi_data * zoi_slope
            zoi_value = pt.sigmoid(zoi_predictor)
            zoi_value = pt.switch(pt.eq(zoi_value, 0), eps, zoi_value)
            zoi_value = pt.switch(pt.eq(zoi_value, 1), 1 - eps, zoi_value)
            zoi = pm.Deterministic("zoi", zoi_value, dims="__obs__")

            coi_intercept = pm.Normal("coi_Intercept", np.float64(0.25), np.float64(0.75), shape=())
            coi_slope = pm.Normal("coi_z", np.float64(0), np.float64(0.35), shape=())
            coi_predictor = coi_intercept + coi_data * coi_slope
            coi_value = pt.sigmoid(coi_predictor)
            coi_value = pt.switch(pt.eq(coi_value, 0), eps, coi_value)
            coi_value = pt.switch(pt.eq(coi_value, 1), 1 - eps, coi_value)
            coi = pm.Deterministic("coi", coi_value, dims="__obs__")

            logp = zero_one_inflated_beta_reference_logp(observed, mu, kappa, zoi, coi)
            pm.Potential("y", logp, dims="__obs__")

        return model


class TestModeledPrecisionWithFixedInflation(ModelComparison):
    data_fixture = "bounded_beta_data"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("y ~ x", "kappa ~ z")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "x": bmb.Prior("Normal", mu=0, sigma=0.5),
            "zoi": 0.4,
            "coi": 0.65,
            "kappa": {
                "Intercept": bmb.Prior("Normal", mu=0.25, sigma=0.5),
                "z": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
        }
        return bmb.Model(
            formula, data, family="zero_one_inflated_beta", priors=priors, center_predictors=False
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["y"].to_numpy()
        x = data["x"].to_numpy()
        z = data["z"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y_data", y, dims="__obs__")
            x_data = pm.Data("x_data", x, dims="__obs__")
            kappa_data = pm.Data("kappa_z_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("x", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            probability = pt.sigmoid(predictor)
            eps = float_info.epsilon
            probability = pt.switch(pt.eq(probability, 0), eps, probability)
            probability = pt.switch(pt.eq(probability, 1), 1 - eps, probability)
            mu = pm.Deterministic("mu", probability, dims="__obs__")

            zoi = pm.Data("zoi", 0.4)
            coi = pm.Data("coi", 0.65)

            kappa_intercept = pm.Normal(
                "kappa_Intercept", np.float64(0.25), np.float64(0.5), shape=()
            )
            kappa_slope = pm.Normal("kappa_z", np.float64(0), np.float64(0.25), shape=())
            kappa_predictor = kappa_intercept + kappa_data * kappa_slope
            kappa_value = pt.exp(kappa_predictor)
            kappa = pm.Deterministic("kappa", kappa_value, dims="__obs__")

            logp = zero_one_inflated_beta_reference_logp(observed, mu, kappa, zoi, coi)
            pm.Potential("y", logp, dims="__obs__")

        return model

import numpy as np
import pymc as pm
import pytest
import pytensor.tensor as pt

import bambi as bmb

from tests3.integration.construction.helpers import ModelComparison


class TestMeanToRateConversion(ModelComparison):
    data_fixture = "positive_response"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        return bmb.Model(
            formula, data, family="exponential", priors=priors, center_predictors=False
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

            rate = 1 / mu

            pm.Exponential("y1", lam=rate, observed=observed, dims="__obs__")

        return model


class TestRateWithRightCensoredTimes(ModelComparison):
    data_fixture = "right_censored_times"

    @pytest.fixture
    def right_censored_times(self, positive_response):
        time = positive_response["y1"]
        follow_up = 1.5
        status = np.where(time > follow_up, "right", "none")
        return positive_response.assign(y1=time.clip(upper=follow_up), status=status)

    @staticmethod
    def make_bambi_model(data):
        formula = "censored(y1, status) ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        return bmb.Model(
            formula, data, family="exponential", priors=priors, center_predictors=False
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        status = data["status"].eq("right").to_numpy(dtype=float)
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")
            status_data = pm.Data("status_data", status, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            mu_value = pt.exp(predictor)
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            rate = 1 / mu
            lower = pt.switch(pt.eq(status_data, -1), observed, -np.inf)
            upper = pt.switch(pt.eq(status_data, 1), observed, np.inf)

            pm.Censored(
                "y1",
                pm.Exponential.dist(lam=rate),
                lower=lower,
                upper=upper,
                observed=observed,
                dims="__obs__",
            )

        return model

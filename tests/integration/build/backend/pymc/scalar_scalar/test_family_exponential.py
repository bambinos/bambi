import numpy as np
import pymc as pm
import pytest
import pytensor.tensor as pt

import bambi as bmb

from tests.integration.build.backend.pymc.helpers import ModelComparison


class TestMeanToRate(ModelComparison):
    data_fixture = "positive_response"
    formula = "y1 ~ y2"
    link = "log"
    inverse_link = staticmethod(pt.exp)

    @classmethod
    def make_bambi_model(cls, data):
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        model = bmb.Model(cls.formula, data, family="exponential", link=cls.link, priors=priors)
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

            intercept = pm.Normal("Intercept_centered", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            pm.Deterministic("Intercept", intercept - pt.sum(x_mean * slope[None]))
            predictor = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            mu_value = cls.inverse_link(predictor)
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            rate = 1 / mu

            cls.make_pymc_response(data, rate, observed)

        return model

    @staticmethod
    def make_pymc_response(_data, rate, observed):
        pm.Exponential("y1", lam=rate, observed=observed, dims="__obs__")


class TestSoftplusLink(TestMeanToRate):
    link = "logexpm1"
    inverse_link = staticmethod(pt.softplus)


class TestRightCensoring(ModelComparison):
    data_fixture = "right_censored_times"

    @staticmethod
    def make_bambi_model(data):
        formula = "censored(y1, status) ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        model = bmb.Model(formula, data, family="exponential", priors=priors)
        return model

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        status = data["status"].eq("right").to_numpy(dtype=float)
        x_mean = np.array([x.mean()])
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")
            status_data = pm.Data("status_data", status, dims="__obs__")

            intercept = pm.Normal("Intercept_centered", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            pm.Deterministic("Intercept", intercept - pt.sum(x_mean * slope[None]))
            predictor = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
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


class TestRightTruncation(TestMeanToRate):
    data_fixture = "right_truncated_times"
    formula = "truncated(y1, ub=follow_up) ~ y2"

    @pytest.fixture
    def right_truncated_times(self, positive_response):
        follow_up = np.where(positive_response["y2"] > 0, 1.5, 2.0)
        data = positive_response.assign(follow_up=follow_up)
        return data.loc[data["y1"] <= data["follow_up"]]

    @staticmethod
    def make_pymc_response(data, rate, observed):
        upper = pm.Data("follow_up_data", data["follow_up"].to_numpy(), dims="__obs__")
        pm.Truncated(
            "y1", pm.Exponential.dist(lam=rate), upper=upper, observed=observed, dims="__obs__"
        )


class TestConstrainedTimes(TestMeanToRate):
    data_fixture = "bounded_times"
    formula = "constrained(y1, ub=1.0) ~ y2"

    @pytest.fixture
    def bounded_times(self, positive_response):
        time = positive_response["y1"]
        return positive_response.assign(y1=time / (1 + time))

    @staticmethod
    def make_pymc_response(_data, rate, observed):
        pm.Truncated(
            "y1", pm.Exponential.dist(lam=rate), upper=1.0, observed=observed, dims="__obs__"
        )

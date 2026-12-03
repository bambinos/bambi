from sys import float_info

import numpy as np
import pymc as pm
import pytest
import pytensor.tensor as pt
from pymc.distributions.dist_math import check_parameters
from pymc.distributions.distribution import support_point
from pymc.distributions.shape_utils import rv_size_is_none
from pymc.model.fgraph import fgraph_from_model, model_from_fgraph, model_potential
from pymc.testing import assert_equivalent_model
from pytensor.graph.rewriting.utils import rewrite_graph

import bambi as bmb

from tests3.integration.construction.helpers import ModelComparison
from tests3.integration.construction.scalar_response_scalar_parameters.test_family_loglogistic import (
    loglogistic_reference_logp,
)


@pytest.fixture
def event_times_with_cure(positive_response):
    time = positive_response["y1"].where(positive_response["b1"] == 1, np.inf)
    return positive_response.assign(y1=time)


@pytest.fixture
def right_censored_event_times(positive_response):
    time = positive_response["y1"]
    follow_up = 1.5
    status = np.where(time > follow_up, "right", "none")
    return positive_response.assign(y1=time.clip(upper=follow_up), status=status)


def cure_reference_logp(time, cure, susceptible):
    safe_time = pt.switch(pt.isinf(time), support_point(susceptible), time)
    event_logp = pt.log1p(-cure) + pm.logp(susceptible, safe_time)
    logp = pt.switch(pt.eq(time, np.inf), pt.log(cure), event_logp)
    logp = pt.switch(pt.eq(time, -np.inf), -np.inf, logp)
    return check_parameters(logp, cure >= 0, cure <= 1)


def cure_reference_dist(susceptible_dist, cure_probability, **parameters):
    names = tuple(parameters)

    def susceptible(values, **kwargs):
        return susceptible_dist(**dict(zip(names, values, strict=True)), **kwargs)

    def logp(time, cure, *values):
        return cure_reference_logp(time, cure, susceptible(values))

    def logcdf(time, cure, *values):
        # The complement for finite t is cure + (1 - cure) * S(t).
        base = susceptible(values)
        safe_time = pt.switch(pt.isinf(time), support_point(base), time)
        logcdf = pt.log1p(-cure) + pm.logcdf(base, safe_time)
        logcdf = pt.switch(pt.eq(time, np.inf), 0.0, logcdf)
        logcdf = pt.switch(pt.eq(time, -np.inf), -np.inf, logcdf)
        return check_parameters(logcdf, cure >= 0, cure <= 1)

    def draw(cure, *args):
        *values, size = args
        if rv_size_is_none(size):
            size = pt.broadcast_shape(cure, *values)
        cured = pm.Bernoulli.dist(p=cure, size=size)
        return pt.switch(cured, np.inf, susceptible(values, size=size))

    signature = ",".join(["()"] * (len(parameters) + 1)) + "->()"
    return pm.CustomDist.dist(
        cure_probability,
        *parameters.values(),
        logp=logp,
        logcdf=logcdf,
        dist=draw,
        signature=signature,
    )


class CensoredCureComparison(ModelComparison):
    def test_bambi_matches_pymc(self, request):
        data = request.getfixturevalue(self.data_fixture)
        model = self.make_bambi_model(data)
        expected = self.make_pymc_model(data)
        model.build()
        actual = model.backend.model

        # Censored wraps a CustomDist operator whose identity differs between the two graphs.
        models = []
        for pymc_model in (actual, expected):
            (observed,) = pymc_model.observed_RVs
            assert isinstance(observed.owner.op, pm.Censored.rv_type)
            graph, variables = fgraph_from_model(pymc_model)
            node = variables[observed]
            rv, value = node.owner.inputs
            logp = pm.logp(rv, value, warn_rvs=False)
            dims = node.owner.op.dims
            graph.replace(node, model_potential(logp, node.name, *dims), import_missing=True)
            rewrite_graph(graph, include=("canonicalize",))
            models.append(model_from_fgraph(graph))

        assert_equivalent_model(*models)
        assert actual.coords == expected.coords


class TestCureExponentialMeanToRateWithDefaultCurePrior(ModelComparison):
    data_fixture = "event_times_with_cure"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        return bmb.Model(
            formula, data, family="cure_exponential", priors=priors, center_predictors=False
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

            cure = pm.Beta("cure", alpha=np.float64(2), beta=np.float64(2), shape=())

            rate = 1 / mu

            susceptible = pm.Exponential.dist(lam=rate)
            logp = cure_reference_logp(observed, cure, susceptible)
            pm.Potential("y1", logp, dims="__obs__")

        return model


class TestCureExponentialRightCensoringWithModeledCure(CensoredCureComparison):
    data_fixture = "right_censored_event_times"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("censored(y1, status) ~ y2", "cure ~ y3")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "cure": {
                "Intercept": bmb.Prior("Normal", mu=-0.4, sigma=1),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.75),
            },
        }
        return bmb.Model(
            formula, data, family="cure_exponential", priors=priors, center_predictors=False
        )

    @staticmethod
    def make_pymc_model(data):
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
            mu_value = pt.exp(predictor)
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            cure_intercept = pm.Normal("cure_Intercept", np.float64(-0.4), np.float64(1), shape=())
            cure_slope = pm.Normal("cure_y3", np.float64(0), np.float64(0.75), shape=())
            cure_predictor = cure_intercept + cure_data * cure_slope
            probability = pt.sigmoid(cure_predictor)
            eps = float_info.epsilon
            probability = pt.switch(pt.eq(probability, 0), eps, probability)
            probability = pt.switch(pt.eq(probability, 1), 1 - eps, probability)
            cure = pm.Deterministic("cure", probability, dims="__obs__")

            rate = 1 / mu

            base = cure_reference_dist(pm.Exponential.dist, cure, lam=rate)
            lower = pt.switch(pt.eq(status_data, -1), observed, -np.inf)
            upper = pt.switch(pt.eq(status_data, 1), observed, np.inf)
            pm.Censored("y1", base, lower=lower, upper=upper, observed=observed, dims="__obs__")

        return model


class TestCureExponentialMeanToRateWithFixedCure(ModelComparison):
    data_fixture = "event_times_with_cure"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "cure": 0.35,
        }
        return bmb.Model(
            formula, data, family="cure_exponential", priors=priors, center_predictors=False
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

            cure = pm.Data("cure", 0.35)

            rate = 1 / mu

            susceptible = pm.Exponential.dist(lam=rate)
            logp = cure_reference_logp(observed, cure, susceptible)
            pm.Potential("y1", logp, dims="__obs__")

        return model


class TestCureGammaDefaultShapeAndCurePriors(ModelComparison):
    data_fixture = "event_times_with_cure"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        return bmb.Model(formula, data, family="cure_gamma", priors=priors, center_predictors=False)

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

            susceptible = pm.Gamma.dist(mu=mu, sigma=sigma)
            logp = cure_reference_logp(observed, cure, susceptible)
            pm.Potential("y1", logp, dims="__obs__")

        return model


class TestCureGammaRightCensoringWithModeledShapeAndCure(CensoredCureComparison):
    data_fixture = "right_censored_event_times"

    @staticmethod
    def make_bambi_model(data):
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
        return bmb.Model(formula, data, family="cure_gamma", priors=priors, center_predictors=False)

    @staticmethod
    def make_pymc_model(data):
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
            probability = pt.sigmoid(cure_predictor)
            eps = float_info.epsilon
            probability = pt.switch(pt.eq(probability, 0), eps, probability)
            probability = pt.switch(pt.eq(probability, 1), 1 - eps, probability)
            cure = pm.Deterministic("cure", probability, dims="__obs__")

            sigma = mu / alpha**0.5

            base = cure_reference_dist(pm.Gamma.dist, cure, mu=mu, sigma=sigma)
            lower = pt.switch(pt.eq(status_data, -1), observed, -np.inf)
            upper = pt.switch(pt.eq(status_data, 1), observed, np.inf)
            pm.Censored("y1", base, lower=lower, upper=upper, observed=observed, dims="__obs__")

        return model


class TestCureGammaFixedShapeAndCure(ModelComparison):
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
        return bmb.Model(formula, data, family="cure_gamma", priors=priors, center_predictors=False)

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

            susceptible = pm.Gamma.dist(mu=mu, sigma=sigma)
            logp = cure_reference_logp(observed, cure, susceptible)
            pm.Potential("y1", logp, dims="__obs__")

        return model


class TestCureLogNormalDefaultLogScaleAndCurePriors(ModelComparison):
    data_fixture = "event_times_with_cure"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        return bmb.Model(
            formula, data, family="cure_lognormal", priors=priors, center_predictors=False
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
            mu = pm.Deterministic("mu", predictor, dims="__obs__")

            sigma = pm.HalfNormal("sigma", sigma=np.float64(1), shape=())
            cure = pm.Beta("cure", alpha=np.float64(2), beta=np.float64(2), shape=())

            susceptible = pm.LogNormal.dist(mu=mu, sigma=sigma)
            logp = cure_reference_logp(observed, cure, susceptible)
            pm.Potential("y1", logp, dims="__obs__")

        return model


class TestCureLogNormalRightCensoringWithModeledScale(CensoredCureComparison):
    data_fixture = "right_censored_event_times"

    @staticmethod
    def make_bambi_model(data):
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
        return bmb.Model(
            formula, data, family="cure_lognormal", priors=priors, center_predictors=False
        )

    @staticmethod
    def make_pymc_model(data):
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

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            mu = pm.Deterministic("mu", predictor, dims="__obs__")

            cure = pm.Data("cure", 0.35)

            sigma_intercept = pm.Normal(
                "sigma_Intercept", np.float64(0.25), np.float64(0.5), shape=()
            )
            sigma_slope = pm.Normal("sigma_y3", np.float64(0), np.float64(0.25), shape=())
            sigma_predictor = sigma_intercept + sigma_data * sigma_slope
            sigma_value = pt.exp(sigma_predictor)
            sigma = pm.Deterministic("sigma", sigma_value, dims="__obs__")

            base = cure_reference_dist(pm.LogNormal.dist, cure, mu=mu, sigma=sigma)
            lower = pt.switch(pt.eq(status_data, -1), observed, -np.inf)
            upper = pt.switch(pt.eq(status_data, 1), observed, np.inf)
            pm.Censored("y1", base, lower=lower, upper=upper, observed=observed, dims="__obs__")

        return model


def loglogistic_reference_dist(mu, alpha, size=None):
    def draw(mu, alpha, size):
        return pt.exp(pm.Logistic.dist(mu=mu, s=alpha, size=size))

    def logcdf(time, mu, alpha):
        standardized = (pt.log(time) - mu) / alpha
        logcdf = -pt.softplus(-standardized)
        logcdf = pt.switch(time > 0, logcdf, -np.inf)
        return check_parameters(logcdf, alpha > 0, msg="alpha > 0")

    def median(_rv, size, mu, alpha):
        point = pt.exp(mu + pt.zeros_like(alpha))
        if not rv_size_is_none(size):
            point = pt.full(size, point)
        return point

    return pm.CustomDist.dist(
        mu,
        alpha,
        dist=draw,
        logp=loglogistic_reference_logp,
        logcdf=logcdf,
        support_point=median,
        signature="(),()->()",
        size=size,
    )


class TestCureLogLogisticDefaultScaleAndCurePriors(ModelComparison):
    data_fixture = "event_times_with_cure"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        return bmb.Model(
            formula, data, family="cure_loglogistic", priors=priors, center_predictors=False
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
            mu = pm.Deterministic("mu", predictor, dims="__obs__")

            alpha = pm.HalfNormal("alpha", sigma=np.float64(1), shape=())
            cure = pm.Beta("cure", alpha=np.float64(2), beta=np.float64(2), shape=())

            susceptible = loglogistic_reference_dist(mu=mu, alpha=alpha)
            logp = cure_reference_logp(observed, cure, susceptible)
            pm.Potential("y1", logp, dims="__obs__")

        return model


class TestCureLogLogisticRightCensoringWithModeledCure(CensoredCureComparison):
    data_fixture = "right_censored_event_times"

    @staticmethod
    def make_bambi_model(data):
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
        return bmb.Model(
            formula, data, family="cure_loglogistic", priors=priors, center_predictors=False
        )

    @staticmethod
    def make_pymc_model(data):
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
            probability = pt.sigmoid(cure_predictor)
            eps = float_info.epsilon
            probability = pt.switch(pt.eq(probability, 0), eps, probability)
            probability = pt.switch(pt.eq(probability, 1), 1 - eps, probability)
            cure = pm.Deterministic("cure", probability, dims="__obs__")

            base = cure_reference_dist(loglogistic_reference_dist, cure, mu=mu, alpha=alpha)
            lower = pt.switch(pt.eq(status_data, -1), observed, -np.inf)
            upper = pt.switch(pt.eq(status_data, 1), observed, np.inf)
            pm.Censored("y1", base, lower=lower, upper=upper, observed=observed, dims="__obs__")

        return model


class TestCureWeibullMeanToScaleWithDefaultPriors(ModelComparison):
    data_fixture = "event_times_with_cure"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        return bmb.Model(
            formula, data, family="cure_weibull", priors=priors, center_predictors=False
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

            alpha = pm.HalfCauchy("alpha", beta=np.float64(1), shape=())
            cure = pm.Beta("cure", alpha=np.float64(2), beta=np.float64(2), shape=())

            mean_scale_ratio = pt.gamma(1 + 1 / alpha)
            beta = mu / mean_scale_ratio

            susceptible = pm.Weibull.dist(alpha=alpha, beta=beta)
            logp = cure_reference_logp(observed, cure, susceptible)
            pm.Potential("y1", logp, dims="__obs__")

        return model


class TestCureWeibullRightCensoringWithModeledShapeAndCure(CensoredCureComparison):
    data_fixture = "right_censored_event_times"

    @staticmethod
    def make_bambi_model(data):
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
        return bmb.Model(
            formula, data, family="cure_weibull", priors=priors, center_predictors=False
        )

    @staticmethod
    def make_pymc_model(data):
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
            probability = pt.sigmoid(cure_predictor)
            eps = float_info.epsilon
            probability = pt.switch(pt.eq(probability, 0), eps, probability)
            probability = pt.switch(pt.eq(probability, 1), 1 - eps, probability)
            cure = pm.Deterministic("cure", probability, dims="__obs__")

            mean_scale_ratio = pt.gamma(1 + 1 / alpha)
            beta = mu / mean_scale_ratio

            base = cure_reference_dist(pm.Weibull.dist, cure, alpha=alpha, beta=beta)
            lower = pt.switch(pt.eq(status_data, -1), observed, -np.inf)
            upper = pt.switch(pt.eq(status_data, 1), observed, np.inf)
            pm.Censored("y1", base, lower=lower, upper=upper, observed=observed, dims="__obs__")

        return model


class TestCureWeibullPHHazardToScaleWithDefaultPriors(ModelComparison):
    data_fixture = "event_times_with_cure"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        return bmb.Model(
            formula, data, family="cure_weibull_ph", priors=priors, center_predictors=False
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
            lam_value = pt.exp(predictor)
            lam = pm.Deterministic("lam", lam_value, dims="__obs__")

            alpha = pm.HalfCauchy("alpha", beta=np.float64(1), shape=())
            cure = pm.Beta("cure", alpha=np.float64(2), beta=np.float64(2), shape=())

            beta = lam ** (-1 / alpha)

            susceptible = pm.Weibull.dist(alpha=alpha, beta=beta)
            logp = cure_reference_logp(observed, cure, susceptible)
            pm.Potential("y1", logp, dims="__obs__")

        return model


class TestCureWeibullPHRightCensoringWithFixedShape(CensoredCureComparison):
    data_fixture = "right_censored_event_times"

    @staticmethod
    def make_bambi_model(data):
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
        return bmb.Model(
            formula, data, family="cure_weibull_ph", priors=priors, center_predictors=False
        )

    @staticmethod
    def make_pymc_model(data):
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
            lam_value = pt.exp(predictor)
            lam = pm.Deterministic("lam", lam_value, dims="__obs__")

            alpha = pm.Data("alpha", 2.5)

            cure_intercept = pm.Normal("cure_Intercept", np.float64(-0.4), np.float64(1), shape=())
            cure_slope = pm.Normal("cure_y3", np.float64(0), np.float64(0.75), shape=())
            cure_predictor = cure_intercept + cure_data * cure_slope
            probability = pt.sigmoid(cure_predictor)
            eps = float_info.epsilon
            probability = pt.switch(pt.eq(probability, 0), eps, probability)
            probability = pt.switch(pt.eq(probability, 1), 1 - eps, probability)
            cure = pm.Deterministic("cure", probability, dims="__obs__")

            beta = lam ** (-1 / alpha)

            base = cure_reference_dist(pm.Weibull.dist, cure, alpha=alpha, beta=beta)
            lower = pt.switch(pt.eq(status_data, -1), observed, -np.inf)
            upper = pt.switch(pt.eq(status_data, 1), observed, np.inf)
            pm.Censored("y1", base, lower=lower, upper=upper, observed=observed, dims="__obs__")

        return model

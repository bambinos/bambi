import numpy as np
import pymc as pm
import pytensor.tensor as pt
from pymc.distributions.dist_math import check_parameters
from pymc.model.fgraph import fgraph_from_model, model_from_fgraph, model_potential
from pymc.testing import assert_equivalent_model

import bambi as bmb

from tests3.integration.construction.helpers import ModelComparison, canonical_model


def loglogistic_reference_logp(value, mu, alpha):
    standardized = (pt.log(value) - mu) / alpha
    log_jacobian = pt.log(value)
    normalizer = 2 * pt.softplus(standardized)
    logp = standardized - pt.log(alpha) - log_jacobian - normalizer
    logp = pt.switch(value > 0, logp, -np.inf)
    return check_parameters(logp, alpha > 0, msg="alpha > 0")


class LogLogisticComparison(ModelComparison):
    def test_bambi_matches_pymc(self, request):
        data = request.getfixturevalue(self.data_fixture)
        model = self.make_bambi_model(data)
        expected = self.make_pymc_model(data)
        model.build()
        actual = model.backend.model

        # Canonicalize the parameter graphs before expanding the CustomDist logp.
        models = []
        for pymc_model in (actual, expected):
            pymc_model = canonical_model(pymc_model)
            (observed,) = pymc_model.observed_RVs
            graph, variables = fgraph_from_model(pymc_model)
            node = variables[observed]
            rv, value = node.owner.inputs
            logp = pm.logp(rv, value, warn_rvs=False)
            dims = node.owner.op.dims
            graph.replace(node, model_potential(logp, node.name, *dims), import_missing=True)
            models.append(canonical_model(model_from_fgraph(graph)))

        assert_equivalent_model(*models)
        assert actual.coords == expected.coords


class TestDefaultLogisticScalePrior(LogLogisticComparison):
    data_fixture = "positive_response"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        return bmb.Model(
            formula, data, family="loglogistic", priors=priors, center_predictors=False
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

            pm.CustomDist(
                "y1",
                mu,
                alpha,
                logp=loglogistic_reference_logp,
                signature="(),()->()",
                observed=observed,
                dims="__obs__",
            )

        return model


class TestFixedLogisticScale(LogLogisticComparison):
    data_fixture = "positive_response"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "alpha": 0.7,
        }
        return bmb.Model(
            formula, data, family="loglogistic", priors=priors, center_predictors=False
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

            alpha = pm.Data("alpha", 0.7)

            pm.CustomDist(
                "y1",
                mu,
                alpha,
                logp=loglogistic_reference_logp,
                signature="(),()->()",
                observed=observed,
                dims="__obs__",
            )

        return model


class TestModeledLogisticScale(LogLogisticComparison):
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
        return bmb.Model(
            formula, data, family="loglogistic", priors=priors, center_predictors=False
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
            z_data = pm.Data("alpha_y3_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            mu = pm.Deterministic("mu", predictor, dims="__obs__")

            alpha_intercept = pm.Normal("alpha_Intercept", np.float64(0), np.float64(0.5), shape=())
            alpha_slope = pm.Normal("alpha_y3", np.float64(0), np.float64(0.25), shape=())
            alpha_predictor = alpha_intercept + z_data * alpha_slope
            alpha_value = pt.exp(alpha_predictor)
            alpha = pm.Deterministic("alpha", alpha_value, dims="__obs__")

            pm.CustomDist(
                "y1",
                mu,
                alpha,
                logp=loglogistic_reference_logp,
                signature="(),()->()",
                observed=observed,
                dims="__obs__",
            )

        return model

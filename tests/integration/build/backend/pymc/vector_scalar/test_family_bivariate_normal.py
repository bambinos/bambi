import numpy as np
import pymc as pm
import pytensor.tensor as pt
from formulae.transforms import BSpline

import bambi as bmb
from tests.integration.build.backend.pymc.helpers import ModelComparison


# A custom family exercises a vector response with a scalar modeled parameter.
class BivariateNormal(bmb.Family):
    RESPONSE_NDIM = 1

    def __init__(self):
        def bivariate_normal(name, rho, **kwargs):
            off_diagonal = np.array([[0.0, 1.0], [1.0, 0.0]])
            covariance = np.eye(2) + rho[:, None, None] * off_diagonal
            return pm.MvNormal(name, mu=np.zeros(2), cov=covariance, **kwargs)

        likelihood = bmb.Likelihood(
            "BivariateNormal", params=["rho"], parent="rho", dist=bivariate_normal
        )
        link = bmb.Link("correlation", inverse_link=lambda eta: 2 * pt.sigmoid(eta) - 1)
        super().__init__("bivariate_normal", likelihood, link)


class TestLinearCorrelation(ModelComparison):
    data_fixture = "bivariate_normal_data"

    @staticmethod
    def make_bambi_model(data):
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "x": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        return bmb.Model("c(y1, y2) ~ x", data, family=BivariateNormal(), priors=priors)

    @staticmethod
    def make_pymc_model(data):
        y = data[["y1", "y2"]].to_numpy()
        x = data["x"].to_numpy()
        x_mean = np.array([x.mean()])
        coords = {"__obs__": range(len(data)), "y1_y2_dim": range(2)}
        response_dims = ("__obs__", "y1_y2_dim")
        off_diagonal = np.array([[0.0, 1.0], [1.0, 0.0]])
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_y2_data", y, dims=response_dims)
            x_data = pm.Data("x_data", x, dims="__obs__")
            intercept = pm.Normal("Intercept_centered", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("x", np.float64(0), np.float64(0.5), shape=())
            pm.Deterministic("Intercept", intercept - pt.sum(x_mean * slope[None]))
            eta = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            rho_value = 2 * pt.sigmoid(eta) - 1
            rho = pm.Deterministic("rho", rho_value, dims="__obs__")
            covariance = np.eye(2) + rho[:, None, None] * off_diagonal
            pm.MvNormal(
                "y1_y2", mu=np.zeros(2), cov=covariance, observed=observed, dims=response_dims
            )

        return model


class TestGroupSpecificCorrelation(ModelComparison):
    data_fixture = "bivariate_normal_data"

    @staticmethod
    def make_bambi_model(data):
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "x": bmb.Prior("Normal", mu=0, sigma=0.5),
            "1|group": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=0.7)),
        }
        return bmb.Model(
            "c(y1, y2) ~ 1 + x + (1 | group)", data, family=BivariateNormal(), priors=priors
        )

    @staticmethod
    def make_pymc_model(data):
        y = data[["y1", "y2"]].to_numpy()
        x = data["x"].to_numpy()
        x_mean = np.array([x.mean()])
        groups, codes = np.unique(data["group"], return_inverse=True)
        coords = {"__obs__": range(len(data)), "y1_y2_dim": range(2), "group_dim": groups}
        response_dims = ("__obs__", "y1_y2_dim")
        off_diagonal = np.array([[0.0, 1.0], [1.0, 0.0]])
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_y2_data", y, dims=response_dims)
            x_data = pm.Data("x_data", x, dims="__obs__")
            group = pm.Data("group__idx", codes.astype("int32"), dims="__obs__")
            intercept = pm.Normal("Intercept_centered", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("x", np.float64(0), np.float64(0.5), shape=())
            pm.Deterministic("Intercept", intercept - pt.sum(x_mean * slope[None]))
            sigma = pm.HalfNormal("1|group_sigma", np.float64(0.7), shape=())
            offsets = pm.Normal("1|group_offset", 0, 1, dims="group_dim")
            intercepts = pm.Deterministic("1|group", offsets * sigma, dims="group_dim")

            eta = intercept + pt.dot(x_data[:, None] - x_mean, slope[None]) + intercepts[group]
            rho = pm.Deterministic("rho", 2 * pt.sigmoid(eta) - 1, dims="__obs__")
            covariance = np.eye(2) + rho[:, None, None] * off_diagonal
            pm.MvNormal(
                "y1_y2", mu=np.zeros(2), cov=covariance, observed=observed, dims=response_dims
            )

        return model


class TestCategoricalCorrelation(ModelComparison):
    data_fixture = "bivariate_normal_data"

    @staticmethod
    def make_bambi_model(data):
        priors = {"condition": bmb.Prior("Normal", mu=0, sigma=0.5)}
        return bmb.Model("c(y1, y2) ~ 0 + condition", data, family=BivariateNormal(), priors=priors)

    @staticmethod
    def make_pymc_model(data):
        y = data[["y1", "y2"]].to_numpy()
        levels, codes = np.unique(data["condition"], return_inverse=True)
        design = np.eye(len(levels))[codes]
        coords = {"__obs__": range(len(data)), "y1_y2_dim": range(2), "condition_dim": levels}
        response_dims = ("__obs__", "y1_y2_dim")
        off_diagonal = np.array([[0.0, 1.0], [1.0, 0.0]])
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_y2_data", y, dims=response_dims)
            condition = pm.Data("condition_data", design, dims=("__obs__", "condition_dim"))
            coefficients = pm.Normal(
                "condition", np.zeros(len(levels)), np.full(len(levels), 0.5), dims="condition_dim"
            )

            eta = pt.dot(condition, coefficients)
            rho = pm.Deterministic("rho", 2 * pt.sigmoid(eta) - 1, dims="__obs__")
            covariance = np.eye(2) + rho[:, None, None] * off_diagonal
            pm.MvNormal(
                "y1_y2", mu=np.zeros(2), cov=covariance, observed=observed, dims=response_dims
            )

        return model


class TestSplineCorrelation(ModelComparison):
    data_fixture = "bivariate_normal_data"

    @staticmethod
    def make_bambi_model(data):
        priors = {"bs(x, df=4)": bmb.Prior("Normal", mu=0, sigma=0.5)}
        return bmb.Model(
            "c(y1, y2) ~ 0 + bs(x, df=4)", data, family=BivariateNormal(), priors=priors
        )

    @staticmethod
    def make_pymc_model(data):
        y = data[["y1", "y2"]].to_numpy()
        basis = BSpline()(data["x"].to_numpy(), df=4)
        basis_dim = "bs(x, df=4)_dim"
        coords = {"__obs__": range(len(data)), "y1_y2_dim": range(2), basis_dim: range(4)}
        response_dims = ("__obs__", "y1_y2_dim")
        off_diagonal = np.array([[0.0, 1.0], [1.0, 0.0]])
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_y2_data", y, dims=response_dims)
            design = pm.Data("bs(x, df=4)_data", basis, dims=("__obs__", basis_dim))
            coefficients = pm.Normal("bs(x, df=4)", np.zeros(4), np.full(4, 0.5), dims=basis_dim)

            eta = pt.dot(design, coefficients)
            rho = pm.Deterministic("rho", 2 * pt.sigmoid(eta) - 1, dims="__obs__")
            covariance = np.eye(2) + rho[:, None, None] * off_diagonal
            pm.MvNormal(
                "y1_y2", mu=np.zeros(2), cov=covariance, observed=observed, dims=response_dims
            )

        return model

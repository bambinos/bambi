import numpy as np
import pymc as pm
import pytest
import pytensor.tensor as pt

import bambi as bmb
from tests.integration.build.backend.pymc.helpers import ModelComparison


@pytest.fixture
def incomplete_counts(vector_counts):
    data = vector_counts.copy()
    data.loc[[0, 1], "c1"] += [2, 1]
    data["n"] = data[["c1", "c2", "c3"]].sum(axis=1)
    data.loc[1, "x"] = np.nan
    return data


def concentration_coords(n_obs, columns):
    dim = f"{'_'.join(columns)}_dim"
    return {"__obs__": range(n_obs), dim: columns, f"{dim}_reduced": columns[1:]}


class TestFullCategorySlopes(ModelComparison):
    data_fixture = "data_multinomial"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("counts(y1, y2, y3, y4) ~ 0 + treat", data, family="dirichlet_multinomial")

    @staticmethod
    def make_pymc_model(data):
        columns = ["y1", "y2", "y3", "y4"]
        counts = data[columns].to_numpy()
        treatment = data["treat"].to_numpy(dtype=float)
        slope_scale = 2.5 * (1 / treatment.std())
        dim = "y1_y2_y3_y4_dim"
        response_dims = ("__obs__", dim)
        model = pm.Model(coords=concentration_coords(len(data), columns))

        with model:
            observed = pm.Data("y1_y2_y3_y4_data", counts, dims=response_dims)
            treatment_data = pm.Data("treat_data", treatment, dims="__obs__")
            slope = pm.Normal("treat", np.zeros(4), np.full(4, slope_scale), dims=dim)
            predictor = pt.dot(treatment_data[:, None], slope[None, :])
            shape = (model.dim_lengths["__obs__"], model.dim_lengths[dim])
            concentration = pt.exp(pt.broadcast_to(predictor, shape))
            a = pm.Deterministic("a", concentration, dims=response_dims)
            totals = observed.sum(axis=1)
            pm.DirichletMultinomial(
                "y1_y2_y3_y4", n=totals, a=a, observed=observed, dims=response_dims
            )

        return model


class TestCategoricalEffectsWithSiteIntercepts(ModelComparison):
    data_fixture = "site_counts"

    @pytest.fixture
    def site_counts(self, vector_counts):
        return vector_counts.assign(site=["a", "a", "b", "b", "c", "c"])

    @staticmethod
    def make_bambi_model(data):
        priors = {
            "group": bmb.Prior("Normal", mu=0, sigma=1),
            "1|site": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1)),
        }
        return bmb.Model(
            "counts(c1, c2, c3) ~ 0 + group + (1 | site)",
            data,
            family="dirichlet_multinomial",
            priors=priors,
        )

    @staticmethod
    def make_pymc_model(data):
        columns = ["c1", "c2", "c3"]
        counts = data[columns].to_numpy()
        groups, group_codes = np.unique(data["group"], return_inverse=True)
        sites, site_codes = np.unique(data["site"], return_inverse=True)
        design = np.eye(len(groups))[group_codes]
        dim = "c1_c2_c3_dim"
        response_dims = ("__obs__", dim)
        site_dims = ("site_dim", dim)
        coords = concentration_coords(len(data), columns) | {"group_dim": groups, "site_dim": sites}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("c1_c2_c3_data", counts, dims=response_dims)
            group = pm.Data("group_data", design, dims=("__obs__", "group_dim"))
            site = pm.Data("site__idx", site_codes.astype("int32"), dims="__obs__")
            coefficient_shape = (len(groups), len(columns))
            coefficients = pm.Normal(
                "group",
                np.zeros(coefficient_shape),
                np.ones(coefficient_shape),
                dims=("group_dim", dim),
            )
            sigma = pm.HalfNormal("1|site_sigma", np.ones(len(columns)), dims=dim)
            offsets = pm.Normal("1|site_offset", 0, 1, dims=site_dims)
            intercepts = pm.Deterministic("1|site", offsets * sigma, dims=site_dims)

            group_coefficients = coefficients.reshape((-1, len(columns)))
            predictor = pt.dot(group, group_coefficients) + intercepts[site]
            shape = (model.dim_lengths["__obs__"], model.dim_lengths[dim])
            concentration = pt.exp(pt.broadcast_to(predictor, shape))
            a = pm.Deterministic("a", concentration, dims=response_dims)
            pm.DirichletMultinomial(
                "c1_c2_c3", n=observed.sum(axis=1), a=a, observed=observed, dims=response_dims
            )
        return model


class TestNonlinearSoftplus(ModelComparison):
    data_fixture = "vector_counts"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula(
            "counts(c1, c2, c3, n=n) ~ z + nl(shared + rate * x)",
            "rate ~ 1 + z",
            nlpars=("rate", "shared"),
        )
        priors = {
            "shared": bmb.Prior("Normal", mu=0, sigma=1),
            "rate": {
                "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
                "z": bmb.Prior("Normal", mu=0, sigma=1),
            },
            "a": {
                "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
                "z": bmb.Prior("Normal", mu=0, sigma=1),
            },
        }
        model = bmb.Model(
            formula,
            data,
            family="dirichlet_multinomial",
            priors=priors,
            link="logexpm1",
        )
        return model

    @staticmethod
    def make_pymc_model(data):
        columns = ["c1", "c2", "c3"]
        counts = data[columns].to_numpy()
        n = data["n"].to_numpy()
        x = data["x"].to_numpy()
        z = data["z"].to_numpy()
        z_mean = np.array([z.mean()])
        dim = "c1_c2_c3_dim"
        response_dims = ("__obs__", dim)
        model = pm.Model(coords=concentration_coords(len(data), columns))

        with model:
            observed = pm.Data("c1_c2_c3_data", counts, dims=response_dims)
            totals = pm.Data("n_data", n, dims="__obs__")
            rate_z = pm.Data("rate_z_data", z, dims="__obs__")
            rate_intercept = pm.Normal(
                "rate_Intercept_centered", np.float64(0), np.float64(1), shape=()
            )
            rate_slope = pm.Normal("rate_z", np.float64(0), np.float64(1), shape=())
            pm.Deterministic("rate_Intercept", rate_intercept - pt.sum(z_mean * rate_slope[None]))
            rate_effect = pt.dot(rate_z[:, None] - z_mean, rate_slope[None])
            rate = pm.Deterministic("rate", rate_intercept + rate_effect, dims="__obs__")
            shared = pm.Normal("shared", np.float64(0), np.float64(1), shape=())
            x_data = pm.Data("a__x_data", x, dims="__obs__")
            z_data = pm.Data("z_data", z, dims="__obs__")
            intercept = pm.Normal("Intercept_centered", np.zeros(3), np.ones(3), dims=dim)
            slope = pm.Normal("z", np.zeros(3), np.ones(3), dims=dim)
            pm.Deterministic("Intercept", intercept - pt.dot(z_mean, slope[None, :]), dims=dim)

            shape = (model.dim_lengths["__obs__"], model.dim_lengths[dim])
            nonlinear = shared + rate[:, None] * x_data[:, None]
            common = intercept + pt.dot(z_data[:, None] - z_mean, slope[None, :])
            predictor = common + pt.broadcast_to(nonlinear, shape)
            concentration = pt.softplus(pt.broadcast_to(predictor, shape))
            a = pm.Deterministic("a", concentration, dims=response_dims)
            pm.DirichletMultinomial(
                "c1_c2_c3", n=totals, a=a, observed=observed, dims=response_dims
            )

        return model


class TestCenteredContinuousInteraction(ModelComparison):
    data_fixture = "continuous_counts"

    @pytest.fixture
    def continuous_counts(self, vector_counts):
        return vector_counts.assign(z=[0.2, -0.7, 1.0, 0.4, -0.2, 0.6])

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("counts(c1, c2, c3) ~ x * z", data, family="dirichlet_multinomial")

    @staticmethod
    def make_pymc_model(data):
        columns = ["c1", "c2", "c3"]
        counts = data[columns].to_numpy()
        x = data["x"].to_numpy()
        z = data["z"].to_numpy()
        interaction = x * z
        design = np.column_stack([x, z, interaction])
        means = design.mean(axis=0)
        scales = 2.5 * (1 / design.std(axis=0))
        intercept_scale = (2.5**2 + np.dot(scales**2, means**2)) ** 0.5
        dim = "c1_c2_c3_dim"
        response_dims = ("__obs__", dim)
        model = pm.Model(coords=concentration_coords(len(data), columns))

        with model:
            observed = pm.Data("c1_c2_c3_data", counts, dims=response_dims)
            x_data = pm.Data("x_data", x, dims="__obs__")
            z_data = pm.Data("z_data", z, dims="__obs__")
            interaction_data = pm.Data("x:z_data", interaction, dims="__obs__")
            x_slope = pm.Normal("x", np.zeros(3), np.full(3, scales[0]), dims=dim)
            z_slope = pm.Normal("z", np.zeros(3), np.full(3, scales[1]), dims=dim)
            interaction_slope = pm.Normal("x:z", np.zeros(3), np.full(3, scales[2]), dims=dim)
            intercept = pm.Normal(
                "Intercept_centered", np.zeros(3), np.full(3, intercept_scale), dims=dim
            )
            coefficients = pt.stack([x_slope, z_slope, interaction_slope], axis=0)
            pm.Deterministic("Intercept", intercept - pt.dot(means, coefficients), dims=dim)

            design_data = pt.concatenate(
                [x_data[:, None], z_data[:, None], interaction_data[:, None]], axis=1
            )
            predictor = intercept + pt.dot(design_data - means, coefficients)
            shape = (model.dim_lengths["__obs__"], model.dim_lengths[dim])
            concentration = pt.exp(pt.broadcast_to(predictor, shape))
            a = pm.Deterministic("a", concentration, dims=response_dims)
            totals = observed.sum(axis=1)
            pm.DirichletMultinomial(
                "c1_c2_c3", n=totals, a=a, observed=observed, dims=response_dims
            )

        return model


class TestQuadraticOffset(ModelComparison):
    data_fixture = "incomplete_counts"

    @staticmethod
    def make_bambi_model(data):
        model = bmb.Model(
            "counts(c1, c2, c3, n=n) ~ 0 + I(x**2) + offset(z)",
            data,
            family="dirichlet_multinomial",
            dropna=True,
        )
        model.set_alias({"c1_c2_c3": "counts_obs", "a": "concentration", "I(x ** 2)": "curve"})
        return model

    @staticmethod
    def make_pymc_model(data):
        complete = data.dropna(subset=["x"])
        columns = ["c1", "c2", "c3"]
        counts = complete[columns].to_numpy()
        n = complete["n"].to_numpy()
        x_squared = complete["x"].to_numpy() ** 2
        offset_value = complete["z"].to_numpy()
        slope_scale = 2.5 * (1 / x_squared.std())
        dim = "c1_c2_c3_dim"
        response_dims = ("__obs__", dim)
        model = pm.Model(coords=concentration_coords(len(complete), columns))

        with model:
            observed = pm.Data("counts_obs_data", counts, dims=response_dims)
            totals = pm.Data("n_data", n, dims="__obs__")
            x_data = pm.Data("curve_data", x_squared, dims="__obs__")
            offset = pm.Data("offset(z)_data", offset_value, dims="__obs__")
            slope = pm.Normal("curve", np.zeros(3), np.full(3, slope_scale), dims=dim)
            curve = pt.dot(x_data[:, None], slope[None, :])
            predictor = curve + offset[:, None]
            shape = (model.dim_lengths["__obs__"], model.dim_lengths[dim])
            a = pm.Deterministic(
                "concentration", pt.exp(pt.broadcast_to(predictor, shape)), dims=response_dims
            )
            pm.DirichletMultinomial(
                "counts_obs", n=totals, a=a, observed=observed, dims=response_dims
            )

        return model


class TestBoundedLink(ModelComparison):
    data_fixture = "vector_counts"

    @staticmethod
    def make_bambi_model(data):
        link = bmb.Link("bounded_concentration", inverse_link=lambda eta: 0.5 + 2 * pt.sigmoid(eta))
        return bmb.Model(
            "counts(c1, c2, c3) ~ 0 + x", data, family="dirichlet_multinomial", link={"a": link}
        )

    @staticmethod
    def make_pymc_model(data):
        columns = ["c1", "c2", "c3"]
        counts = data[columns].to_numpy()
        x = data["x"].to_numpy()
        slope_scale = 2.5 * (1 / x.std())
        dim = "c1_c2_c3_dim"
        response_dims = ("__obs__", dim)
        model = pm.Model(coords=concentration_coords(len(data), columns))

        with model:
            observed = pm.Data("c1_c2_c3_data", counts, dims=response_dims)
            x_data = pm.Data("x_data", x, dims="__obs__")
            slope = pm.Normal("x", np.zeros(3), np.full(3, slope_scale), dims=dim)
            predictor = pt.dot(x_data[:, None], slope[None, :])
            shape = (model.dim_lengths["__obs__"], model.dim_lengths[dim])
            predictor = pt.broadcast_to(predictor, shape)
            concentration = 0.5 + 2 * pt.sigmoid(predictor)
            a = pm.Deterministic("a", concentration, dims=response_dims)
            totals = observed.sum(axis=1)
            pm.DirichletMultinomial(
                "c1_c2_c3", n=totals, a=a, observed=observed, dims=response_dims
            )

        return model

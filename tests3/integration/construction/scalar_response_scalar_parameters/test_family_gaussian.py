import numpy as np
import pandas as pd
import pymc as pm
import pytest
import pytensor.sparse as ps
import pytensor.tensor as pt

from formulae.transforms import BSpline, Polynomial, Scale
from scipy.sparse import csr_matrix

import bambi as bmb

from tests3.integration.construction.helpers import ModelComparison

from bambi.transformations import CCSpline, CRSpline, HSGP, TPSpline, censored


def gaussian_prior_scales(y, *columns):
    response_scale = 2.5 * y.std()
    slope_scales = np.array([response_scale * (1 / column.std()) for column in columns])
    means = np.column_stack(columns).mean(axis=0)
    column_means = np.array([column.mean() for column in columns])
    intercept_scale = (response_scale**2 + np.dot(slope_scales**2, column_means**2)) ** 0.5
    return means, intercept_scale, slope_scales


def group_codes(values):
    levels, codes = np.unique(values, return_inverse=True)
    return levels.astype(str), codes.astype("int32")


class TestInterceptOnly(ModelComparison):
    # Only intercept model
    data_fixture = "body_fat"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("siri ~ 1", data, family="gaussian")

    @staticmethod
    def make_pymc_model(data):
        y = data["siri"].to_numpy()
        response_mean = y.mean()
        response_scale = y.std()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)
        n_obs = model.dim_lengths["__obs__"]

        with model:
            intercept = pm.Normal("Intercept", response_mean, 2.5 * response_scale, shape=())
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())
            mu_value = pt.broadcast_to(intercept[None], (n_obs,))
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            observed = pm.Data("siri_data", y, dims="__obs__")
            pm.Normal("siri", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestZeroMean(ModelComparison):
    # Zero mean via no intercept and no predictors in the model
    data_fixture = "data_n100"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("y1 ~ 0", data, family="gaussian")

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        response_scale = y.std()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)
        n_obs = model.dim_lengths["__obs__"]

        with model:
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())
            mu_value = pt.zeros((n_obs,), dtype="int8")
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            observed = pm.Data("y1_data", y, dims="__obs__")
            pm.Normal("y1", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestTransformedPredictorWithFixedScale(ModelComparison):
    # Response model parameter set to a constant value
    # Transform predictor with I()
    data_fixture = "free_fall_data"

    @pytest.fixture
    def free_fall_data(self, data_n100):
        t = np.linspace(0, 2, len(data_n100))
        displacement = 0.5 * (-9.81) * t**2 + 0.3 * data_n100["y1"]
        return pd.DataFrame({"t": t, "displacement": displacement})

    @staticmethod
    def make_bambi_model(data):
        priors = {"sigma": 0.3}
        model = bmb.Model("displacement ~ 0 + I(t**2)", data, family="gaussian", priors=priors)
        return model

    @staticmethod
    def make_pymc_model(data):
        y = data["displacement"].to_numpy()
        time_squared = data["t"].to_numpy() ** 2
        slope_scale = 2.5 * y.std() * (1 / time_squared.std())

        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)
        with model:
            sigma = pm.Data("sigma", 0.3)
            predictor = pm.Data("I(t ** 2)_data", time_squared, dims="__obs__")
            slope = pm.Normal("I(t ** 2)", np.float64(0), slope_scale, shape=())
            mu_value = predictor * slope
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            observed = pm.Data("displacement_data", y, dims="__obs__")
            pm.Normal("displacement", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestCenteredPredictors(ModelComparison):
    # Additive numeric effects
    data_fixture = "mtcars"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("mpg ~ hp + wt + drat", data, family="gaussian")

    @staticmethod
    def make_pymc_model(data):
        y = data["mpg"].to_numpy()
        response_mean = y.mean()
        response_scale = y.std()
        hp, wt, drat = data[["hp", "wt", "drat"]].to_numpy(dtype=float).T
        means, intercept_scale, scales = gaussian_prior_scales(y, hp, wt, drat)
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            hp_data = pm.Data("hp_data", hp, dims="__obs__")
            wt_data = pm.Data("wt_data", wt, dims="__obs__")
            drat_data = pm.Data("drat_data", drat, dims="__obs__")
            observed = pm.Data("mpg_data", y, dims="__obs__")

            beta_hp = pm.Normal("hp", np.float64(0), scales[0], shape=())
            beta_wt = pm.Normal("wt", np.float64(0), scales[1], shape=())
            beta_drat = pm.Normal("drat", np.float64(0), scales[2], shape=())

            design = pt.stack([hp_data, wt_data, drat_data], axis=1)
            coefficients = pt.concatenate([beta_hp[None], beta_wt[None], beta_drat[None]])

            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * coefficients)
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            centered_design = design - means
            common_effect = intercept + pt.dot(centered_design, coefficients)
            mu = pm.Deterministic("mu", common_effect, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("mpg", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestCategoricalPredictorWithIntercept(ModelComparison):
    # Categorical predictor, with intercept
    data_fixture = "data_n100"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("y1 ~ 1 + cat2", data, family="gaussian")

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        response_mean = y.mean()
        response_scale = y.std()
        cat2 = (data["cat2"] == "b").to_numpy(dtype=float)
        means, intercept_scale, scales = gaussian_prior_scales(y, cat2)
        coords = {"__obs__": range(len(y)), "cat2_dim_reduced": ["b"]}
        model = pm.Model(coords=coords)

        with model:
            contrast_data = pm.Data(
                "cat2_data", cat2[:, np.newaxis], dims=("__obs__", "cat2_dim_reduced")
            )
            observed = pm.Data("y1_data", y, dims="__obs__")

            difference = pm.Normal("cat2", np.zeros(1), scales, dims="cat2_dim_reduced")
            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * difference)
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            centered_contrast_data = contrast_data - means
            common_effect = intercept + pt.dot(centered_contrast_data, difference)
            mu = pm.Deterministic("mu", common_effect, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())
            pm.Normal("y1", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestNumericInteraction(ModelComparison):
    # Full numeric interaction
    data_fixture = "body_fat"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("siri ~ age * abdomen", data, family="gaussian")

    @staticmethod
    def make_pymc_model(data):
        y = data["siri"].to_numpy()
        response_mean = y.mean()
        response_scale = y.std()
        age = data["age"].to_numpy(dtype=float)
        abdomen = data["abdomen"].to_numpy()
        interaction = age * abdomen
        means, intercept_scale, scales = gaussian_prior_scales(y, age, abdomen, interaction)
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            age_data = pm.Data("age_data", age, dims="__obs__")
            abdomen_data = pm.Data("abdomen_data", abdomen, dims="__obs__")
            interaction_data = pm.Data("age:abdomen_data", interaction, dims="__obs__")
            observed = pm.Data("siri_data", y, dims="__obs__")

            beta_age = pm.Normal("age", np.float64(0), scales[0], shape=())
            beta_abdomen = pm.Normal("abdomen", np.float64(0), scales[1], shape=())
            beta_interaction = pm.Normal("age:abdomen", np.float64(0), scales[2], shape=())
            design = pt.stack([age_data, abdomen_data, interaction_data], axis=1)
            coefficients = pt.concatenate(
                [beta_age[None], beta_abdomen[None], beta_interaction[None]]
            )
            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * coefficients)
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            centered_design = design - means
            common_effect = intercept + pt.dot(centered_design, coefficients)
            mu = pm.Deterministic("mu", common_effect, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("siri", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestNumCatInteraction(ModelComparison):
    # Full interaction between numeric and categorical
    # Explicit Treatment encoding with reference value
    data_fixture = "mtcars"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("mpg ~ hp * T(am, ref=0)", data, family="gaussian", categorical="am")

    @staticmethod
    def make_pymc_model(data):
        y = data["mpg"].to_numpy()
        response_mean = y.mean()
        response_scale = y.std()
        hp = data["hp"].to_numpy(dtype=float)
        manual = (data["am"] == 1).to_numpy(dtype=float)
        interaction = hp * manual
        means, intercept_scale, scales = gaussian_prior_scales(y, hp, manual, interaction)
        dim = "T(am, ref=0)_dim_reduced"
        coords = {"__obs__": range(len(y)), dim: ["1"]}
        model = pm.Model(coords=coords)

        with model:
            hp_data = pm.Data("hp_data", hp, dims="__obs__")
            manual_data = pm.Data("T(am, ref=0)_data", manual[:, None], dims=("__obs__", dim))
            interaction_data = pm.Data(
                "hp:T(am, ref=0)_data", interaction[:, None], dims=("__obs__", dim)
            )
            observed = pm.Data("mpg_data", y, dims="__obs__")

            beta_hp = pm.Normal("hp", np.float64(0), scales[0], shape=())
            beta_manual = pm.Normal("T(am, ref=0)", np.zeros(1), scales[1:2], dims=dim)
            beta_interaction = pm.Normal("hp:T(am, ref=0)", np.zeros(1), scales[2:3], dims=dim)

            design = pt.concatenate([hp_data[:, None], manual_data, interaction_data], axis=1)
            coefficients = pt.concatenate([beta_hp[None], beta_manual, beta_interaction])

            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * coefficients)
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            centered_design = design - means
            common_effect = intercept + pt.dot(centered_design, coefficients)
            mu = pm.Deterministic("mu", common_effect, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("mpg", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestFactorialSumContrasts(ModelComparison):
    # Zero-sum contrasts for factors
    # Interaction between factors
    data_fixture = "shooter"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("rate ~ S(race) * S(object)", data, family="gaussian", dropna=True)

    @staticmethod
    def make_pymc_model(data):
        complete = data.dropna(subset=["rate"])
        y = complete["rate"].to_numpy()
        response_mean = y.mean()
        response_scale = y.std()
        race = np.where(complete["race"] == "black", 1.0, -1.0)
        obj = np.where(complete["object"] == "gun", 1.0, -1.0)
        interaction = race * obj
        means, intercept_scale, scales = gaussian_prior_scales(y, race, obj, interaction)
        race_dim = "S(race)_dim_reduced"
        object_dim = "S(object)_dim_reduced"
        interaction_dims = (race_dim, object_dim)
        coords = {"__obs__": range(len(y)), race_dim: ["black"], object_dim: ["gun"]}
        model = pm.Model(coords=coords)

        with model:
            race_data = pm.Data("S(race)_data", race[:, None], dims=("__obs__", race_dim))
            object_data = pm.Data("S(object)_data", obj[:, None], dims=("__obs__", object_dim))
            interaction_data = pm.Data(
                "S(race):S(object)_data",
                interaction[:, None, None],
                dims=("__obs__", *interaction_dims),
            )
            observed = pm.Data("rate_data", y, dims="__obs__")

            beta_race = pm.Normal("S(race)", np.zeros(1), scales[:1], dims=race_dim)
            beta_object = pm.Normal("S(object)", np.zeros(1), scales[1:2], dims=object_dim)
            beta_interaction = pm.Normal(
                "S(race):S(object)",
                np.zeros((1, 1)),
                scales[2:].reshape(1, 1),
                dims=interaction_dims,
            )

            design = pt.concatenate(
                [
                    race_data.reshape((race_data.shape[0], -1)),
                    object_data.reshape((object_data.shape[0], -1)),
                    interaction_data.reshape((interaction_data.shape[0], -1)),
                ],
                axis=1,
            )
            coefficients = pt.concatenate(
                [beta_race.reshape((-1,)), beta_object.reshape((-1,)), beta_interaction.flatten()]
            )

            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * coefficients)
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            centered_design = design - means
            common_effect = intercept + pt.dot(centered_design, coefficients)
            mu = pm.Deterministic("mu", common_effect, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("rate", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestFactorialCellMeans(ModelComparison):
    # No intercept
    # Interaction between factors (aka cell means encoding)
    data_fixture = "shooter"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("rate ~ 0 + race:object", data, family="gaussian", dropna=True)

    @staticmethod
    def make_pymc_model(data):
        complete = data.dropna(subset=["rate"])
        y = complete["rate"].to_numpy()
        response_scale = y.std()
        races = ["black", "white"]
        objects = ["gun", "nogun"]
        race_indicators = complete["race"].to_numpy()[:, None] == races
        object_indicators = complete["object"].to_numpy()[:, None] == objects
        cells = (race_indicators[:, :, None] & object_indicators[:, None, :]).astype(float)
        cell_scales = np.array(
            [2.5 * response_scale * (1 / column.std()) for column in cells.reshape((-1, 4)).T]
        ).reshape(2, 2)
        cell_dims = ("race_dim", "object_dim")
        coords = {"__obs__": range(len(y)), "race_dim": races, "object_dim": objects}
        model = pm.Model(coords=coords)

        with model:
            design = pm.Data("race:object_data", cells, dims=("__obs__", *cell_dims))
            observed = pm.Data("rate_data", y, dims="__obs__")

            cell_means = pm.Normal("race:object", np.zeros((2, 2)), cell_scales, dims=cell_dims)

            design_matrix = design.reshape((design.shape[0], -1))
            cell_means_vector = cell_means.flatten()
            design_matrix_contribution = pt.dot(design_matrix, cell_means_vector)
            mu = pm.Deterministic("mu", design_matrix_contribution, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("rate", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestOrthogonalPolynomial(ModelComparison):
    # Orthogonal polynomial
    data_fixture = "mtcars"

    @staticmethod
    def make_bambi_model(data):
        priors = {"poly(hp, 2)": bmb.Prior("Normal", mu=np.zeros(2), sigma=np.array([10.0, 5.0]))}
        return bmb.Model("mpg ~ poly(hp, 2)", data, family="gaussian", priors=priors)

    @staticmethod
    def make_pymc_model(data):
        y = data["mpg"].to_numpy()
        response_mean = y.mean()
        response_scale = y.std()
        basis = Polynomial()(data["hp"], degree=2)
        means = basis.mean(axis=0)
        dim = "poly(hp, 2)_dim"
        coords = {"__obs__": range(len(y)), dim: [0, 1]}
        model = pm.Model(coords=coords)

        with model:
            design = pm.Data("poly(hp, 2)_data", basis, dims=("__obs__", dim))
            observed = pm.Data("mpg_data", y, dims="__obs__")

            coefficients = pm.Normal("poly(hp, 2)", np.zeros(2), np.array([10.0, 5.0]), dims=dim)
            intercept = pm.Normal(
                "Intercept_centered", response_mean, 2.5 * response_scale, shape=()
            )
            intercept_adjustment = pt.sum(means * coefficients)
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            centered_value = design.reshape((design.shape[0], -1)) - means
            common_effect = intercept + pt.dot(centered_value, coefficients)
            mu = pm.Deterministic("mu", common_effect, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("mpg", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestCustomPredictorFunction(ModelComparison):
    # Custom function in model formula
    data_fixture = "bmi"

    @staticmethod
    def make_bambi_model(data):
        def hinge(age):
            return np.maximum(age - 12, 0)

        return bmb.Model(
            "bmi ~ age + hinge(age)", data, family="gaussian", extra_namespace={"hinge": hinge}
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["bmi"].to_numpy()
        response_mean = y.mean()
        response_scale = y.std()
        age = data["age"].to_numpy()
        years_above_12 = np.clip(age - 12, 0, None)
        means, intercept_scale, scales = gaussian_prior_scales(y, age, years_above_12)
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            age_data = pm.Data("age_data", age, dims="__obs__")
            hinge_data = pm.Data("hinge(age)_data", years_above_12, dims="__obs__")
            observed = pm.Data("bmi_data", y, dims="__obs__")

            beta_age = pm.Normal("age", np.float64(0), scales[0], shape=())
            beta_hinge = pm.Normal("hinge(age)", np.float64(0), scales[1], shape=())

            design = pt.stack([age_data, hinge_data], axis=1)
            coefficients = pt.concatenate([beta_age[None], beta_hinge[None]])

            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * coefficients)
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            centered_design = design - means
            common_effect = intercept + pt.dot(centered_design, coefficients)
            mu = pm.Deterministic("mu", common_effect, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("bmi", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestCenteredGroupIntercepts(ModelComparison):
    # Varying slopes model
    # Centered parametrization of varying slopes
    data_fixture = "data_crossed"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("Y ~ 1 + (1 | site)", data, family="gaussian", noncentered=False)

    @staticmethod
    def make_pymc_model(data):
        y = data["Y"].to_numpy()
        response_mean, response_scale = y.mean(), y.std()
        intercept_scale = 2.5 * response_scale
        sites, site_codes = group_codes(data["site"])
        coords = {"__obs__": range(len(y)), "site_dim": sites}
        model = pm.Model(coords=coords)

        with model:
            site = pm.Data("site__idx", site_codes, dims="__obs__")
            observed = pm.Data("Y_data", y, dims="__obs__")

            intercept = pm.Normal("Intercept", response_mean, intercept_scale, shape=())
            site_scale = pm.HalfNormal("1|site_sigma", intercept_scale, shape=())
            site_intercepts = pm.Normal("1|site", np.zeros(len(sites)), site_scale, dims="site_dim")

            mu_value = intercept + site_intercepts[site]
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("Y", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestCommonAndGroupSpecificSlopes(ModelComparison):
    # Varying intercepts
    # Varying slopes
    # Centered parametrization
    # Common and group-specific
    data_fixture = "sleepstudy"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model(
            "Reaction ~ Days + (Days | Subject)", data, family="gaussian", categorical="Subject"
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["Reaction"].to_numpy()
        response_mean, response_scale = y.mean(), y.std()
        days = data["Days"].to_numpy(dtype=float)
        means, intercept_scale, (slope_scale,) = gaussian_prior_scales(y, days)
        subjects, subject_codes = group_codes(data["Subject"])
        coords = {"__obs__": range(len(y)), "Subject_dim": subjects}
        model = pm.Model(coords=coords)

        with model:
            days_data = pm.Data("Days_data", days, dims="__obs__")
            subject = pm.Data("Subject__idx", subject_codes, dims="__obs__")
            observed = pm.Data("Reaction_data", y, dims="__obs__")

            slope = pm.Normal("Days", np.float64(0), slope_scale, shape=())
            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * slope[None])
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            subject_intercept_scale = pm.HalfNormal("1|Subject_sigma", intercept_scale, shape=())
            subject_slope_scale = pm.HalfNormal("Days|Subject_sigma", slope_scale, shape=())
            subject_intercepts_offset = pm.Normal(
                "1|Subject_offset", mu=0, sigma=1, dims="Subject_dim"
            )
            subject_slopes_offset = pm.Normal(
                "Days|Subject_offset", mu=0, sigma=1, dims="Subject_dim"
            )

            subject_intercepts_value = subject_intercepts_offset * subject_intercept_scale
            subject_intercepts = pm.Deterministic(
                "1|Subject", subject_intercepts_value, dims="Subject_dim"
            )
            subject_slopes_value = subject_slopes_offset * subject_slope_scale
            subject_slopes = pm.Deterministic(
                "Days|Subject", subject_slopes_value, dims="Subject_dim"
            )
            group_effect = subject_intercepts[subject] + subject_slopes[subject] * days_data

            centered_days_data = days_data[:, None] - means
            common_effect = intercept + pt.dot(centered_days_data, slope[None])
            mu_value = common_effect + group_effect
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("Reaction", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestGroupSlopesWithoutIntercept(ModelComparison):
    # Varying slopes
    # No intercept (fixed to 0)
    data_fixture = "reaction_changes"

    @pytest.fixture
    def reaction_changes(self, sleepstudy):
        baseline = sleepstudy.loc[sleepstudy["Days"] == 0].set_index("Subject")["Reaction"]
        followup = sleepstudy.loc[sleepstudy["Days"] > 0]
        return followup.assign(change=followup["Reaction"] - followup["Subject"].map(baseline))

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model(
            "change ~ 0 + Days + (0 + Days | Subject)",
            data,
            family="gaussian",
            categorical="Subject",
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["change"].to_numpy()
        response_scale = y.std()
        days = data["Days"].to_numpy(dtype=float)
        slope_scale = 2.5 * response_scale * (1 / days.std())
        subjects, subject_codes = group_codes(data["Subject"])
        coords = {"__obs__": range(len(y)), "Subject_dim": subjects}
        model = pm.Model(coords=coords)

        with model:
            days_data = pm.Data("Days_data", days, dims="__obs__")
            subject = pm.Data("Subject__idx", subject_codes, dims="__obs__")
            observed = pm.Data("change_data", y, dims="__obs__")

            slope = pm.Normal("Days", np.float64(0), slope_scale, shape=())

            subject_slope_scale = pm.HalfNormal("Days|Subject_sigma", slope_scale, shape=())
            subject_slopes_offset = pm.Normal(
                "Days|Subject_offset", mu=0, sigma=1, dims="Subject_dim"
            )

            subject_slopes_value = subject_slopes_offset * subject_slope_scale
            subject_slopes = pm.Deterministic(
                "Days|Subject", subject_slopes_value, dims="Subject_dim"
            )
            mu_value = days_data * slope + subject_slopes[subject] * days_data
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("change", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestFullCategoricalGroupEffects(ModelComparison):
    # Interaction between factors, partially pooled
    data_fixture = "rrr_long"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model(
            "value ~ 0 + condition + (0 + condition | study)",
            data,
            family="gaussian",
            categorical=["condition", "study"],
            dropna=True,
        )

    @staticmethod
    def make_pymc_model(data):
        complete = data.dropna(subset=["value"])
        y = complete["value"].to_numpy()
        response_scale = y.std()
        conditions = np.array([0.0, 1.0])
        indicators = (complete["condition"].to_numpy()[:, None] == conditions).astype(float)
        scales = np.array([2.5 * response_scale * (1 / x.std()) for x in indicators.T])
        studies, study_codes = group_codes(complete["study"])
        coords = {
            "__obs__": range(len(y)),
            "condition_dim": conditions.astype(str),
            "study_dim": studies,
        }
        model = pm.Model(coords=coords)

        with model:
            design = pm.Data("condition_data", indicators, dims=("__obs__", "condition_dim"))
            study = pm.Data("study__idx", study_codes, dims="__obs__")
            observed = pm.Data("value_data", y, dims="__obs__")

            condition_means = pm.Normal("condition", np.zeros(2), scales, dims="condition_dim")

            study_scale = pm.HalfNormal("condition|study_sigma", scales, dims="condition_dim")
            study_means_offset = pm.Normal(
                "condition|study_offset", mu=0, sigma=1, dims=("study_dim", "condition_dim")
            )

            study_means_value = study_means_offset * study_scale
            study_means = pm.Deterministic(
                "condition|study", study_means_value, dims=("study_dim", "condition_dim")
            )
            design_matrix = design.reshape((design.shape[0], -1))
            common_effect = pt.dot(design_matrix, condition_means)
            group_effect = (study_means[study] * design).sum(axis=1)
            mu_value = common_effect + group_effect
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("value", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestTreatmentCodedGroupEffects(ModelComparison):
    # Interaction between categoricals, partial pooled, reference encoding
    data_fixture = "rrr_long"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model(
            "value ~ condition + (1 + condition | study)",
            data,
            family="gaussian",
            categorical=["condition", "study"],
            dropna=True,
        )

    @staticmethod
    def make_pymc_model(data):
        complete = data.dropna(subset=["value"])
        y = complete["value"].to_numpy()
        response_mean, response_scale = y.mean(), y.std()
        contrast = (complete["condition"] == 1).to_numpy(dtype=float)
        means, intercept_scale, scales = gaussian_prior_scales(y, contrast)
        studies, study_codes = group_codes(complete["study"])
        dim = "condition_dim_reduced"
        coords = {"__obs__": range(len(y)), dim: ["1.0"], "study_dim": studies}
        model = pm.Model(coords=coords)

        with model:
            contrast_data = pm.Data("condition_data", contrast[:, None], dims=("__obs__", dim))
            study = pm.Data("study__idx", study_codes, dims="__obs__")
            observed = pm.Data("value_data", y, dims="__obs__")

            difference = pm.Normal("condition", np.zeros(1), scales, dims=dim)
            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * difference)
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            study_intercept_scale = pm.HalfNormal("1|study_sigma", intercept_scale, shape=())
            study_contrast_scale = pm.HalfNormal("condition|study_sigma", scales, dims=dim)
            study_intercepts_offset = pm.Normal("1|study_offset", mu=0, sigma=1, dims="study_dim")
            study_contrasts_offset = pm.Normal(
                "condition|study_offset", mu=0, sigma=1, dims=("study_dim", dim)
            )

            study_intercepts_value = study_intercepts_offset * study_intercept_scale
            study_intercepts = pm.Deterministic("1|study", study_intercepts_value, dims="study_dim")
            study_contrasts_value = study_contrasts_offset * study_contrast_scale
            study_contrasts = pm.Deterministic(
                "condition|study", study_contrasts_value, dims=("study_dim", dim)
            )
            group_effect = study_intercepts[study] + (study_contrasts[study] * contrast_data).sum(
                axis=1
            )

            centered_contrast_data = contrast_data - means
            common_effect = intercept + pt.dot(centered_contrast_data, difference)
            mu_value = common_effect + group_effect
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("value", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestCrossedGroupEffectsWithSumContrasts(ModelComparison):
    # Zerosum contrasts and their interactions together with group-specific effects
    data_fixture = "shooter"

    @staticmethod
    def make_bambi_model(data):
        formula = (
            "rate ~ S(race) * S(object) + (S(race) * S(object) | subject) + (S(object) | target)"
        )
        return bmb.Model(formula, data, family="gaussian", dropna=True)

    @staticmethod
    def make_pymc_model(data):
        complete = data.dropna(subset=["rate"])
        y = complete["rate"].to_numpy()
        response_mean, response_scale = y.mean(), y.std()
        race = np.where(complete["race"] == "black", 1.0, -1.0)
        obj = np.where(complete["object"] == "gun", 1.0, -1.0)
        interaction = race * obj
        means, intercept_scale, scales = gaussian_prior_scales(y, race, obj, interaction)
        subjects, subject_codes = group_codes(complete["subject"])
        targets, target_codes = group_codes(complete["target"])
        race_dim = "S(race)_dim_reduced"
        object_dim = "S(object)_dim_reduced"
        interaction_dims = (race_dim, object_dim)
        coords = {
            "__obs__": range(len(y)),
            race_dim: ["black"],
            object_dim: ["gun"],
            "subject_dim": subjects,
            "target_dim": targets,
        }
        model = pm.Model(coords=coords)

        with model:
            race_data = pm.Data("S(race)_data", race[:, None], dims=("__obs__", race_dim))
            object_data = pm.Data("S(object)_data", obj[:, None], dims=("__obs__", object_dim))
            interaction_data = pm.Data(
                "S(race):S(object)_data",
                interaction[:, None, None],
                dims=("__obs__", *interaction_dims),
            )
            subject = pm.Data("subject__idx", subject_codes, dims="__obs__")
            target = pm.Data("target__idx", target_codes, dims="__obs__")
            observed = pm.Data("rate_data", y, dims="__obs__")

            beta_race = pm.Normal("S(race)", np.zeros(1), scales[:1], dims=race_dim)
            beta_object = pm.Normal("S(object)", np.zeros(1), scales[1:2], dims=object_dim)
            beta_interaction = pm.Normal(
                "S(race):S(object)",
                np.zeros((1, 1)),
                scales[2:].reshape(1, 1),
                dims=interaction_dims,
            )

            design = pt.concatenate(
                [
                    race_data.reshape((race_data.shape[0], -1)),
                    object_data.reshape((object_data.shape[0], -1)),
                    interaction_data.reshape((interaction_data.shape[0], -1)),
                ],
                axis=1,
            )
            coefficients = pt.concatenate([beta_race, beta_object, beta_interaction.flatten()])

            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * coefficients)
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            subject_intercept_scale = pm.HalfNormal("1|subject_sigma", intercept_scale, shape=())
            subject_intercept_offset = pm.Normal(
                "1|subject_offset", mu=0, sigma=1, dims="subject_dim"
            )
            subject_race_scale = pm.HalfNormal("S(race)|subject_sigma", scales[:1], dims=race_dim)
            subject_race_offset = pm.Normal(
                "S(race)|subject_offset", mu=0, sigma=1, dims=("subject_dim", race_dim)
            )
            subject_object_scale = pm.HalfNormal(
                "S(object)|subject_sigma", scales[1:2], dims=object_dim
            )
            subject_object_offset = pm.Normal(
                "S(object)|subject_offset", mu=0, sigma=1, dims=("subject_dim", object_dim)
            )
            subject_interaction_scale = pm.HalfNormal(
                "S(race):S(object)|subject_sigma", scales[2:].reshape(1, 1), dims=interaction_dims
            )
            subject_interaction_offset = pm.Normal(
                "S(race):S(object)|subject_offset",
                mu=0,
                sigma=1,
                dims=("subject_dim", *interaction_dims),
            )
            target_intercept_scale = pm.HalfNormal("1|target_sigma", intercept_scale, shape=())
            target_intercept_offset = pm.Normal("1|target_offset", mu=0, sigma=1, dims="target_dim")
            target_object_scale = pm.HalfNormal(
                "S(object)|target_sigma", scales[1:2], dims=object_dim
            )
            target_object_offset = pm.Normal(
                "S(object)|target_offset", mu=0, sigma=1, dims=("target_dim", object_dim)
            )

            subject_intercept_value = subject_intercept_offset * subject_intercept_scale
            subject_intercept = pm.Deterministic(
                "1|subject", subject_intercept_value, dims="subject_dim"
            )
            subject_race_value = subject_race_offset * subject_race_scale
            subject_race = pm.Deterministic(
                "S(race)|subject", subject_race_value, dims=("subject_dim", race_dim)
            )
            subject_object_value = subject_object_offset * subject_object_scale
            subject_object = pm.Deterministic(
                "S(object)|subject", subject_object_value, dims=("subject_dim", object_dim)
            )
            subject_interaction_value = subject_interaction_offset * subject_interaction_scale
            subject_interaction = pm.Deterministic(
                "S(race):S(object)|subject",
                subject_interaction_value,
                dims=("subject_dim", *interaction_dims),
            )
            target_intercept_value = target_intercept_offset * target_intercept_scale
            target_intercept = pm.Deterministic(
                "1|target", target_intercept_value, dims="target_dim"
            )
            target_object_value = target_object_offset * target_object_scale
            target_object = pm.Deterministic(
                "S(object)|target", target_object_value, dims=("target_dim", object_dim)
            )
            group_effect = (
                subject_intercept[subject]
                + (subject_race[subject] * race_data).sum(axis=1)
                + (subject_object[subject] * object_data).sum(axis=1)
                + (subject_interaction[subject] * interaction_data).sum(axis=(1, 2))
                + target_intercept[target]
                + (target_object[target] * object_data).sum(axis=1)
            )

            centered_design = design - means
            common_effect = intercept + pt.dot(centered_design, coefficients)
            mu_value = common_effect + group_effect
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("rate", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestNestedGroupIntercepts(ModelComparison):
    # Varying intercepts for nested factors
    data_fixture = "data_crossed"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("Y ~ continuous + (1 | site) + (1 | site:item)", data, family="gaussian")

    @staticmethod
    def make_pymc_model(data):
        y = data["Y"].to_numpy()
        response_mean, response_scale = y.mean(), y.std()
        continuous = data["continuous"].to_numpy()
        means, intercept_scale, (slope_scale,) = gaussian_prior_scales(y, continuous)
        sites, site_codes = group_codes(data["site"])
        items, item_codes = group_codes(data["item"])
        # The last factor varies fastest in the site-by-item coefficient array.
        site_item_codes = site_codes * len(items) + item_codes
        coords = {"__obs__": range(len(y)), "site_dim": sites, "item_dim": items}
        model = pm.Model(coords=coords)

        with model:
            predictor = pm.Data("continuous_data", continuous, dims="__obs__")
            site = pm.Data("site__idx", site_codes, dims="__obs__")
            site_item = pm.Data("site:item__idx", site_item_codes, dims="__obs__")
            observed = pm.Data("Y_data", y, dims="__obs__")

            slope = pm.Normal("continuous", np.float64(0), slope_scale, shape=())
            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * slope[None])
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            site_scale = pm.HalfNormal("1|site_sigma", intercept_scale, shape=())
            site_item_scale = pm.HalfNormal("1|site:item_sigma", intercept_scale, shape=())
            site_intercepts_offset = pm.Normal("1|site_offset", mu=0, sigma=1, dims="site_dim")
            item_intercepts_offset = pm.Normal(
                "1|site:item_offset", mu=0, sigma=1, dims=("site_dim", "item_dim")
            )

            site_intercepts_value = site_intercepts_offset * site_scale
            site_intercepts = pm.Deterministic("1|site", site_intercepts_value, dims="site_dim")
            item_intercepts_value = item_intercepts_offset * site_item_scale
            item_intercepts = pm.Deterministic(
                "1|site:item", item_intercepts_value, dims=("site_dim", "item_dim")
            )
            group_effect = site_intercepts[site] + item_intercepts.flatten()[site_item]

            centered_predictor = predictor[:, None] - means
            common_effect = intercept + pt.dot(centered_predictor, slope[None])
            mu_value = common_effect + group_effect
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("Y", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestInteractionGroupSpecific(ModelComparison):
    # Numeric interaction as group-specific effect
    data_fixture = "mtcars"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("mpg ~ hp * wt + (0 + hp:wt | am)", data, family="gaussian")

    @staticmethod
    def make_pymc_model(data):
        y = data["mpg"].to_numpy()
        response_mean, response_scale = y.mean(), y.std()
        hp, wt = data[["hp", "wt"]].to_numpy(dtype=float).T
        interaction = hp * wt
        means, intercept_scale, scales = gaussian_prior_scales(y, hp, wt, interaction)
        transmissions, transmission_codes = group_codes(data["am"])
        coords = {"__obs__": range(len(y)), "am_dim": transmissions}
        model = pm.Model(coords=coords)

        with model:
            hp_data = pm.Data("hp_data", hp, dims="__obs__")
            wt_data = pm.Data("wt_data", wt, dims="__obs__")
            interaction_data = pm.Data("hp:wt_data", interaction, dims="__obs__")
            transmission = pm.Data("am__idx", transmission_codes, dims="__obs__")
            observed = pm.Data("mpg_data", y, dims="__obs__")

            beta_hp = pm.Normal("hp", np.float64(0), scales[0], shape=())
            beta_wt = pm.Normal("wt", np.float64(0), scales[1], shape=())
            beta_interaction = pm.Normal("hp:wt", np.float64(0), scales[2], shape=())

            design = pt.stack([hp_data, wt_data, interaction_data], axis=1)
            coefficients = pt.concatenate([beta_hp[None], beta_wt[None], beta_interaction[None]])

            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * coefficients)
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            transmission_scale = pm.HalfNormal("hp:wt|am_sigma", scales[2], shape=())
            transmission_slopes_offset = pm.Normal("hp:wt|am_offset", mu=0, sigma=1, dims="am_dim")

            transmission_slopes_value = transmission_slopes_offset * transmission_scale
            transmission_slopes = pm.Deterministic(
                "hp:wt|am", transmission_slopes_value, dims="am_dim"
            )
            group_effect = transmission_slopes[transmission] * interaction_data

            centered_design = design - means
            common_effect = intercept + pt.dot(centered_design, coefficients)
            mu_value = common_effect + group_effect
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("mpg", mu, sigma, observed=observed, dims="__obs__")

        return model


@pytest.mark.usefixtures("enable_sparse_dot")
class TestSparseGroupEffects(ModelComparison):
    # Sparse dot product
    # Categorical factor with effects varying by multiple grouping variables, partially polled
    data_fixture = "rrr_long"

    @pytest.fixture
    def enable_sparse_dot(self, monkeypatch):
        monkeypatch.setattr(bmb.config, "SPARSE_DOT", True)

    @staticmethod
    def make_bambi_model(data):
        formula = "value ~ condition + age + gender + (1 | uid) + (condition | study) + (condition | stimulus)"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=4, sigma=2),
            "common": bmb.Prior("Normal", mu=0, sigma=3),
            "group_specific": bmb.Prior(
                "Normal", mu=0, sigma=bmb.Prior("InverseGamma", alpha=4, beta=3)
            ),
        }
        return bmb.Model(formula, data, family="gaussian", priors=priors, dropna=True)

    @staticmethod
    def make_pymc_model(data):
        complete = data.dropna(subset=["value", "condition", "age", "gender"])
        y = complete["value"].to_numpy()
        response_scale = y.std()
        condition, age, gender = complete[["condition", "age", "gender"]].to_numpy().T
        means = np.column_stack([condition, age, gender]).mean(axis=0)
        people, person_codes = group_codes(complete["uid"])
        studies, study_codes = group_codes(complete["study"])
        stimuli, stimulus_codes = group_codes(complete["stimulus"])

        # Each row has one entry per group term, including zero-valued slopes in the control group.
        block_starts = np.cumsum(
            [0, len(people), len(studies), len(studies), len(stimuli), len(stimuli)]
        )
        group_columns = (
            np.column_stack(
                [person_codes, study_codes, study_codes, stimulus_codes, stimulus_codes]
            )
            + block_starts[:-1]
        )
        ones = np.ones(len(y))
        group_values = np.column_stack([ones, ones, condition, ones, condition])
        sparse_design = csr_matrix(
            (group_values.ravel(), group_columns.ravel(), np.arange(0, 5 * (len(y) + 1), 5)),
            shape=(len(y), block_starts[-1]),
        )
        coords = {
            "__obs__": range(len(y)),
            "uid_dim": people,
            "study_dim": studies,
            "stimulus_dim": stimuli,
        }
        model = pm.Model(coords=coords)

        with model:
            condition_data = pm.Data("condition_data", condition, dims="__obs__")
            age_data = pm.Data("age_data", age, dims="__obs__")
            gender_data = pm.Data("gender_data", gender, dims="__obs__")

            entry_dim = "mu__group_specific_entry"
            values = pm.Data("mu__group_specific_data", sparse_design.data, dims=entry_dim)
            indices = pm.Data("mu__group_specific_indices", sparse_design.indices, dims=entry_dim)
            row_pointers = pm.Data(
                "mu__group_specific_indptr",
                sparse_design.indptr,
                dims="mu__group_specific_indptr_dim",
            )
            n_columns = pm.Data("mu__group_specific_ncols", np.int32(sparse_design.shape[1]))
            observed = pm.Data("value_data", y, dims="__obs__")

            beta_condition = pm.Normal("condition", np.float64(0), np.float64(3), shape=())
            beta_age = pm.Normal("age", np.float64(0), np.float64(3), shape=())
            beta_gender = pm.Normal("gender", np.float64(0), np.float64(3), shape=())

            design = pt.stack([condition_data, age_data, gender_data], axis=1)
            coefficients = pt.concatenate([beta_condition[None], beta_age[None], beta_gender[None]])

            intercept = pm.Normal("Intercept_centered", np.float64(4), np.float64(2), shape=())
            intercept_adjustment = pt.sum(means * coefficients)
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            person_scale = pm.InverseGamma(
                "1|uid_sigma", alpha=np.float64(4), beta=np.float64(3), shape=()
            )
            person_offset = pm.Normal("1|uid_offset", mu=0, sigma=1, dims="uid_dim")
            person_intercept_value = person_offset * person_scale
            person_intercept = pm.Deterministic("1|uid", person_intercept_value, dims="uid_dim")

            study_intercept_scale = pm.InverseGamma(
                "1|study_sigma", alpha=np.float64(4), beta=np.float64(3), shape=()
            )
            study_intercept_offset = pm.Normal("1|study_offset", mu=0, sigma=1, dims="study_dim")
            study_intercept_value = study_intercept_offset * study_intercept_scale
            study_intercept = pm.Deterministic("1|study", study_intercept_value, dims="study_dim")
            study_slope_scale = pm.InverseGamma(
                "condition|study_sigma", alpha=np.float64(4), beta=np.float64(3), shape=()
            )
            study_slope_offset = pm.Normal(
                "condition|study_offset", mu=0, sigma=1, dims="study_dim"
            )
            study_slope_value = study_slope_offset * study_slope_scale
            study_slope = pm.Deterministic("condition|study", study_slope_value, dims="study_dim")

            stimulus_intercept_scale = pm.InverseGamma(
                "1|stimulus_sigma", alpha=np.float64(4), beta=np.float64(3), shape=()
            )
            stimulus_intercept_offset = pm.Normal(
                "1|stimulus_offset", mu=0, sigma=1, dims="stimulus_dim"
            )
            stimulus_intercept_value = stimulus_intercept_offset * stimulus_intercept_scale
            stimulus_intercept = pm.Deterministic(
                "1|stimulus", stimulus_intercept_value, dims="stimulus_dim"
            )
            stimulus_slope_scale = pm.InverseGamma(
                "condition|stimulus_sigma", alpha=np.float64(4), beta=np.float64(3), shape=()
            )
            stimulus_slope_offset = pm.Normal(
                "condition|stimulus_offset", mu=0, sigma=1, dims="stimulus_dim"
            )
            stimulus_slope_value = stimulus_slope_offset * stimulus_slope_scale
            stimulus_slope = pm.Deterministic(
                "condition|stimulus", stimulus_slope_value, dims="stimulus_dim"
            )
            group_coefficients = pt.concatenate(
                [person_intercept, study_intercept, study_slope, stimulus_intercept, stimulus_slope]
            )

            group_design = ps.CSR(
                values, indices, row_pointers, pt.stack([model.dim_lengths["__obs__"], n_columns])
            )
            group_effect = ps.structured_dot(group_design, group_coefficients[:, None])

            centered_design = design - means
            common_effect = intercept + pt.dot(centered_design, coefficients)
            mu_value = common_effect + group_effect.squeeze()
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("value", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestGroupSpecificBSplines(ModelComparison):
    # Spline with varying slopes
    data_fixture = "sleepstudy"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model(
            "Reaction ~ bs(Days, df=4) + (0 + bs(Days, df=4) | Subject)",
            data,
            family="gaussian",
            categorical="Subject",
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["Reaction"].to_numpy()
        response_mean, response_scale = y.mean(), y.std()
        days = data["Days"].to_numpy()
        basis = BSpline()(days, df=4)
        means, intercept_scale, scales = gaussian_prior_scales(y, *basis.T)
        subjects, subject_codes = group_codes(data["Subject"])
        basis_dim = "bs(Days, df=4)_dim"
        coords = {"__obs__": range(len(y)), basis_dim: range(4), "Subject_dim": subjects}
        model = pm.Model(coords=coords)

        with model:
            design = pm.Data("bs(Days, df=4)_data", basis, dims=("__obs__", basis_dim))
            subject = pm.Data("Subject__idx", subject_codes, dims="__obs__")
            observed = pm.Data("Reaction_data", y, dims="__obs__")

            coefficients = pm.Normal("bs(Days, df=4)", np.zeros(4), scales, dims=basis_dim)
            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * coefficients)
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            subject_scale = pm.HalfNormal("bs(Days, df=4)|Subject_sigma", scales, dims=basis_dim)
            subject_curves_offset = pm.Normal(
                "bs(Days, df=4)|Subject_offset", mu=0, sigma=1, dims=("Subject_dim", basis_dim)
            )

            subject_curves_value = subject_curves_offset * subject_scale
            subject_curves = pm.Deterministic(
                "bs(Days, df=4)|Subject", subject_curves_value, dims=("Subject_dim", basis_dim)
            )
            group_effect = (subject_curves[subject] * design).sum(axis=1)

            centered_value = design.reshape((design.shape[0], -1)) - means
            common_effect = intercept + pt.dot(centered_value, coefficients)
            mu_value = common_effect + group_effect
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("Reaction", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestMixedGroupParameterizations(ModelComparison):
    # Per-prior overrides of group-specific parametrization
    # Centered Student-t and non-centered Normal group-specific effects
    data_fixture = "sleepstudy"

    @staticmethod
    def make_bambi_model(data):
        priors = {
            "1|Subject": bmb.Prior(
                "Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=100), noncentered=True
            ),
            "Days|Subject": bmb.Prior(
                "StudentT", nu=4, mu=0, sigma=bmb.Prior("HalfNormal", sigma=20), noncentered=False
            ),
        }
        return bmb.Model(
            "Reaction ~ Days + (Days | Subject)",
            data,
            family="gaussian",
            categorical="Subject",
            priors=priors,
            noncentered=True,
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["Reaction"].to_numpy()
        response_mean, response_scale = y.mean(), y.std()
        days = data["Days"].to_numpy(dtype=float)
        means, intercept_scale, (slope_scale,) = gaussian_prior_scales(y, days)
        subjects, subject_codes = group_codes(data["Subject"])
        coords = {"__obs__": range(len(y)), "Subject_dim": subjects}
        model = pm.Model(coords=coords)

        with model:
            days_data = pm.Data("Days_data", days, dims="__obs__")
            subject = pm.Data("Subject__idx", subject_codes, dims="__obs__")
            observed = pm.Data("Reaction_data", y, dims="__obs__")

            slope = pm.Normal("Days", np.float64(0), slope_scale, shape=())
            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * slope[None])
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            subject_intercept_scale = pm.HalfNormal("1|Subject_sigma", np.float64(100), shape=())
            subject_slope_scale = pm.HalfNormal("Days|Subject_sigma", np.float64(20), shape=())
            subject_intercepts_offset = pm.Normal(
                "1|Subject_offset", mu=0, sigma=1, dims="Subject_dim"
            )
            subject_slopes = pm.StudentT(
                "Days|Subject",
                nu=np.full(len(subjects), 4.0),
                mu=np.zeros(len(subjects)),
                sigma=subject_slope_scale,
                dims="Subject_dim",
            )

            subject_intercepts_value = subject_intercepts_offset * subject_intercept_scale
            subject_intercepts = pm.Deterministic(
                "1|Subject", subject_intercepts_value, dims="Subject_dim"
            )
            group_effect = subject_intercepts[subject] + subject_slopes[subject] * days_data

            centered_days_data = days_data[:, None] - means
            common_effect = intercept + pt.dot(centered_days_data, slope[None])
            mu_value = common_effect + group_effect
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("Reaction", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestDistributionalScale(ModelComparison):
    # Separate formulas for mean and scale
    # Identity and log links
    data_fixture = "distributional_data"

    @pytest.fixture
    def distributional_data(self, data_n100):
        return data_n100[["y1", "y2"]].rename(columns={"y1": "y", "y2": "x"})

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("y ~ 1", "sigma ~ x")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=1, sigma=2),
            "sigma": {
                "Intercept": bmb.Prior("Normal", mu=0, sigma=0.5),
                "x": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
        }
        model = bmb.Model(formula, data, family="gaussian", priors=priors, center_predictors=False)
        return model

    @staticmethod
    def make_pymc_model(data):
        coords = {"__obs__": range(len(data))}
        x_values = data["x"].to_numpy()
        y_values = data["y"].to_numpy()
        model = pm.Model(coords=coords)
        n_obs = model.dim_lengths["__obs__"]

        with model:
            x = pm.Data("sigma_x_data", x_values, dims="__obs__")
            y = pm.Data("y_data", y_values, dims="__obs__")

            intercept = pm.Normal("Intercept", mu=np.float64(1), sigma=np.float64(2), shape=())
            scale_intercept = pm.Normal(
                "sigma_Intercept", mu=np.float64(0), sigma=np.float64(0.5), shape=()
            )
            scale_slope = pm.Normal("sigma_x", mu=np.float64(0), sigma=np.float64(0.25), shape=())

            mu_value = pt.broadcast_to(intercept[None], (n_obs,))
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma_value = pt.exp(scale_intercept + x * scale_slope)
            sigma = pm.Deterministic("sigma", sigma_value, dims="__obs__")

            pm.Normal("y", mu=mu, sigma=sigma, observed=y, dims="__obs__")

        return model


class TestDistributionalBSplines(ModelComparison):
    # Different spline bases for mean and scale
    data_fixture = "mcycle"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("accel ~ bs(times, df=6)", "sigma ~ bs(times, df=5)")
        return bmb.Model(formula, data, family="gaussian")

    @staticmethod
    def make_pymc_model(data):
        accel = data["accel"].to_numpy()
        response_mean = accel.mean()
        times = data["times"].to_numpy()
        mean_basis = BSpline()(times, df=6)
        scale_basis = BSpline()(times, df=5)
        means, intercept_scale, coefficient_scales = gaussian_prior_scales(accel, *mean_basis.T)
        scale_means = scale_basis.mean(axis=0)
        mean_dim = "bs(times, df=6)_dim"
        scale_dim = "sigma_bs(times, df=5)_dim"
        coords = {"__obs__": range(len(accel)), mean_dim: range(6), scale_dim: range(5)}
        model = pm.Model(coords=coords)

        with model:
            mean_design = pm.Data("bs(times, df=6)_data", mean_basis, dims=("__obs__", mean_dim))
            scale_design = pm.Data(
                "sigma_bs(times, df=5)_data", scale_basis, dims=("__obs__", scale_dim)
            )
            observed = pm.Data("accel_data", accel, dims="__obs__")

            mean_coefficients = pm.Normal(
                "bs(times, df=6)", np.zeros(6), coefficient_scales, dims=mean_dim
            )
            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * mean_coefficients)
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            scale_coefficients = pm.Normal(
                "sigma_bs(times, df=5)", np.zeros(5), np.ones(5), dims=scale_dim
            )
            scale_intercept = pm.Normal(
                "sigma_Intercept_centered", np.float64(0), np.float64(1), shape=()
            )
            intercept_adjustment_2 = pt.sum(scale_means * scale_coefficients)
            scale_intercept_value = scale_intercept - intercept_adjustment_2
            pm.Deterministic("sigma_Intercept", scale_intercept_value)

            mean_design = mean_design.reshape((mean_design.shape[0], -1))
            centered_mean_design = mean_design - means
            centered_mean_design_contribution = pt.dot(centered_mean_design, mean_coefficients)
            mu_value = intercept + centered_mean_design_contribution
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            scale_design = scale_design.reshape((scale_design.shape[0], -1))
            centered_scale_design = scale_design - scale_means
            log_sigma = scale_intercept + pt.dot(centered_scale_design, scale_coefficients)
            sigma_value = pt.exp(log_sigma)
            sigma = pm.Deterministic("sigma", sigma_value, dims="__obs__")

            pm.Normal("accel", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestCategoricalMeanAndScale(ModelComparison):
    # Categorical effects in mean and scale
    # Full categorical encoding without a scale intercept
    data_fixture = "mtcars"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("mpg ~ hp + wt + C(am)", "sigma ~ 0 + C(am)")
        return bmb.Model(formula, data, family="gaussian")

    @staticmethod
    def make_pymc_model(data):
        mpg = data["mpg"].to_numpy()
        response_mean = mpg.mean()
        hp, wt = data[["hp", "wt"]].to_numpy(dtype=float).T
        manual = (data["am"] == 1).to_numpy(dtype=float)
        transmission_indicators = np.column_stack([1 - manual, manual])
        means, intercept_scale, scales = gaussian_prior_scales(mpg, hp, wt, manual)
        mean_dim = "C(am)_dim_reduced"
        scale_dim = "sigma_C(am)_dim"
        coords = {"__obs__": range(len(mpg)), mean_dim: ["1"], scale_dim: ["0", "1"]}
        model = pm.Model(coords=coords)

        with model:
            hp_data = pm.Data("hp_data", hp, dims="__obs__")
            wt_data = pm.Data("wt_data", wt, dims="__obs__")
            manual_data = pm.Data("C(am)_data", manual[:, None], dims=("__obs__", mean_dim))
            scale_design = pm.Data(
                "sigma_C(am)_data", transmission_indicators, dims=("__obs__", scale_dim)
            )
            observed = pm.Data("mpg_data", mpg, dims="__obs__")

            beta_hp = pm.Normal("hp", np.float64(0), scales[0], shape=())
            beta_wt = pm.Normal("wt", np.float64(0), scales[1], shape=())
            beta_manual = pm.Normal("C(am)", np.zeros(1), scales[2:], dims=mean_dim)
            log_scales = pm.Normal("sigma_C(am)", np.zeros(2), np.ones(2), dims=scale_dim)

            design = pt.concatenate([hp_data[:, None], wt_data[:, None], manual_data], axis=1)
            coefficients = pt.concatenate([beta_hp[None], beta_wt[None], beta_manual])

            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * coefficients)
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            centered_design = design - means
            centered_design_contribution = pt.dot(centered_design, coefficients)
            mu_value = intercept + centered_design_contribution
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            scale_design_matrix = scale_design.reshape((scale_design.shape[0], -1))
            log_sigma = pt.dot(scale_design_matrix, log_scales)
            sigma_value = pt.exp(log_sigma)
            sigma = pm.Deterministic("sigma", sigma_value, dims="__obs__")

            pm.Normal("mpg", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestDistributionalGroupEffects(ModelComparison):
    # Shared grouping factor across mean and scale
    # Non-centered mean effects and centered scale effects
    data_fixture = "sleepstudy"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("Reaction ~ Days + (Days | Subject)", "sigma ~ 1 + (1 | Subject)")
        return bmb.Model(
            formula,
            data,
            family="gaussian",
            categorical="Subject",
            noncentered={"mu": True, "sigma": False},
        )

    @staticmethod
    def make_pymc_model(data):
        reaction = data["Reaction"].to_numpy()
        response_mean = reaction.mean()
        days = data["Days"].to_numpy(dtype=float)
        means, intercept_scale, (slope_scale,) = gaussian_prior_scales(reaction, days)
        subjects, subject_codes = group_codes(data["Subject"])
        coords = {"__obs__": range(len(reaction)), "Subject_dim": subjects}
        model = pm.Model(coords=coords)

        with model:
            days_data = pm.Data("Days_data", days, dims="__obs__")
            subject = pm.Data("Subject__idx", subject_codes, dims="__obs__")
            observed = pm.Data("Reaction_data", reaction, dims="__obs__")

            slope = pm.Normal("Days", np.float64(0), slope_scale, shape=())
            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * slope[None])
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            subject_intercept_scale = pm.HalfNormal("1|Subject_sigma", intercept_scale, shape=())
            subject_intercept_offset = pm.Normal(
                "1|Subject_offset", mu=0, sigma=1, dims="Subject_dim"
            )
            subject_slope_scale = pm.HalfNormal("Days|Subject_sigma", slope_scale, shape=())
            subject_slope_offset = pm.Normal(
                "Days|Subject_offset", mu=0, sigma=1, dims="Subject_dim"
            )

            scale_intercept = pm.Normal("sigma_Intercept", np.float64(0), np.float64(1), shape=())
            subject_scale_sd = pm.HalfNormal("sigma_1|Subject_sigma", np.float64(1), shape=())
            subject_log_scales = pm.Normal(
                "sigma_1|Subject", np.zeros(len(subjects)), subject_scale_sd, dims="Subject_dim"
            )

            subject_intercepts_value = subject_intercept_offset * subject_intercept_scale
            subject_intercepts = pm.Deterministic(
                "1|Subject", subject_intercepts_value, dims="Subject_dim"
            )
            subject_slopes_value = subject_slope_offset * subject_slope_scale
            subject_slopes = pm.Deterministic(
                "Days|Subject", subject_slopes_value, dims="Subject_dim"
            )
            group_effect = subject_intercepts[subject] + subject_slopes[subject] * days_data

            centered_days_data = days_data[:, None] - means
            common_effect = intercept + pt.dot(centered_days_data, slope[None])
            mu_value = common_effect + group_effect
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma_value = pt.exp(scale_intercept + subject_log_scales[subject])
            sigma = pm.Deterministic("sigma", sigma_value, dims="__obs__")

            pm.Normal("Reaction", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestLogMeanAndSoftplusScale(ModelComparison):
    # Log link for the mean and softplus inverse link for the scale
    data_fixture = "body_fat"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("siri ~ abdomen", "sigma ~ age")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=3, sigma=0.5),
            "abdomen": bmb.Prior("Normal", mu=0, sigma=0.03),
            "sigma": {
                "Intercept": bmb.Prior("Normal", mu=5, sigma=2),
                "age": bmb.Prior("Normal", mu=0, sigma=0.1),
            },
        }
        return bmb.Model(
            formula,
            data,
            family="gaussian",
            link={"mu": "log", "sigma": "logexpm1"},
            priors=priors,
        )

    @staticmethod
    def make_pymc_model(data):
        siri = data["siri"].to_numpy()
        abdomen = data["abdomen"].to_numpy()
        age = data["age"].to_numpy(dtype=float)
        abdomen_mean = np.array([abdomen.mean()])
        age_mean = np.array([age.mean()])
        coords = {"__obs__": range(len(siri))}
        model = pm.Model(coords=coords)

        with model:
            abdomen_data = pm.Data("abdomen_data", abdomen, dims="__obs__")
            age_data = pm.Data("sigma_age_data", age, dims="__obs__")
            observed = pm.Data("siri_data", siri, dims="__obs__")

            abdomen_slope = pm.Normal("abdomen", np.float64(0), np.float64(0.03), shape=())
            intercept = pm.Normal("Intercept_centered", np.float64(3), np.float64(0.5), shape=())
            intercept_adjustment = pt.sum(abdomen_mean * abdomen_slope[None])
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            age_slope = pm.Normal("sigma_age", np.float64(0), np.float64(0.1), shape=())
            scale_intercept = pm.Normal(
                "sigma_Intercept_centered", np.float64(5), np.float64(2), shape=()
            )
            intercept_adjustment_2 = pt.sum(age_mean * age_slope[None])
            scale_intercept_value = scale_intercept - intercept_adjustment_2
            pm.Deterministic("sigma_Intercept", scale_intercept_value)

            centered_abdomen_data = abdomen_data[:, None] - abdomen_mean
            log_mu = intercept + pt.dot(centered_abdomen_data, abdomen_slope[None])
            mu_value = pt.exp(log_mu)
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            centered_age_data = age_data[:, None] - age_mean
            scale_predictor = scale_intercept + pt.dot(centered_age_data, age_slope[None])
            sigma_value = pt.softplus(scale_predictor)
            sigma = pm.Deterministic("sigma", sigma_value, dims="__obs__")

            pm.Normal("siri", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestPenalizedScaleSpline(ModelComparison):
    # Penalized natural cubic spline in the scale predictor
    data_fixture = "mcycle"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("accel ~ bs(times, df=6)", "sigma ~ cr(times, df=5)")
        return bmb.Model(formula, data, family="gaussian")

    @staticmethod
    def make_pymc_model(data):
        accel = data["accel"].to_numpy()
        response_mean = accel.mean()
        times = data["times"].to_numpy()
        mean_basis = BSpline()(times, df=6)
        means, intercept_scale, coefficient_scales = gaussian_prior_scales(accel, *mean_basis.T)

        scale_basis = CRSpline()(times, df=5)

        mean_dim = "bs(times, df=6)_dim"
        scale_dim = "sigma_cr(times, df=5)_dim"
        coords = {"__obs__": range(len(accel)), mean_dim: range(6), scale_dim: range(5)}
        model = pm.Model(coords=coords)

        with model:
            mean_design = pm.Data("bs(times, df=6)_data", mean_basis, dims=("__obs__", mean_dim))
            scale_design = pm.Data(
                "sigma_cr(times, df=5)_data", scale_basis, dims=("__obs__", scale_dim)
            )
            observed = pm.Data("accel_data", accel, dims="__obs__")

            mean_coefficients = pm.Normal(
                "bs(times, df=6)", np.zeros(6), coefficient_scales, dims=mean_dim
            )
            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * mean_coefficients)
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            curvature_scale = pm.HalfNormal("sigma_cr(times, df=5)_sigma", np.float64(1), shape=())
            scale_coefficients_mean = pt.concatenate(
                [np.zeros(1), pt.broadcast_to(np.float64(0), (4,))]
            )
            scale_coefficients_sd = pt.concatenate(
                [np.array([2.5]), pt.broadcast_to(curvature_scale, (4,))]
            )
            scale_coefficients = pm.Normal(
                "sigma_cr(times, df=5)",
                scale_coefficients_mean,
                scale_coefficients_sd,
                dims=scale_dim,
            )
            scale_intercept = pm.Normal("sigma_Intercept", np.float64(0), np.float64(1), shape=())

            mean_design = mean_design.reshape((mean_design.shape[0], -1))
            centered_mean_design = mean_design - means
            centered_mean_design_contribution = pt.dot(centered_mean_design, mean_coefficients)
            mu_value = intercept + centered_mean_design_contribution
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            scale_design = scale_design.reshape((scale_design.shape[0], -1))
            log_sigma = scale_intercept + pt.dot(scale_design, scale_coefficients)
            sigma_value = pt.exp(log_sigma)
            sigma = pm.Deterministic("sigma", sigma_value, dims="__obs__")

            pm.Normal("accel", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestUpdatedPriorForScaleSlope(ModelComparison):
    # Component-specific priors for the same predictor
    # Update scale priors with set_priors() and rebuild
    data_fixture = "mtcars"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("mpg ~ wt + hp", "sigma ~ wt")
        priors = {
            "wt": bmb.Prior("Normal", mu=-4, sigma=1.5),
            "sigma": {"wt": bmb.Prior("Normal", mu=0, sigma=0.5)},
        }
        model = bmb.Model(formula, data, family="gaussian", priors=priors)
        model.build()
        model.set_priors({"sigma": {"wt": bmb.Prior("Normal", mu=0.25, sigma=0.1)}})
        return model

    @staticmethod
    def make_pymc_model(data):
        mpg = data["mpg"].to_numpy()
        response_mean = mpg.mean()
        wt, hp = data[["wt", "hp"]].to_numpy(dtype=float).T
        means = np.column_stack([wt, hp]).mean(axis=0)
        wt_mean = np.array([wt.mean()])
        _, intercept_scale, (hp_scale,) = gaussian_prior_scales(mpg, hp)
        coords = {"__obs__": range(len(mpg))}
        model = pm.Model(coords=coords)

        with model:
            wt_data = pm.Data("wt_data", wt, dims="__obs__")
            hp_data = pm.Data("hp_data", hp, dims="__obs__")
            scale_wt_data = pm.Data("sigma_wt_data", wt, dims="__obs__")
            observed = pm.Data("mpg_data", mpg, dims="__obs__")

            beta_wt = pm.Normal("wt", np.float64(-4), np.float64(1.5), shape=())
            beta_hp = pm.Normal("hp", np.float64(0), hp_scale, shape=())

            design = pt.stack([wt_data, hp_data], axis=1)
            coefficients = pt.concatenate([beta_wt[None], beta_hp[None]])

            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * coefficients)
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            scale_wt = pm.Normal("sigma_wt", np.float64(0.25), np.float64(0.1), shape=())
            scale_intercept = pm.Normal(
                "sigma_Intercept_centered", np.float64(0), np.float64(1), shape=()
            )
            intercept_adjustment_2 = pt.sum(wt_mean * scale_wt[None])
            scale_intercept_value = scale_intercept - intercept_adjustment_2
            pm.Deterministic("sigma_Intercept", scale_intercept_value)

            centered_design = design - means
            centered_design_contribution = pt.dot(centered_design, coefficients)
            mu_value = intercept + centered_design_contribution
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            centered_scale_wt_data = scale_wt_data[:, None] - wt_mean
            log_sigma = scale_intercept + pt.dot(centered_scale_wt_data, scale_wt[None])
            sigma_value = pt.exp(log_sigma)
            sigma = pm.Deterministic("sigma", sigma_value, dims="__obs__")

            pm.Normal("mpg", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestCenteredNaturalCubicSpline(ModelComparison):
    # Centered natural cubic spline
    # Unpenalized linear and penalized curvature coefficients
    data_fixture = "mcycle"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("accel ~ cr(times, df=12)", data, family="gaussian")

    @staticmethod
    def make_pymc_model(data):
        accel = data["accel"].to_numpy()
        response_mean, response_scale = accel.mean(), accel.std()
        times = data["times"].to_numpy()
        basis = CRSpline()(times, df=12)
        intercept_scale = 2.5 * response_scale
        linear_scale = intercept_scale * (1 / basis[:, 0].std())
        term = "cr(times, df=12)"
        dim = f"{term}_dim"
        coords = {"__obs__": range(len(accel)), dim: range(12)}
        model = pm.Model(coords=coords)

        with model:
            design = pm.Data(f"{term}_data", basis, dims=("__obs__", dim))
            observed = pm.Data("accel_data", accel, dims="__obs__")

            intercept = pm.Normal("Intercept", response_mean, intercept_scale, shape=())
            curvature_scale = pm.HalfNormal(f"{term}_sigma", response_scale, shape=())
            coefficients_mean = pt.concatenate([np.zeros(1), pt.broadcast_to(np.float64(0), (11,))])
            coefficients_sd = pt.concatenate(
                [np.array([linear_scale]), pt.broadcast_to(curvature_scale, (11,))]
            )
            coefficients = pm.Normal(term, coefficients_mean, coefficients_sd, dims=dim)

            design_matrix = design.reshape((design.shape[0], -1))
            curve = pt.dot(design_matrix, coefficients)
            mu_value = intercept + curve
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("accel", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestUncenteredThinPlateSpline(ModelComparison):
    # Uncentered thin-plate spline without an intercept
    # Constant, linear and curvature prior blocks (default)
    data_fixture = "bmi"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("bmi ~ 0 + tp(age, df=6, center=False)", data, family="gaussian")

    @staticmethod
    def make_pymc_model(data):
        bmi = data["bmi"].to_numpy()
        response_mean, response_scale = bmi.mean(), bmi.std()
        age = data["age"].to_numpy()
        basis = TPSpline()(age, df=6, center=False)
        constant_scale = 2.5 * response_scale
        linear_scale = constant_scale * (1 / basis[:, 1].std())
        term = "tp(age, df=6, center=False)"
        dim = f"{term}_dim"
        coords = {"__obs__": range(len(bmi)), dim: range(6)}
        model = pm.Model(coords=coords)

        with model:
            design = pm.Data(f"{term}_data", basis, dims=("__obs__", dim))
            observed = pm.Data("bmi_data", bmi, dims="__obs__")

            curvature_scale = pm.HalfNormal(f"{term}_sigma", response_scale, shape=())
            coefficients_mean = pt.concatenate(
                [np.array([response_mean]), np.zeros(1), pt.broadcast_to(np.float64(0), (4,))]
            )
            coefficients_sd = pt.concatenate(
                [
                    np.array([constant_scale]),
                    np.array([linear_scale]),
                    pt.broadcast_to(curvature_scale, (4,)),
                ]
            )
            coefficients = pm.Normal(term, coefficients_mean, coefficients_sd, dims=dim)

            design_matrix = design.reshape((design.shape[0], -1))
            curve = pt.dot(design_matrix, coefficients)
            mu = pm.Deterministic("mu", curve, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("bmi", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestCenteredCyclicSpline(ModelComparison):
    # Centered cyclic cubic spline with an explicit period
    data_fixture = "weather_smooth"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("temperature ~ cc(month, period=12, df=8)", data, family="gaussian")

    @staticmethod
    def make_pymc_model(data):
        temperature = data["temperature"].to_numpy()
        response_mean, response_scale = temperature.mean(), temperature.std()
        month = data["month"].to_numpy()
        basis = CCSpline()(month, period=12, df=8)
        intercept_scale = 2.5 * response_scale
        term = "cc(month, period=12, df=8)"
        dim = f"{term}_dim"
        coords = {"__obs__": range(len(temperature)), dim: range(8)}
        model = pm.Model(coords=coords)

        with model:
            design = pm.Data(f"{term}_data", basis, dims=("__obs__", dim))
            observed = pm.Data("temperature_data", temperature, dims="__obs__")

            intercept = pm.Normal("Intercept", response_mean, intercept_scale, shape=())
            curvature_scale = pm.HalfNormal(f"{term}_sigma", response_scale, shape=())
            coefficients_mean = pt.broadcast_to(np.float64(0), (8,))
            coefficients_sd = pt.broadcast_to(curvature_scale, (8,))
            coefficients = pm.Normal(term, coefficients_mean, coefficients_sd, dims=dim)

            design_matrix = design.reshape((design.shape[0], -1))
            curve = pt.dot(design_matrix, coefficients)
            mu_value = intercept + curve
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("temperature", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestGroupedCubicWithExplicitKnots(ModelComparison):
    # Grouped natural cubic splines with explicit interior knots
    # Separate curvature scales by group
    data_fixture = "grouped_smooth_data"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model(
            "y ~ cr(x, knots=knots, by=group)",
            data,
            family="gaussian",
            extra_namespace={"knots": [0.25, 0.5, 0.75]},
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["y"].to_numpy()
        response_mean, response_scale = y.mean(), y.std()
        x = data["x"].to_numpy()
        groups = data["group"].cat.categories
        basis = CRSpline()(x, knots=[0.25, 0.5, 0.75], by=data["group"])
        basis = basis.reshape((len(y), len(groups), 4))
        linear_scales = np.empty(len(groups))
        for i, group in enumerate(groups):
            rows = (data["group"] == group).to_numpy()
            linear_scales[i] = 2.5 * response_scale * (1 / basis[rows, i, 0].std())

        intercept_scale = 2.5 * response_scale
        term = "cr(x, knots=knots, by=group)"
        dim = f"{term}_dim"
        coords = {"__obs__": range(len(y)), "group_dim": groups, dim: range(4)}
        model = pm.Model(coords=coords)

        with model:
            design = pm.Data(f"{term}_data", basis, dims=("__obs__", "group_dim", dim))
            observed = pm.Data("y_data", y, dims="__obs__")

            intercept = pm.Normal("Intercept", response_mean, intercept_scale, shape=())
            curvature_scales_sd = pt.broadcast_to(response_scale, (len(groups),))
            curvature_scales = pm.HalfNormal(
                f"{term}_sigma", curvature_scales_sd, shape=len(groups)
            )
            linear_mean = pt.broadcast_to(np.float64(0), (len(groups),))[:, None]
            curvature_mean = pt.broadcast_to(np.float64(0), (len(groups), 3))
            curvature_sd = pt.broadcast_to(curvature_scales[:, None], (len(groups), 3))
            coefficients_mean = pt.concatenate([linear_mean, curvature_mean], axis=1)
            coefficients_sd = pt.concatenate([linear_scales[:, None], curvature_sd], axis=1)
            coefficients = pm.Normal(
                term, coefficients_mean, coefficients_sd, dims=("group_dim", dim)
            )

            design_matrix = design.reshape((design.shape[0], -1))
            coefficients_vector = coefficients.flatten()
            curve = pt.dot(design_matrix, coefficients_vector)
            mu_value = intercept + curve
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("y", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestGroupedThinPlateWithSharedCurvature(ModelComparison):
    # Grouped thin-plate splines with a shared curvature scale
    # Categorical common effects alongside grouped smooths
    data_fixture = "grouped_smooth_data"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("y ~ group + tp(x, df=6, by=group, shared=True)", data, family="gaussian")

    @staticmethod
    def make_pymc_model(data):
        y = data["y"].to_numpy()
        response_mean, response_scale = y.mean(), y.std()
        x = data["x"].to_numpy()
        groups = data["group"].cat.categories
        group_contrasts = (data["group"].to_numpy()[:, None] == groups[1:].to_numpy()).astype(float)
        means, intercept_scale, group_scales = gaussian_prior_scales(y, *group_contrasts.T)
        basis = TPSpline()(x, df=6, by=data["group"], shared=True)
        basis = basis.reshape((len(y), len(groups), 6))
        linear_scales = np.empty(len(groups))
        for i, group in enumerate(groups):
            rows = (data["group"] == group).to_numpy()
            linear_scales[i] = 2.5 * response_scale * (1 / basis[rows, i, 0].std())

        term = "tp(x, df=6, by=group, shared=True)"
        dim = f"{term}_dim"
        coords = {
            "__obs__": range(len(y)),
            "group_dim": groups,
            "group_dim_reduced": groups[1:],
            dim: range(6),
        }
        model = pm.Model(coords=coords)

        with model:
            groups_data = pm.Data(
                "group_data", group_contrasts, dims=("__obs__", "group_dim_reduced")
            )
            design = pm.Data(f"{term}_data", basis, dims=("__obs__", "group_dim", dim))
            observed = pm.Data("y_data", y, dims="__obs__")

            group_effects = pm.Normal("group", np.zeros(2), group_scales, dims="group_dim_reduced")
            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * group_effects)
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            curvature_scale = pm.HalfNormal(f"{term}_sigma", response_scale, shape=())
            linear_mean = pt.broadcast_to(np.float64(0), (len(groups),))[:, None]
            curvature_mean = pt.broadcast_to(np.float64(0), (len(groups), 5))
            curvature_sd = pt.broadcast_to(curvature_scale, (len(groups), 5))
            coefficients_mean = pt.concatenate([linear_mean, curvature_mean], axis=1)
            coefficients_sd = pt.concatenate([linear_scales[:, None], curvature_sd], axis=1)
            coefficients = pm.Normal(
                term, coefficients_mean, coefficients_sd, dims=("group_dim", dim)
            )

            centered_groups_data = groups_data - means
            common_effect = intercept + pt.dot(centered_groups_data, group_effects)
            design_matrix = design.reshape((design.shape[0], -1))
            coefficients_vector = coefficients.flatten()
            curve = pt.dot(design_matrix, coefficients_vector)
            mu_value = common_effect + curve
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("y", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestGroupedCyclicSplineWithOrderedLevels(ModelComparison):
    # Grouped cyclic cubic splines
    # Ordered categorical levels in smooth coordinates
    data_fixture = "ordered_weather"

    @pytest.fixture
    def ordered_weather(self, weather_smooth):
        site = pd.Categorical(weather_smooth["site"], categories=["B", "A"], ordered=True)
        return weather_smooth.assign(site=site)

    @staticmethod
    def make_bambi_model(data):
        formula = "temperature ~ cc(month, period=12, df=8, by=site)"
        return bmb.Model(formula, data, family="gaussian")

    @staticmethod
    def make_pymc_model(data):
        temperature = data["temperature"].to_numpy()
        response_mean, response_scale = temperature.mean(), temperature.std()
        month = data["month"].to_numpy()
        sites = data["site"].cat.categories
        basis = CCSpline()(month, period=12, df=8, by=data["site"])
        basis = basis.reshape((len(temperature), len(sites), 8))

        intercept_scale = 2.5 * response_scale
        term = "cc(month, period=12, df=8, by=site)"
        dim = f"{term}_dim"
        coords = {"__obs__": range(len(temperature)), "site_dim": sites, dim: range(8)}
        model = pm.Model(coords=coords)

        with model:
            design = pm.Data(f"{term}_data", basis, dims=("__obs__", "site_dim", dim))
            observed = pm.Data("temperature_data", temperature, dims="__obs__")

            intercept = pm.Normal("Intercept", response_mean, intercept_scale, shape=())
            curvature_scales_sd = pt.broadcast_to(response_scale, (len(sites),))
            curvature_scales = pm.HalfNormal(f"{term}_sigma", curvature_scales_sd, shape=len(sites))
            coefficients_mean = pt.broadcast_to(np.float64(0), (len(sites), 8))
            coefficients_sd = pt.broadcast_to(curvature_scales[:, None], (len(sites), 8))
            coefficients = pm.Normal(
                term, coefficients_mean, coefficients_sd, dims=("site_dim", dim)
            )

            design_matrix = design.reshape((design.shape[0], -1))
            coefficients_vector = coefficients.flatten()
            curve = pt.dot(design_matrix, coefficients_vector)
            mu_value = intercept + curve
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("temperature", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestAdditiveSmooths(ModelComparison):
    # Additive cyclic, grouped natural cubic and thin-plate smooths
    # Custom curvature prior for one smooth
    data_fixture = "weather_smooth"

    @staticmethod
    def make_bambi_model(data):
        formula = (
            "temperature ~ site + cc(month, period=12, df=8) "
            "+ cr(year, df=6, by=site, shared=False) + tp(humidity, df=6)"
        )
        priors = {
            "cc(month, period=12, df=8)": {
                "curvature": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=8))
            },
        }
        return bmb.Model(formula, data, family="gaussian", priors=priors)

    @staticmethod
    def make_pymc_model(data):
        temperature = data["temperature"].to_numpy()
        response_mean, response_scale = temperature.mean(), temperature.std()
        month = data["month"].to_numpy()
        year = data["year"].to_numpy()
        humidity = data["humidity"].to_numpy()
        sites = ["A", "B"]
        site_contrast = (data["site"] == "B").to_numpy(dtype=float)
        means, intercept_scale, site_scales = gaussian_prior_scales(temperature, site_contrast)
        seasonal_basis = CCSpline()(month, period=12, df=8)
        humidity_basis = TPSpline()(humidity, df=6)
        humidity_linear_scale = 2.5 * response_scale * (1 / humidity_basis[:, 0].std())

        trend_basis = CRSpline()(year, df=6, by=data["site"], shared=False)
        trend_basis = trend_basis.reshape((len(temperature), len(sites), 6))
        trend_linear_scales = np.empty(len(sites))
        for i, site in enumerate(sites):
            rows = (data["site"] == site).to_numpy()
            trend_linear_scales[i] = 2.5 * response_scale * (1 / trend_basis[rows, i, 0].std())

        seasonal = "cc(month, period=12, df=8)"
        trend = "cr(year, df=6, by=site, shared=False)"
        humidity_term = "tp(humidity, df=6)"
        seasonal_dim = f"{seasonal}_dim"
        trend_dim = f"{trend}_dim"
        humidity_dim = f"{humidity_term}_dim"
        coords = {
            "__obs__": range(len(temperature)),
            "site_dim_reduced": ["B"],
            "site_dim": sites,
            seasonal_dim: range(8),
            trend_dim: range(6),
            humidity_dim: range(6),
        }
        model = pm.Model(coords=coords)

        with model:
            site_data = pm.Data(
                "site_data", site_contrast[:, None], dims=("__obs__", "site_dim_reduced")
            )
            seasonal_design = pm.Data(
                f"{seasonal}_data", seasonal_basis, dims=("__obs__", seasonal_dim)
            )
            trend_design = pm.Data(
                f"{trend}_data", trend_basis, dims=("__obs__", "site_dim", trend_dim)
            )
            humidity_design = pm.Data(
                f"{humidity_term}_data", humidity_basis, dims=("__obs__", humidity_dim)
            )
            observed = pm.Data("temperature_data", temperature, dims="__obs__")

            site_effect = pm.Normal("site", np.zeros(1), site_scales, dims="site_dim_reduced")
            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * site_effect)
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            seasonal_scale = pm.HalfNormal(f"{seasonal}_sigma", np.float64(8), shape=())
            seasonal_coefficients_mean = pt.broadcast_to(np.float64(0), (8,))
            seasonal_coefficients_sd = pt.broadcast_to(seasonal_scale, (8,))
            seasonal_coefficients = pm.Normal(
                seasonal, seasonal_coefficients_mean, seasonal_coefficients_sd, dims=seasonal_dim
            )

            trend_scales_sd = pt.broadcast_to(response_scale, (len(sites),))
            trend_scales = pm.HalfNormal(f"{trend}_sigma", trend_scales_sd, shape=len(sites))
            trend_linear_mean = pt.broadcast_to(np.float64(0), (len(sites),))[:, None]
            trend_curvature_mean = pt.broadcast_to(np.float64(0), (len(sites), 5))
            trend_curvature_sd = pt.broadcast_to(trend_scales[:, None], (len(sites), 5))
            trend_coefficients_mean = pt.concatenate(
                [trend_linear_mean, trend_curvature_mean], axis=1
            )
            trend_coefficients_sd = pt.concatenate(
                [trend_linear_scales[:, None], trend_curvature_sd], axis=1
            )
            trend_coefficients = pm.Normal(
                trend, trend_coefficients_mean, trend_coefficients_sd, dims=("site_dim", trend_dim)
            )

            humidity_scale = pm.HalfNormal(f"{humidity_term}_sigma", response_scale, shape=())
            humidity_coefficients_mean = pt.concatenate(
                [np.zeros(1), pt.broadcast_to(np.float64(0), (5,))]
            )
            humidity_coefficients_sd = pt.concatenate(
                [np.array([humidity_linear_scale]), pt.broadcast_to(humidity_scale, (5,))]
            )
            humidity_coefficients = pm.Normal(
                humidity_term,
                humidity_coefficients_mean,
                humidity_coefficients_sd,
                dims=humidity_dim,
            )

            centered_site_data = site_data - means
            common_effect = intercept + pt.dot(centered_site_data, site_effect)
            seasonal_design_matrix = seasonal_design.reshape((seasonal_design.shape[0], -1))
            seasonal_curve = pt.dot(seasonal_design_matrix, seasonal_coefficients)
            trend_design_matrix = trend_design.reshape((trend_design.shape[0], -1))
            trend_coefficients_vector = trend_coefficients.flatten()
            trend_curve = pt.dot(trend_design_matrix, trend_coefficients_vector)
            humidity_design_matrix = humidity_design.reshape((humidity_design.shape[0], -1))
            humidity_curve = pt.dot(humidity_design_matrix, humidity_coefficients)

            mu_value = common_effect + seasonal_curve + trend_curve + humidity_curve
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("temperature", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestUnivariateHSGP(ModelComparison):
    # Univariate ExpQuad HSGP with automatic covariance priors
    # Non-centered basis weights
    data_fixture = "data_1d_single_group"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("y ~ 0 + hsgp(x, m=10, c=2)", data, family="gaussian")

    @staticmethod
    def make_pymc_model(data):
        y = data["y"].to_numpy()
        response_scale = y.std()
        inputs = HSGP()
        x = inputs(data["x"], m=10, c=2)
        boundary = 2 * np.max(np.abs(x - inputs.mean), axis=0)
        term = "hsgp(x, m=10, c=2)"
        dim = f"{term}_weights_dim"
        coords = {"__obs__": range(len(y)), dim: range(10)}
        model = pm.Model(coords=coords)

        with model:
            x_data = pm.Data(f"{term}_data", x)
            observed = pm.Data("y_data", y, dims="__obs__")

            amplitude = pm.Exponential(f"{term}_sigma", lam=np.float64(1), shape=())
            lengthscale = pm.InverseGamma(
                f"{term}_ell", alpha=np.float64(3), beta=np.float64(2), shape=()
            )
            standard_weights = pm.Normal(f"{term}_weights_raw", dims=dim)

            covariance = amplitude**2 * pm.gp.cov.ExpQuad(1, ls=lengthscale)
            scaled_x = (x_data - inputs.mean) / inputs.maximum_distance
            approximation = pm.gp.HSGP(m=[10], L=list(boundary), cov_func=covariance)
            basis, weight_sd = approximation.prior_linearized(scaled_x)

            weights_value = standard_weights * weight_sd
            weights = pm.Deterministic(f"{term}_weights", weights_value, dims=dim)
            basis_contribution = pt.dot(basis, weights)
            curve = pm.Deterministic(term, basis_contribution, dims="__obs__")
            mu = pm.Deterministic("mu", curve, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("y", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestCenteredMaternHSGP(ModelComparison):
    # Matern32 HSGP with explicit covariance priors
    # Centered basis weights and drop_first=True
    data_fixture = "mcycle"

    @staticmethod
    def make_bambi_model(data):
        term = 'hsgp(times, m=12, c=2, cov="Matern32", centered=True, drop_first=True)'
        priors = {
            term: {
                "sigma": bmb.Prior("HalfNormal", sigma=50),
                "ell": bmb.Prior("InverseGamma", alpha=4, beta=30),
            },
        }
        return bmb.Model(f"accel ~ {term}", data, family="gaussian", priors=priors)

    @staticmethod
    def make_pymc_model(data):
        accel = data["accel"].to_numpy()
        response_mean, response_scale = accel.mean(), accel.std()
        intercept_scale = 2.5 * response_scale
        inputs = HSGP()
        times = inputs(data["times"], m=12, c=2, cov="Matern32", centered=True, drop_first=True)
        boundary = 2 * np.max(np.abs(times - inputs.mean), axis=0)
        term = 'hsgp(times, m=12, c=2, cov="Matern32", centered=True, drop_first=True)'
        dim = f"{term}_weights_dim"
        coords = {"__obs__": range(len(accel)), dim: range(11)}
        model = pm.Model(coords=coords)

        with model:
            times_data = pm.Data(f"{term}_data", times)
            observed = pm.Data("accel_data", accel, dims="__obs__")

            intercept = pm.Normal("Intercept", response_mean, intercept_scale, shape=())
            amplitude = pm.HalfNormal(f"{term}_sigma", np.float64(50), shape=())
            lengthscale = pm.InverseGamma(
                f"{term}_ell", alpha=np.float64(4), beta=np.float64(30), shape=()
            )

            covariance = amplitude**2 * pm.gp.cov.Matern32(1, ls=lengthscale)
            approximation = pm.gp.HSGP(
                m=[12], L=list(boundary), cov_func=covariance, drop_first=True
            )
            basis, weight_sd = approximation.prior_linearized(times_data - inputs.mean)

            weights = pm.Normal(f"{term}_weights", sigma=weight_sd, dims=dim)
            basis_contribution = pt.dot(basis, weights)
            curve = pm.Deterministic(term, basis_contribution, dims="__obs__")
            mu_value = intercept + curve
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("accel", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestGroupedMaternWithSharedCovariance(ModelComparison):
    # Grouped Matern52 HSGP with shared covariance parameters
    data_fixture = "data_1d_multiple_groups"

    @staticmethod
    def make_bambi_model(data):
        formula = 'y ~ 0 + hsgp(x2, by=fac, m=12, c=1.5, cov="Matern52")'
        return bmb.Model(formula, data, family="gaussian")

    @staticmethod
    def make_pymc_model(data):
        y = data["y"].to_numpy()
        response_scale = y.std()
        inputs = HSGP()
        grouped = inputs(data["x2"], by=data["fac"], m=12, c=1.5, cov="Matern52")
        x = grouped[:, :1]
        groups = grouped[:, 1].astype("int32")
        centered = x - inputs.mean[groups]
        boundaries = [
            1.5 * np.max(np.abs(centered[groups == i]), axis=0)
            for i in range(len(inputs.by_levels))
        ]
        training = centered / inputs.maximum_distance
        term = 'hsgp(x2, by=fac, m=12, c=1.5, cov="Matern52")'
        dims = (f"{term}_weights_dim", f"{term}_by")
        coords = {"__obs__": range(len(y)), dims[0]: range(12), dims[1]: inputs.by_levels}
        model = pm.Model(coords=coords)

        with model:
            x_data = pm.Data(f"{term}_data", x)
            group_data = pm.Data(f"{term}_by_idx", groups, dims="__obs__")
            observed = pm.Data("y_data", y, dims="__obs__")

            amplitude = pm.Exponential(f"{term}_sigma", lam=np.float64(1), shape=())
            lengthscale = pm.InverseGamma(
                f"{term}_ell", alpha=np.float64(3), beta=np.float64(2), shape=()
            )
            standard_weights = pm.Normal(f"{term}_weights_raw", dims=dims)

            covariance = amplitude**2 * pm.gp.cov.Matern52(1, ls=lengthscale)
            scaled_x = (
                x_data - pt.as_tensor_variable(inputs.mean)[group_data]
            ) / inputs.maximum_distance

            bases, weight_sds = [], []
            for i, boundary in enumerate(boundaries):
                approximation = pm.gp.HSGP(m=[12], L=list(boundary), cov_func=covariance)
                _, weight_sd = approximation.prior_linearized(training[groups == i])
                basis, _ = approximation.prior_linearized(scaled_x)
                bases.append(basis)
                weight_sds.append(weight_sd)

            weights_value = standard_weights * pt.stack(weight_sds, axis=1)
            weights = pm.Deterministic(f"{term}_weights", weights_value, dims=dims)
            group_curves = pt.stack(
                [pt.dot(basis, weights[:, i]) for i, basis in enumerate(bases)], axis=1
            )
            curve = pm.Deterministic(
                term, group_curves[pt.arange(scaled_x.shape[0]), group_data], dims="__obs__"
            )
            mu = pm.Deterministic("mu", curve, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("y", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestMultivariateIsotropicHSGP(ModelComparison):
    # Multivariate isotropic HSGP
    # Per-predictor basis sizes from the calling namespace
    data_fixture = "data_2d_single_group"

    @staticmethod
    def make_bambi_model(data):
        basis_size = [6, 8]
        return bmb.Model(
            "outcome ~ 0 + hsgp(x, y, m=basis_size, c=1.5)",
            data,
            family="gaussian",
        )

    @staticmethod
    def make_pymc_model(data):
        outcome = data["outcome"].to_numpy()
        response_scale = outcome.std()
        inputs = HSGP()
        xy = inputs(data["x"], data["y"], m=[6, 8], c=1.5)
        boundary = 1.5 * np.max(np.abs(xy - inputs.mean), axis=0)
        term = "hsgp(x, y, m=basis_size, c=1.5)"
        dim = f"{term}_weights_dim"
        coords = {"__obs__": range(len(outcome)), dim: range(48)}
        model = pm.Model(coords=coords)

        with model:
            xy_data = pm.Data(f"{term}_data", xy)
            observed = pm.Data("outcome_data", outcome, dims="__obs__")

            amplitude = pm.Exponential(f"{term}_sigma", lam=np.float64(1), shape=())
            lengthscale = pm.InverseGamma(
                f"{term}_ell", alpha=np.float64(3), beta=np.float64(2), shape=()
            )
            standard_weights = pm.Normal(f"{term}_weights_raw", dims=dim)

            covariance = amplitude**2 * pm.gp.cov.ExpQuad(2, ls=lengthscale)
            scaled_xy = (xy_data - inputs.mean) / inputs.maximum_distance
            approximation = pm.gp.HSGP(m=[6, 8], L=list(boundary), cov_func=covariance)
            basis, weight_sd = approximation.prior_linearized(scaled_xy)

            weights_value = standard_weights * weight_sd
            weights = pm.Deterministic(f"{term}_weights", weights_value, dims=dim)
            basis_contribution = pt.dot(basis, weights)
            surface = pm.Deterministic(term, basis_contribution, dims="__obs__")
            mu = pm.Deterministic("mu", surface, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("outcome", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestGroupedAnisotropicHSGP(ModelComparison):
    # Grouped anisotropic HSGP with separate covariance parameters
    # Per-predictor basis sizes and per-group boundaries
    data_fixture = "data_2d_multiple_groups"

    @staticmethod
    def make_bambi_model(data):
        formula = (
            "outcome ~ 0 + hsgp(x, y, by=group, m=basis_size, L=bounds, iso=False, share_cov=False)"
        )
        return bmb.Model(
            formula,
            data,
            family="gaussian",
            extra_namespace={
                "basis_size": [5, 7],
                "bounds": [[0.65, 0.8], [0.7, 0.75], [0.8, 0.6]],
            },
        )

    @staticmethod
    def make_pymc_model(data):
        outcome = data["outcome"].to_numpy()
        response_scale = outcome.std()
        boundaries = [[0.65, 0.8], [0.7, 0.75], [0.8, 0.6]]
        inputs = HSGP()
        grouped = inputs(
            data["x"],
            data["y"],
            by=data["group"],
            m=[5, 7],
            L=boundaries,
            iso=False,
            share_cov=False,
        )
        xy = grouped[:, :2]
        groups = grouped[:, 2].astype("int32")
        training = (xy - inputs.mean[groups]) / inputs.maximum_distance
        term = "hsgp(x, y, by=group, m=basis_size, L=bounds, iso=False, share_cov=False)"
        dims = (f"{term}_weights_dim", f"{term}_by")
        variable_dim = f"{term}_var"
        coords = {
            "__obs__": range(len(outcome)),
            dims[0]: range(35),
            dims[1]: inputs.by_levels,
            variable_dim: range(2),
        }
        model = pm.Model(coords=coords)

        with model:
            xy_data = pm.Data(f"{term}_data", xy)
            group_data = pm.Data(f"{term}_by_idx", groups, dims="__obs__")
            observed = pm.Data("outcome_data", outcome, dims="__obs__")

            amplitudes = pm.Exponential(f"{term}_sigma", lam=np.float64(1), dims=dims[1])
            lengthscales = pm.InverseGamma(
                f"{term}_ell", alpha=np.float64(3), beta=np.float64(2), dims=(variable_dim, dims[1])
            )
            standard_weights = pm.Normal(f"{term}_weights_raw", dims=dims)

            scaled_xy = (
                xy_data - pt.as_tensor_variable(inputs.mean)[group_data]
            ) / inputs.maximum_distance

            bases, weight_sds = [], []
            for i, boundary in enumerate(boundaries):
                covariance = amplitudes[i] ** 2 * pm.gp.cov.ExpQuad(2, ls=lengthscales[:, i])
                approximation = pm.gp.HSGP(m=[5, 7], L=boundary, cov_func=covariance)
                _, weight_sd = approximation.prior_linearized(training[groups == i])
                basis, _ = approximation.prior_linearized(scaled_xy)
                bases.append(basis)
                weight_sds.append(weight_sd)

            weights_value = standard_weights * pt.stack(weight_sds, axis=1)
            weights = pm.Deterministic(f"{term}_weights", weights_value, dims=dims)
            group_surfaces = pt.stack(
                [pt.dot(basis, weights[:, i]) for i, basis in enumerate(bases)], axis=1
            )
            surface = pm.Deterministic(
                term, group_surfaces[pt.arange(scaled_xy.shape[0]), group_data], dims="__obs__"
            )
            mu = pm.Deterministic("mu", surface, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("outcome", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestAdditiveHSGPsWithAliases(ModelComparison):
    # Additive global and grouped HSGPs alongside a numeric effect
    # Aliases for multiple HSGP terms
    data_fixture = "data_1d_multiple_groups"

    @staticmethod
    def make_bambi_model(data):
        formula = "y ~ x0 + hsgp(x1, m=6, c=2) + hsgp(x2, by=fac, m=8, c=1.5)"
        model = bmb.Model(formula, data, family="gaussian")
        model.set_alias(
            {"hsgp(x1, m=6, c=2)": "global_curve", "hsgp(x2, by=fac, m=8, c=1.5)": "group_curve"}
        )
        return model

    @staticmethod
    def make_pymc_model(data):
        y = data["y"].to_numpy()
        response_mean, response_scale = y.mean(), y.std()
        x0 = data["x0"].to_numpy()
        means, intercept_scale, (slope_scale,) = gaussian_prior_scales(y, x0)
        global_inputs = HSGP()
        x1 = global_inputs(data["x1"], m=6, c=2)
        global_boundary = 2 * np.max(np.abs(x1 - global_inputs.mean), axis=0)
        group_inputs = HSGP()
        grouped = group_inputs(data["x2"], by=data["fac"], m=8, c=1.5)
        x2 = grouped[:, :1]
        groups = grouped[:, 1].astype("int32")
        centered = x2 - group_inputs.mean[groups]
        group_boundaries = [
            1.5 * np.max(np.abs(centered[groups == i]), axis=0)
            for i in range(len(group_inputs.by_levels))
        ]
        training = centered / group_inputs.maximum_distance
        group_dims = ("group_curve_weights_dim", "group_curve_by")
        coords = {
            "__obs__": range(len(y)),
            "global_curve_weights_dim": range(6),
            group_dims[0]: range(8),
            group_dims[1]: group_inputs.by_levels,
        }
        model = pm.Model(coords=coords)

        with model:
            x0_data = pm.Data("x0_data", x0, dims="__obs__")
            x1_data = pm.Data("global_curve_data", x1)
            x2_data = pm.Data("group_curve_data", x2)
            group_data = pm.Data("group_curve_by_idx", groups, dims="__obs__")
            observed = pm.Data("y_data", y, dims="__obs__")

            slope = pm.Normal("x0", np.float64(0), slope_scale, shape=())
            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * slope[None])
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            global_amplitude = pm.Exponential("global_curve_sigma", lam=np.float64(1), shape=())
            global_lengthscale = pm.InverseGamma(
                "global_curve_ell", alpha=np.float64(3), beta=np.float64(2), shape=()
            )
            global_standard_weights = pm.Normal(
                "global_curve_weights_raw", dims="global_curve_weights_dim"
            )

            group_amplitude = pm.Exponential("group_curve_sigma", lam=np.float64(1), shape=())
            group_lengthscale = pm.InverseGamma(
                "group_curve_ell", alpha=np.float64(3), beta=np.float64(2), shape=()
            )
            group_standard_weights = pm.Normal("group_curve_weights_raw", dims=group_dims)

            centered_x0_data = x0_data[:, None] - means
            linear_mean = intercept + pt.dot(centered_x0_data, slope[None])

            global_covariance = global_amplitude**2 * pm.gp.cov.ExpQuad(1, ls=global_lengthscale)
            scaled_x1 = (x1_data - global_inputs.mean) / global_inputs.maximum_distance
            approximation = pm.gp.HSGP(m=[6], L=list(global_boundary), cov_func=global_covariance)
            basis, weight_sd = approximation.prior_linearized(scaled_x1)
            global_curve_weights_value = global_standard_weights * weight_sd
            global_weights = pm.Deterministic(
                "global_curve_weights", global_curve_weights_value, dims="global_curve_weights_dim"
            )
            basis_contribution = pt.dot(basis, global_weights)
            global_curve = pm.Deterministic("global_curve", basis_contribution, dims="__obs__")

            group_covariance = group_amplitude**2 * pm.gp.cov.ExpQuad(1, ls=group_lengthscale)
            scaled_x2 = (
                x2_data - pt.as_tensor_variable(group_inputs.mean)[group_data]
            ) / group_inputs.maximum_distance

            bases, weight_sds = [], []
            for i, boundary in enumerate(group_boundaries):
                approximation = pm.gp.HSGP(m=[8], L=list(boundary), cov_func=group_covariance)
                _, weight_sd = approximation.prior_linearized(training[groups == i])
                basis, _ = approximation.prior_linearized(scaled_x2)
                bases.append(basis)
                weight_sds.append(weight_sd)

            group_curve_weights_value = group_standard_weights * pt.stack(weight_sds, axis=1)
            group_weights = pm.Deterministic(
                "group_curve_weights", group_curve_weights_value, dims=group_dims
            )
            group_curves = pt.stack(
                [pt.dot(basis, group_weights[:, i]) for i, basis in enumerate(bases)], axis=1
            )
            group_curve = pm.Deterministic(
                "group_curve",
                group_curves[pt.arange(scaled_x2.shape[0]), group_data],
                dims="__obs__",
            )

            mu_value = linear_mean + global_curve + group_curve
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("y", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestHSGPScalePredictor(ModelComparison):
    # HSGP in the scale predictor with a log link
    data_fixture = "mcycle"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("accel ~ bs(times, df=6)", "sigma ~ hsgp(times, m=8, c=2)")
        return bmb.Model(formula, data, family="gaussian")

    @staticmethod
    def make_pymc_model(data):
        accel = data["accel"].to_numpy()
        response_mean = accel.mean()
        mean_basis = BSpline()(data["times"], df=6)
        means, intercept_scale, coefficient_scales = gaussian_prior_scales(accel, *mean_basis.T)
        inputs = HSGP()
        times = inputs(data["times"], m=8, c=2)
        boundary = 2 * np.max(np.abs(times - inputs.mean), axis=0)
        term = "sigma_hsgp(times, m=8, c=2)"
        mean_dim = "bs(times, df=6)_dim"
        scale_dim = f"{term}_weights_dim"
        coords = {"__obs__": range(len(accel)), mean_dim: range(6), scale_dim: range(8)}
        model = pm.Model(coords=coords)

        with model:
            mean_design = pm.Data("bs(times, df=6)_data", mean_basis, dims=("__obs__", mean_dim))
            times_data = pm.Data(f"{term}_data", times)
            observed = pm.Data("accel_data", accel, dims="__obs__")

            mean_coefficients = pm.Normal(
                "bs(times, df=6)", np.zeros(6), coefficient_scales, dims=mean_dim
            )
            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * mean_coefficients)
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            scale_intercept = pm.Normal("sigma_Intercept", np.float64(0), np.float64(1), shape=())
            amplitude = pm.Exponential(f"{term}_sigma", lam=np.float64(1), shape=())
            lengthscale = pm.InverseGamma(
                f"{term}_ell", alpha=np.float64(3), beta=np.float64(2), shape=()
            )
            standard_weights = pm.Normal(f"{term}_weights_raw", dims=scale_dim)

            mean_design = mean_design.reshape((mean_design.shape[0], -1))
            centered_mean_design = mean_design - means
            centered_mean_design_contribution = pt.dot(centered_mean_design, mean_coefficients)
            mu_value = intercept + centered_mean_design_contribution
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            covariance = amplitude**2 * pm.gp.cov.ExpQuad(1, ls=lengthscale)
            scaled_times = (times_data - inputs.mean) / inputs.maximum_distance
            approximation = pm.gp.HSGP(m=[8], L=list(boundary), cov_func=covariance)
            basis, weight_sd = approximation.prior_linearized(scaled_times)
            weights_value = standard_weights * weight_sd
            weights = pm.Deterministic(f"{term}_weights", weights_value, dims=scale_dim)
            basis_contribution = pt.dot(basis, weights)
            curve = pm.Deterministic(term, basis_contribution, dims="__obs__")
            sigma_value = pt.exp(scale_intercept + curve)
            sigma = pm.Deterministic("sigma", sigma_value, dims="__obs__")

            pm.Normal("accel", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestNonlinearCategoricalCoefficients(ModelComparison):
    # Nonlinear expression with categorical parameter formulas
    # Positive priors for nonlinear coefficients
    data_fixture = "puromycin"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula(
            "rate ~ vmax * concentration / (km + concentration)",
            "vmax ~ 0 + state",
            "km ~ 0 + state",
            nlpars=("vmax", "km"),
        )
        priors = {
            "vmax": {"state": bmb.Prior("LogNormal", mu=np.log(180), sigma=0.25)},
            "km": {"state": bmb.Prior("LogNormal", mu=np.log(0.1), sigma=0.4)},
        }
        return bmb.Model(formula, data, family="gaussian", priors=priors)

    @staticmethod
    def make_pymc_model(data):
        rate = data["rate"].to_numpy()
        response_scale = rate.std()
        concentration = data["concentration"].to_numpy()
        states = ["treated", "untreated"]
        indicators = (data["state"].to_numpy()[:, None] == states).astype(float)
        coords = {"__obs__": range(len(rate)), "vmax_state_dim": states, "km_state_dim": states}
        model = pm.Model(coords=coords)
        n_obs = model.dim_lengths["__obs__"]

        with model:
            vmax_data = pm.Data("vmax_state_data", indicators, dims=("__obs__", "vmax_state_dim"))
            km_data = pm.Data("km_state_data", indicators, dims=("__obs__", "km_state_dim"))
            substrate = pm.Data("mu__concentration_data", concentration, dims="__obs__")
            observed = pm.Data("rate_data", rate, dims="__obs__")

            vmax_state = pm.LogNormal(
                "vmax_state", np.full(2, np.log(180)), np.full(2, 0.25), dims="vmax_state_dim"
            )
            km_state = pm.LogNormal(
                "km_state", np.full(2, np.log(0.1)), np.full(2, 0.4), dims="km_state_dim"
            )

            vmax_data_matrix = vmax_data.reshape((vmax_data.shape[0], -1))
            vmax_data_matrix_contribution = pt.dot(vmax_data_matrix, vmax_state)
            vmax = pm.Deterministic("vmax", vmax_data_matrix_contribution, dims="__obs__")
            km_data_matrix = km_data.reshape((km_data.shape[0], -1))
            km_data_matrix_contribution = pt.dot(km_data_matrix, km_state)
            km = pm.Deterministic("km", km_data_matrix_contribution, dims="__obs__")

            curve = vmax * substrate / (km + substrate)
            mu_value = pt.broadcast_to(curve, (n_obs,))
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("rate", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestNonlinearCoefficientWithGroupIntercepts(ModelComparison):
    # Nonlinear coefficient with group-specific intercepts
    # Direct priors for the remaining nonlinear coefficients
    data_fixture = "orange"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula(
            "circumference ~ asym / (1 + exp((xmid - age) / scale))",
            "asym ~ 1 + (1 | tree)",
            nlpars=("asym", "xmid", "scale"),
        )
        priors = {
            "asym": {
                "Intercept": bmb.Prior("Normal", mu=190, sigma=30),
                "1|tree": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=30)),
            },
            "xmid": bmb.Prior("Normal", mu=700, sigma=200),
            "scale": bmb.Prior("LogNormal", mu=np.log(350), sigma=0.4),
            "sigma": bmb.Prior("HalfNormal", sigma=20),
        }
        return bmb.Model(formula, data, family="gaussian", categorical="tree", priors=priors)

    @staticmethod
    def make_pymc_model(data):
        circumference = data["circumference"].to_numpy()
        age = data["age"].to_numpy(dtype=float)
        trees, tree_codes = group_codes(data["tree"])
        coords = {"__obs__": range(len(circumference)), "tree_dim": trees}
        model = pm.Model(coords=coords)
        n_obs = model.dim_lengths["__obs__"]

        with model:
            tree = pm.Data("tree__idx", tree_codes, dims="__obs__")
            age_data = pm.Data("mu__age_data", age, dims="__obs__")
            observed = pm.Data("circumference_data", circumference, dims="__obs__")

            asymptote_mean = pm.Normal("asym_Intercept", np.float64(190), np.float64(30), shape=())
            asymptote_sd = pm.HalfNormal("asym_1|tree_sigma", np.float64(30), shape=())
            offsets = pm.Normal("asym_1|tree_offset", mu=0, sigma=1, dims="tree_dim")
            midpoint = pm.Normal("xmid", np.float64(700), np.float64(200), shape=())
            timescale_mean = np.log(350)
            timescale = pm.LogNormal("scale", timescale_mean, np.float64(0.4), shape=())

            tree_effect_value = offsets * asymptote_sd
            tree_effect = pm.Deterministic("asym_1|tree", tree_effect_value, dims="tree_dim")
            asym_value = asymptote_mean + tree_effect[tree]
            asymptote = pm.Deterministic("asym", asym_value, dims="__obs__")

            curve = asymptote / (1 + pt.exp((midpoint - age_data) / timescale))
            mu_value = pt.broadcast_to(curve, (n_obs,))
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfNormal("sigma", np.float64(20), shape=())

            pm.Normal("circumference", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestNonlinearAndCategoricalCommonEffects(ModelComparison):
    # Nonlinear expression combined with categorical common effects
    # No additive intercept
    data_fixture = "puromycin"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula(
            "rate ~ 0 + nl(vmax * concentration / (km + concentration)) + state",
            nlpars=("vmax", "km"),
        )
        priors = {
            "state": bmb.Prior("HalfNormal", sigma=30),
            "vmax": bmb.Prior("LogNormal", mu=np.log(180), sigma=0.25),
            "km": bmb.Prior("LogNormal", mu=np.log(0.1), sigma=0.4),
        }
        return bmb.Model(formula, data, family="gaussian", priors=priors)

    @staticmethod
    def make_pymc_model(data):
        rate = data["rate"].to_numpy()
        response_scale = rate.std()
        concentration = data["concentration"].to_numpy()
        states = ["treated", "untreated"]
        indicators = (data["state"].to_numpy()[:, None] == states).astype(float)
        coords = {"__obs__": range(len(rate)), "state_dim": states}
        model = pm.Model(coords=coords)
        n_obs = model.dim_lengths["__obs__"]

        with model:
            state_data = pm.Data("state_data", indicators, dims=("__obs__", "state_dim"))
            substrate = pm.Data("mu__concentration_data", concentration, dims="__obs__")
            observed = pm.Data("rate_data", rate, dims="__obs__")

            state = pm.HalfNormal("state", np.full(2, 30.0), dims="state_dim")
            vmax_mean = np.log(180)
            vmax = pm.LogNormal("vmax", vmax_mean, np.float64(0.25), shape=())
            km_mean = np.log(0.1)
            km = pm.LogNormal("km", km_mean, np.float64(0.4), shape=())

            state_data_matrix = state_data.reshape((state_data.shape[0], -1))
            baseline = pt.dot(state_data_matrix, state)
            curve = vmax * substrate / (km + substrate)
            mu_value = baseline + pt.broadcast_to(curve, (n_obs,))
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("rate", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestNonlinearCoefficientWithNumericPredictor(ModelComparison):
    # Nonlinear coefficient with an additive numeric predictor
    # Direct priors for the remaining nonlinear coefficients
    data_fixture = "decay_data"

    @pytest.fixture
    def decay_data(self, data_n100):
        time = np.linspace(0, 5, len(data_n100))
        z = data_n100["y2"].to_numpy()
        noise = 0.3 * data_n100["y1"].to_numpy()
        y = 1 + 0.5 * z + 4 * np.exp(-0.8 * time) + noise
        return pd.DataFrame({"x": time, "z": z, "y": y})

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("y ~ a + b * exp(-k * x)", "a ~ 1 + z", nlpars=("a", "b", "k"))
        priors = {
            "a": {
                "Intercept": bmb.Prior("Normal", mu=1, sigma=1),
                "z": bmb.Prior("Normal", mu=0, sigma=1),
            },
            "b": bmb.Prior("Normal", mu=4, sigma=2),
            "k": bmb.Prior("LogNormal", mu=np.log(0.8), sigma=0.5),
        }
        return bmb.Model(formula, data, family="gaussian", priors=priors)

    @staticmethod
    def make_pymc_model(data):
        y = data["y"].to_numpy()
        response_scale = y.std()
        time = data["x"].to_numpy()
        z = data["z"].to_numpy()
        z_mean = np.array([z.mean()])
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)
        n_obs = model.dim_lengths["__obs__"]

        with model:
            z_data = pm.Data("a_z_data", z, dims="__obs__")
            time_data = pm.Data("mu__x_data", time, dims="__obs__")
            observed = pm.Data("y_data", y, dims="__obs__")

            slope = pm.Normal("a_z", np.float64(0), np.float64(1), shape=())
            intercept = pm.Normal("a_Intercept_centered", np.float64(1), np.float64(1), shape=())
            intercept_adjustment = pt.sum(z_mean * slope[None])
            a_Intercept_value = intercept - intercept_adjustment
            pm.Deterministic("a_Intercept", a_Intercept_value)
            amplitude = pm.Normal("b", np.float64(4), np.float64(2), shape=())
            decay_mean = np.log(0.8)
            decay = pm.LogNormal("k", decay_mean, np.float64(0.5), shape=())

            centered_z_data = z_data[:, None] - z_mean
            centered_z_data_contribution = pt.dot(centered_z_data, slope[None])
            a_value = intercept + centered_z_data_contribution
            baseline = pm.Deterministic("a", a_value, dims="__obs__")
            curve = baseline + amplitude * pt.exp(-decay * time_data)
            mu_value = pt.broadcast_to(curve, (n_obs,))
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("y", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestNonlinearScaleDependingOnMean(ModelComparison):
    # Nonlinear scale expression depending on the modeled mean
    # Positive coefficient priors and log scale link
    data_fixture = "calibration_data"

    @pytest.fixture
    def calibration_data(self, data_n100):
        x = data_n100["y2"].to_numpy()
        signal = 5 + 1.25 * x
        noise_scale = np.hypot(0.4, 0.15 * signal)
        y = signal + noise_scale * data_n100["y1"].to_numpy()
        return pd.DataFrame({"x": x, "y": y})

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula(
            "y ~ x", "sigma ~ 0.5 * log(s0**2 + (cv * mu)**2)", nlpars=("s0", "cv")
        )
        priors = {
            "s0": bmb.Prior("HalfNormal", sigma=1),
            "cv": bmb.Prior("HalfNormal", sigma=0.3),
        }
        return bmb.Model(
            formula, data, family="gaussian", link={"mu": "identity", "sigma": "log"}, priors=priors
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["y"].to_numpy()
        response_mean = y.mean()
        x = data["x"].to_numpy()
        means, intercept_scale, (slope_scale,) = gaussian_prior_scales(y, x)
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)
        n_obs = model.dim_lengths["__obs__"]

        with model:
            x_data = pm.Data("x_data", x, dims="__obs__")
            observed = pm.Data("y_data", y, dims="__obs__")

            slope = pm.Normal("x", np.float64(0), slope_scale, shape=())
            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * slope[None])
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)
            noise_floor = pm.HalfNormal("s0", np.float64(1), shape=())
            relative_noise = pm.HalfNormal("cv", np.float64(0.3), shape=())

            centered_x_data = x_data[:, None] - means
            centered_x_data_contribution = pt.dot(centered_x_data, slope[None])
            mu_value = intercept + centered_x_data_contribution
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            log_sigma = 0.5 * pt.log(noise_floor**2 + (relative_noise * mu) ** 2)
            sigma_value = pt.exp(pt.broadcast_to(log_sigma, (n_obs,)))
            sigma = pm.Deterministic("sigma", sigma_value, dims="__obs__")

            pm.Normal("y", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestNonlinearScaleWithSplineMean(ModelComparison):
    # Nonlinear scale expression with its own coefficients
    # Spline mean and log scale link
    data_fixture = "mcycle"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula(
            "accel ~ bs(times, df=6)",
            "sigma ~ log(s0 + a * exp(-times / tau))",
            nlpars=("s0", "a", "tau"),
        )
        priors = {
            "s0": bmb.Prior("HalfNormal", sigma=20),
            "a": bmb.Prior("HalfNormal", sigma=60),
            "tau": bmb.Prior("LogNormal", mu=np.log(15), sigma=0.5),
        }
        return bmb.Model(formula, data, family="gaussian", priors=priors)

    @staticmethod
    def make_pymc_model(data):
        accel = data["accel"].to_numpy()
        response_mean = accel.mean()
        times = data["times"].to_numpy()
        basis = BSpline()(times, df=6)
        means, intercept_scale, coefficient_scales = gaussian_prior_scales(accel, *basis.T)
        dim = "bs(times, df=6)_dim"
        coords = {"__obs__": range(len(accel)), dim: range(6)}
        model = pm.Model(coords=coords)
        n_obs = model.dim_lengths["__obs__"]

        with model:
            design = pm.Data("bs(times, df=6)_data", basis, dims=("__obs__", dim))
            time_data = pm.Data("sigma__times_data", times, dims="__obs__")
            observed = pm.Data("accel_data", accel, dims="__obs__")

            coefficients = pm.Normal("bs(times, df=6)", np.zeros(6), coefficient_scales, dims=dim)
            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * coefficients)
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)
            noise_floor = pm.HalfNormal("s0", np.float64(20), shape=())
            amplitude = pm.HalfNormal("a", np.float64(60), shape=())
            timescale_mean = np.log(15)
            timescale = pm.LogNormal("tau", timescale_mean, np.float64(0.5), shape=())

            design = design.reshape((design.shape[0], -1))
            centered_design = design - means
            centered_design_contribution = pt.dot(centered_design, coefficients)
            mu_value = intercept + centered_design_contribution
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            log_sigma = pt.log(noise_floor + amplitude * pt.exp(-time_data / timescale))
            sigma_value = pt.exp(pt.broadcast_to(log_sigma, (n_obs,)))
            sigma = pm.Deterministic("sigma", sigma_value, dims="__obs__")

            pm.Normal("accel", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestCensoredResponse(ModelComparison):
    # Left, right and uncensored observations in the same likelihood
    data_fixture = "sensor_readings"

    @pytest.fixture
    def sensor_readings(self, mcycle):
        accel = mcycle["accel"]
        lower, upper = -80, 30
        status = np.select([accel < lower, accel > upper], ["left", "right"], default="none")
        return mcycle.assign(accel=accel.clip(lower, upper), status=status)

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("censored(accel, status) ~ 1", data, family="gaussian")

    @staticmethod
    def make_pymc_model(data):
        accel, status = censored(data["accel"], data["status"]).T
        response_mean, response_scale = accel.mean(), accel.std()
        intercept_scale = 2.5 * response_scale
        coords = {"__obs__": range(len(accel))}
        model = pm.Model(coords=coords)
        n_obs = model.dim_lengths["__obs__"]

        with model:
            readings = pm.Data("accel_data", accel, dims="__obs__")
            codes = pm.Data("status_data", status, dims="__obs__")

            intercept = pm.Normal("Intercept", response_mean, intercept_scale, shape=())

            mu_value = pt.broadcast_to(intercept[None], (n_obs,))
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())
            lower = pt.switch(pt.eq(codes, -1), readings, -np.inf)
            upper = pt.switch(pt.eq(codes, 1), readings, np.inf)

            pm.Censored(
                "accel",
                pm.Normal.dist(mu, sigma),
                lower=lower,
                upper=upper,
                observed=readings,
                dims="__obs__",
            )

        return model


class TestTwoSidedTruncatedResponse(ModelComparison):
    # Two-sided response truncation with explicit bounds
    data_fixture = "included_bmi"

    @pytest.fixture
    def included_bmi(self, bmi):
        lower, upper = 15.0, 35.0
        included = bmi["bmi"].between(lower, upper)
        return bmi.loc[included].assign(lb=lower, ub=upper)

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("truncated(bmi, lb, ub) ~ age", data, family="gaussian")

    @staticmethod
    def make_pymc_model(data):
        bmi = data["bmi"].to_numpy()
        response_mean, response_scale = bmi.mean(), bmi.std()
        age = data["age"].to_numpy()
        lower = data["lb"].to_numpy()
        upper = data["ub"].to_numpy()
        means, intercept_scale, (slope_scale,) = gaussian_prior_scales(bmi, age)
        coords = {"__obs__": range(len(bmi))}
        model = pm.Model(coords=coords)

        with model:
            age_data = pm.Data("age_data", age, dims="__obs__")
            observed = pm.Data("bmi_data", bmi, dims="__obs__")
            lb = pm.Data("lb_data", lower, dims="__obs__")
            ub = pm.Data("ub_data", upper, dims="__obs__")

            slope = pm.Normal("age", np.float64(0), slope_scale, shape=())
            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * slope[None])
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            centered_age_data = age_data[:, None] - means
            centered_age_data_contribution = pt.dot(centered_age_data, slope[None])
            mu_value = intercept + centered_age_data_contribution
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Truncated(
                "bmi",
                pm.Normal.dist(mu, sigma),
                lower=lb,
                upper=ub,
                observed=observed,
                dims="__obs__",
            )

        return model


class TestConstrainedResponse(ModelComparison):
    # Constrained response with fixed lower and upper bounds
    data_fixture = "body_fat"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("constrained(siri, 0, 100) ~ abdomen", data, family="gaussian")

    @staticmethod
    def make_pymc_model(data):
        siri = data["siri"].to_numpy()
        response_mean, response_scale = siri.mean(), siri.std()
        abdomen = data["abdomen"].to_numpy()
        means, intercept_scale, (slope_scale,) = gaussian_prior_scales(siri, abdomen)
        coords = {"__obs__": range(len(siri))}
        model = pm.Model(coords=coords)

        with model:
            abdomen_data = pm.Data("abdomen_data", abdomen, dims="__obs__")
            observed = pm.Data("siri_data", siri, dims="__obs__")

            slope = pm.Normal("abdomen", np.float64(0), slope_scale, shape=())
            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * slope[None])
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            centered_abdomen_data = abdomen_data[:, None] - means
            centered_abdomen_data_contribution = pt.dot(centered_abdomen_data, slope[None])
            mu_value = intercept + centered_abdomen_data_contribution
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Truncated(
                "siri",
                pm.Normal.dist(mu, sigma),
                lower=0.0,
                upper=100.0,
                observed=observed,
                dims="__obs__",
            )

        return model


class TestFrequencyWeightedResponse(ModelComparison):
    # Frequency-weighted Gaussian likelihood
    # Per-observation weights in the symbolic logp
    data_fixture = "repeated_measurements"

    @pytest.fixture
    def repeated_measurements(self, data_n100):
        return data_n100.assign(reps=data_n100["n1"] + 1)

    @staticmethod
    def make_bambi_model(data):
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=2),
            "y2": bmb.Prior("Normal", mu=0, sigma=1),
            "sigma": bmb.Prior("HalfNormal", sigma=1),
        }
        return bmb.Model("weighted(y1, reps) ~ y2", data, family="gaussian", priors=priors)

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        reps = data["reps"].to_numpy(dtype=float)
        means = np.array([x.mean()])
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        def normal_draw(mu, sigma, _weights, size):
            return pm.Normal.dist(mu, sigma, size=size)

        def weighted_logp(value, mu, sigma, weights):
            return weights * pm.logp(pm.Normal.dist(mu, sigma), value)

        with model:
            x_data = pm.Data("y2_data", x, dims="__obs__")
            observed = pm.Data("y1_data", y, dims="__obs__")
            weights = pm.Data("reps_data", reps, dims="__obs__")

            slope = pm.Normal("y2", np.float64(0), np.float64(1), shape=())
            intercept = pm.Normal("Intercept_centered", np.float64(0), np.float64(2), shape=())
            intercept_adjustment = pt.sum(means * slope[None])
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            centered_x_data = x_data[:, None] - means
            centered_x_data_contribution = pt.dot(centered_x_data, slope[None])
            mu_value = intercept + centered_x_data_contribution
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfNormal("sigma", np.float64(1), shape=())

            pm.CustomDist(
                "y1",
                mu,
                sigma,
                weights,
                dist=normal_draw,
                logp=weighted_logp,
                observed=observed,
                dims="__obs__",
            )

        return model


class TestOrderedSlopesPotentialWithAlias(ModelComparison):
    # Full categorical-by-numeric interaction without an intercept
    # Potential imposing ordered coefficients through an alias
    data_fixture = "data_n100"

    @staticmethod
    def make_bambi_model(data):
        term = "C(cat2):y2"
        priors = {term: bmb.Prior("Normal", mu=np.array([-0.25, 0.25]), sigma=1)}
        potentials = [("slopes", lambda slopes: bmb.math.switch(slopes[1] > slopes[0], 0, -np.inf))]
        model = bmb.Model(
            f"y1 ~ 0 + {term}", data, family="gaussian", priors=priors, potentials=potentials
        )
        model.set_alias({term: "slopes"})
        return model

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        response_scale = y.std()
        x = data["y2"].to_numpy()
        configurations = ["a", "b"]
        indicators = data["cat2"].to_numpy()[:, None] == configurations
        design = x[:, None] * indicators
        dim = "C(cat2)_dim"
        coords = {"__obs__": range(len(y)), dim: configurations}
        model = pm.Model(coords=coords)

        with model:
            x_data = pm.Data("slopes_data", design, dims=("__obs__", dim))
            observed = pm.Data("y1_data", y, dims="__obs__")

            slopes = pm.Normal("slopes", np.array([-0.25, 0.25]), np.ones(2), dims=dim)

            x_data_matrix = x_data.reshape((x_data.shape[0], -1))
            x_data_matrix_contribution = pt.dot(x_data_matrix, slopes)
            mu = pm.Deterministic("mu", x_data_matrix_contribution, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("y1", mu, sigma, observed=observed, dims="__obs__")
            pm.Potential("pot_0", pt.switch(slopes[1] > slopes[0], 0, -np.inf))

        return model


class TestAdditiveOffset(ModelComparison):
    # Known additive offset with a fixed coefficient of one
    data_fixture = "corrected_measurements"

    @pytest.fixture
    def corrected_measurements(self, data_n100):
        return data_n100.assign(correction=0.2 * data_n100["y3"])

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("y1 ~ y2 + offset(correction)", data, family="gaussian")

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        response_mean, response_scale = y.mean(), y.std()
        x = data["y2"].to_numpy()
        correction = data["correction"].to_numpy()
        means, intercept_scale, (slope_scale,) = gaussian_prior_scales(y, x)
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            x_data = pm.Data("y2_data", x, dims="__obs__")
            offset = pm.Data("offset(correction)_data", correction, dims="__obs__")
            observed = pm.Data("y1_data", y, dims="__obs__")

            slope = pm.Normal("y2", np.float64(0), slope_scale, shape=())
            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * slope[None])
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            centered_x_data = x_data[:, None] - means
            baseline = intercept + pt.dot(centered_x_data, slope[None])
            mu_value = baseline + offset
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("y1", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestMissingDataAcrossPredictors(ModelComparison):
    # Joint missing-value removal across response, mean and scale predictors
    # Group-specific effects after row alignment
    data_fixture = "rrr_long"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("value ~ condition + age + (1 | uid)", "sigma ~ gender")
        return bmb.Model(formula, data, family="gaussian", dropna=True)

    @staticmethod
    def make_pymc_model(data):
        complete = data.dropna(subset=["value", "condition", "age", "uid", "gender"])
        y = complete["value"].to_numpy()
        response_mean = y.mean()
        condition = complete["condition"].to_numpy()
        age = complete["age"].to_numpy()
        gender = complete["gender"].to_numpy()
        gender_mean = np.array([gender.mean()])
        means, intercept_scale, scales = gaussian_prior_scales(y, condition, age)
        participants, participant_codes = group_codes(complete["uid"])
        coords = {"__obs__": range(len(y)), "uid_dim": participants}
        model = pm.Model(coords=coords)

        with model:
            condition_data = pm.Data("condition_data", condition, dims="__obs__")
            age_data = pm.Data("age_data", age, dims="__obs__")
            participant = pm.Data("uid__idx", participant_codes, dims="__obs__")
            gender_data = pm.Data("sigma_gender_data", gender, dims="__obs__")
            observed = pm.Data("value_data", y, dims="__obs__")

            beta_condition = pm.Normal("condition", np.float64(0), scales[0], shape=())
            beta_age = pm.Normal("age", np.float64(0), scales[1], shape=())

            design = pt.stack([condition_data, age_data], axis=1)
            coefficients = pt.concatenate([beta_condition[None], beta_age[None]])

            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * coefficients)
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            participant_sd = pm.HalfNormal("1|uid_sigma", intercept_scale, shape=())
            offsets = pm.Normal("1|uid_offset", mu=0, sigma=1, dims="uid_dim")

            beta_gender = pm.Normal("sigma_gender", np.float64(0), np.float64(1), shape=())
            scale_intercept = pm.Normal(
                "sigma_Intercept_centered", np.float64(0), np.float64(1), shape=()
            )
            intercept_adjustment_2 = pt.sum(gender_mean * beta_gender[None])
            scale_intercept_value = scale_intercept - intercept_adjustment_2
            pm.Deterministic("sigma_Intercept", scale_intercept_value)

            individual_effect_value = offsets * participant_sd
            individual_effect = pm.Deterministic("1|uid", individual_effect_value, dims="uid_dim")
            centered_design = design - means
            common_effect = intercept + pt.dot(centered_design, coefficients)
            mu_value = common_effect + individual_effect[participant]
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            centered_gender_data = gender_data[:, None] - gender_mean
            log_sigma = scale_intercept + pt.dot(centered_gender_data, beta_gender[None])
            sigma_value = pt.exp(log_sigma)
            sigma = pm.Deterministic("sigma", sigma_value, dims="__obs__")

            pm.Normal("value", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestLogScaleOffset(ModelComparison):
    # Offset in the log scale predictor
    data_fixture = "replicate_averages"

    @pytest.fixture
    def replicate_averages(self, data_n100):
        return data_n100.assign(log_rel_sd=-0.5 * np.log(data_n100["n1"] + 1))

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("y1 ~ y2", "sigma ~ 1 + offset(log_rel_sd)")
        return bmb.Model(formula, data, family="gaussian")

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        response_mean = y.mean()
        x = data["y2"].to_numpy()
        log_rel_sd = data["log_rel_sd"].to_numpy()
        means, intercept_scale, (slope_scale,) = gaussian_prior_scales(y, x)
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            x_data = pm.Data("y2_data", x, dims="__obs__")
            offset = pm.Data("sigma_offset(log_rel_sd)_data", log_rel_sd, dims="__obs__")
            observed = pm.Data("y1_data", y, dims="__obs__")

            slope = pm.Normal("y2", np.float64(0), slope_scale, shape=())
            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * slope[None])
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)
            scale_intercept = pm.Normal("sigma_Intercept", np.float64(0), np.float64(1), shape=())

            centered_x_data = x_data[:, None] - means
            centered_x_data_contribution = pt.dot(centered_x_data, slope[None])
            mu_value = intercept + centered_x_data_contribution
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma_value = pt.exp(scale_intercept + offset)
            sigma = pm.Deterministic("sigma", sigma_value, dims="__obs__")

            pm.Normal("y1", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestPerObservationTruncationBounds(ModelComparison):
    # One-sided truncation with per-observation lower bounds
    data_fixture = "retained_measurements"

    @pytest.fixture
    def retained_measurements(self, data_n100):
        lower_limit = np.where(data_n100["cat2"] == "a", -0.5, 0.0)
        return data_n100.assign(lower_limit=lower_limit).loc[lambda df: df["y1"] >= lower_limit]

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("truncated(y1, lb=lower_limit) ~ y2 + cat2", data, family="gaussian")

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        response_mean, response_scale = y.mean(), y.std()
        x = data["y2"].to_numpy()
        contrast = (data["cat2"] == "b").to_numpy(dtype=float)
        lower_limit = data["lower_limit"].to_numpy()
        means, intercept_scale, scales = gaussian_prior_scales(y, x, contrast)
        coords = {"__obs__": range(len(y)), "cat2_dim_reduced": ["b"]}
        model = pm.Model(coords=coords)

        with model:
            x_data = pm.Data("y2_data", x, dims="__obs__")
            contrast_data = pm.Data(
                "cat2_data", contrast[:, None], dims=("__obs__", "cat2_dim_reduced")
            )
            observed = pm.Data("y1_data", y, dims="__obs__")
            lb = pm.Data("lower_limit_data", lower_limit, dims="__obs__")

            beta_x = pm.Normal("y2", np.float64(0), scales[0], shape=())
            beta_contrast = pm.Normal("cat2", np.zeros(1), scales[1:2], dims="cat2_dim_reduced")

            design = pt.concatenate([x_data[:, None], contrast_data], axis=1)
            coefficients = pt.concatenate([beta_x[None], beta_contrast])

            intercept = pm.Normal("Intercept_centered", response_mean, intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * coefficients)
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            centered_design = design - means
            centered_design_contribution = pt.dot(centered_design, coefficients)
            mu_value = intercept + centered_design_contribution
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Truncated(
                "y1",
                pm.Normal.dist(mu, sigma),
                lower=lb,
                upper=None,
                observed=observed,
                dims="__obs__",
            )

        return model


class TestHorseshoeMulticolumnPrior(ModelComparison):
    # Joint Horseshoe prior over a multicolumn transformed term
    data_fixture = "diabetes"

    @staticmethod
    def make_bambi_model(data):
        term = "c(scale(BMI), scale(BP), scale(S1), scale(S2), scale(S3), scale(S4), scale(S5), scale(S6))"
        return bmb.Model(
            f"Y ~ {term}", data, family="gaussian", priors={term: bmb.Prior("Horseshoe")}
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["Y"].to_numpy()
        response_mean, response_scale = y.mean(), y.std()
        columns = ["BMI", "BP", "S1", "S2", "S3", "S4", "S5", "S6"]
        design_values = np.column_stack([Scale()(data[column]).to_numpy() for column in columns])
        means = design_values.mean(axis=0)
        term = "c(scale(BMI), scale(BP), scale(S1), scale(S2), scale(S3), scale(S4), scale(S5), scale(S6))"
        dim = f"{term}_dim"
        coords = {"__obs__": range(len(y)), dim: range(8)}
        model = pm.Model(coords=coords)

        with model:
            design = pm.Data(f"{term}_data", design_values, dims=("__obs__", dim))
            observed = pm.Data("Y_data", y, dims="__obs__")

            global_scale = pm.HalfStudentT(f"{term}_tau", nu=3)
            local_scales = pm.HalfStudentT(f"{term}_lam", nu=1, dims=dim)
            standard_coefficients = pm.Normal(f"{term}_raw", 0, 1, dims=dim)

            coefficients_value = standard_coefficients * global_scale * local_scales
            coefficients = pm.Deterministic(term, coefficients_value, dims=dim)

            intercept = pm.Normal(
                "Intercept_centered", response_mean, 2.5 * response_scale, shape=()
            )
            intercept_adjustment = pt.sum(means * coefficients)
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            centered_design = design - means
            centered_design_contribution = pt.dot(centered_design, coefficients)
            mu_value = intercept + centered_design_contribution
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("Y", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestCustomLikelihoodWithKnownVariance(ModelComparison):
    # Custom Gaussian likelihood with known and estimated variance components
    data_fixture = "measurements_with_known_error"

    @pytest.fixture
    def measurements_with_known_error(self, data_n100):
        return data_n100.assign(known_sd=1 / np.sqrt(data_n100["n1"] + 1))

    @staticmethod
    def make_bambi_model(data):
        known_sd = data["known_sd"].to_numpy()

        def calibrated_normal(name, mu, sigma, **kwargs):
            return pm.Normal(name, mu=mu, sigma=pt.sqrt(sigma**2 + known_sd**2), **kwargs)

        likelihood = bmb.Likelihood(
            "CalibratedNormal", params=["mu", "sigma"], parent="mu", dist=calibrated_normal
        )
        family = bmb.Family("gaussian_with_known_error", likelihood, "identity")
        priors = {"sigma": bmb.Prior("HalfNormal", sigma=1)}
        return bmb.Model("y1 ~ y2", data, family=family, priors=priors)

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        known_sd = data["known_sd"].to_numpy()
        # Custom families get unit response statistics when scaling the default priors.
        means, intercept_scale, (slope_scale,) = gaussian_prior_scales(np.array([-1.0, 1.0]), x)
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            x_data = pm.Data("y2_data", x, dims="__obs__")
            observed = pm.Data("y1_data", y, dims="__obs__")

            slope = pm.Normal("y2", np.float64(0), slope_scale, shape=())
            intercept = pm.Normal("Intercept_centered", np.float64(0), intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * slope[None])
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            centered_x_data = x_data[:, None] - means
            centered_x_data_contribution = pt.dot(centered_x_data, slope[None])
            mu_value = intercept + centered_x_data_contribution
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfNormal("sigma", np.float64(1), shape=())

            pm.Normal("y1", mu, pt.sqrt(sigma**2 + known_sd**2), observed=observed, dims="__obs__")

        return model


class TestBoundedMeanLink(ModelComparison):
    # Custom inverse link mapping the mean predictor to a bounded interval
    data_fixture = "mtcars"

    @staticmethod
    def make_bambi_model(data):
        link = bmb.Link("bounded_mean", inverse_link=lambda eta: 10 + 30 * pt.sigmoid(eta))
        likelihood = bmb.Likelihood("Normal", params=["mu", "sigma"], parent="mu")
        family = bmb.Family("bounded_mean_gaussian", likelihood, link)
        priors = {"sigma": bmb.Prior("HalfNormal", sigma=1)}
        return bmb.Model("mpg ~ hp + wt", data, family=family, priors=priors)

    @staticmethod
    def make_pymc_model(data):
        y = data["mpg"].to_numpy()
        hp = data["hp"].to_numpy(dtype=float)
        wt = data["wt"].to_numpy()
        # Custom families get unit response statistics when scaling the default priors.
        means, intercept_scale, scales = gaussian_prior_scales(np.array([-1.0, 1.0]), hp, wt)
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            hp_data = pm.Data("hp_data", hp, dims="__obs__")
            wt_data = pm.Data("wt_data", wt, dims="__obs__")
            observed = pm.Data("mpg_data", y, dims="__obs__")

            beta_hp = pm.Normal("hp", np.float64(0), scales[0], shape=())
            beta_wt = pm.Normal("wt", np.float64(0), scales[1], shape=())

            design = pt.stack([hp_data, wt_data], axis=1)
            coefficients = pt.concatenate([beta_hp[None], beta_wt[None]])

            intercept = pm.Normal("Intercept_centered", np.float64(0), intercept_scale, shape=())
            intercept_adjustment = pt.sum(means * coefficients)
            intercept_value = intercept - intercept_adjustment
            pm.Deterministic("Intercept", intercept_value)

            centered_design = design - means
            eta = intercept + pt.dot(centered_design, coefficients)
            mu_value = 10 + 30 * pt.sigmoid(eta)
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfNormal("sigma", np.float64(1), shape=())

            pm.Normal("mpg", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestChainedNonlinearCoefficients(ModelComparison):
    # Chained nonlinear coefficients shared by mean and scale predictors
    data_fixture = "decay_signal_data"

    @pytest.fixture
    def decay_signal_data(self, data_n100):
        time = np.linspace(0, 3, len(data_n100))
        y = 0.5 + 2 * np.exp(-0.8 * time) + 0.2 * data_n100["y1"].to_numpy()
        return pd.DataFrame({"time": time, "y": y})

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula(
            "y ~ baseline + signal",
            "sigma ~ log(s0 + cv * signal)",
            "drive ~ k * time",
            "signal ~ amplitude * exp(-drive)",
            nlpars=("baseline", "signal", "s0", "cv", "drive", "k", "amplitude"),
        )
        priors = {
            "baseline": bmb.Prior("Normal", mu=0, sigma=1),
            "s0": bmb.Prior("HalfNormal", sigma=1),
            "cv": bmb.Prior("HalfNormal", sigma=1),
            "k": bmb.Prior("HalfNormal", sigma=1),
            "amplitude": bmb.Prior("HalfNormal", sigma=1),
        }
        return bmb.Model(formula, data, family="gaussian", priors=priors)

    @staticmethod
    def make_pymc_model(data):
        y = data["y"].to_numpy()
        time = data["time"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)
        n_obs = model.dim_lengths["__obs__"]

        with model:
            time_data = pm.Data("drive__time_data", time, dims="__obs__")
            observed = pm.Data("y_data", y, dims="__obs__")

            baseline = pm.Normal("baseline", np.float64(0), np.float64(1), shape=())
            amplitude = pm.HalfNormal("amplitude", np.float64(1), shape=())
            rate = pm.HalfNormal("k", np.float64(1), shape=())
            noise_floor = pm.HalfNormal("s0", np.float64(1), shape=())
            relative_noise = pm.HalfNormal("cv", np.float64(1), shape=())

            drive_value = rate * time_data
            drive = pm.Deterministic("drive", drive_value, dims="__obs__")
            signal_value = amplitude * pt.exp(-drive)
            signal = pm.Deterministic("signal", signal_value, dims="__obs__")
            mu_value = pt.broadcast_to(baseline + signal, (n_obs,))
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            log_sigma = pt.log(noise_floor + relative_noise * signal)
            sigma_value = pt.exp(pt.broadcast_to(log_sigma, (n_obs,)))
            sigma = pm.Deterministic("sigma", sigma_value, dims="__obs__")

            pm.Normal("y", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestFullCategoricalInteractionSlopes(ModelComparison):
    # Numeric slopes for all combinations of two categorical factors
    # Full categorical axes without an intercept
    data_fixture = "mtcars"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("mpg ~ 0 + C(am):C(vs):hp", data, family="gaussian")

    @staticmethod
    def make_pymc_model(data):
        y = data["mpg"].to_numpy()
        response_scale = y.std()
        hp = data["hp"].to_numpy(dtype=float)
        transmissions, engines = ["0", "1"], ["0", "1"]
        transmission_indicators = data["am"].astype(str).to_numpy()[:, None] == transmissions
        engine_indicators = data["vs"].astype(str).to_numpy()[:, None] == engines
        slopes_design = (
            transmission_indicators[:, :, None] * engine_indicators[:, None, :] * hp[:, None, None]
        )
        slope_scales = np.array(
            [
                2.5 * response_scale * (1 / column.std())
                for column in slopes_design.reshape((-1, 4)).T
            ]
        ).reshape(2, 2)
        dims = ("C(am)_dim", "C(vs)_dim")
        coords = {"__obs__": range(len(y)), dims[0]: transmissions, dims[1]: engines}
        model = pm.Model(coords=coords)

        with model:
            design = pm.Data("C(am):C(vs):hp_data", slopes_design, dims=("__obs__", *dims))
            observed = pm.Data("mpg_data", y, dims="__obs__")

            slopes = pm.Normal("C(am):C(vs):hp", np.zeros((2, 2)), slope_scales, dims=dims)

            design_matrix = design.reshape((design.shape[0], -1))
            slopes_vector = slopes.flatten()
            design_matrix_contribution = pt.dot(design_matrix, slopes_vector)
            mu = pm.Deterministic("mu", design_matrix_contribution, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("mpg", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestGroupedHSGPWithFixedCovariance(ModelComparison):
    # Grouped HSGP with fixed covariance parameters
    data_fixture = "data_2d_multiple_groups"

    @staticmethod
    def make_bambi_model(data):
        term = "hsgp(x, y, by=group, c=1.5, m=6, share_cov=False)"
        priors = {term: {"sigma": 1.5, "ell": 2.0}}
        return bmb.Model(f"outcome ~ 0 + {term}", data, family="gaussian", priors=priors)

    @staticmethod
    def make_pymc_model(data):
        outcome = data["outcome"].to_numpy()
        response_scale = outcome.std()
        inputs = HSGP()
        grouped = inputs(data["x"], data["y"], by=data["group"], m=6, c=1.5, share_cov=False)
        xy = grouped[:, :2]
        groups = grouped[:, 2].astype("int32")
        centered = xy - inputs.mean[groups]
        boundaries = [
            1.5 * np.max(np.abs(centered[groups == i]), axis=0)
            for i in range(len(inputs.by_levels))
        ]
        term = "hsgp(x, y, by=group, c=1.5, m=6, share_cov=False)"
        dims = (f"{term}_weights_dim", f"{term}_by")
        coords = {"__obs__": range(len(outcome)), dims[0]: range(36), dims[1]: inputs.by_levels}
        model = pm.Model(coords=coords)

        with model:
            xy_data = pm.Data(f"{term}_data", xy)
            group_data = pm.Data(f"{term}_by_idx", groups, dims="__obs__")
            observed = pm.Data("outcome_data", outcome, dims="__obs__")

            standard_weights = pm.Normal(f"{term}_weights_raw", dims=dims)

            # Fixed covariance parameters mean Bambi does not rescale the inputs.
            covariance = 1.5**2 * pm.gp.cov.ExpQuad(2, ls=2.0)
            centered_xy = xy_data - pt.as_tensor_variable(inputs.mean)[group_data]

            bases, weight_sds = [], []
            for i, boundary in enumerate(boundaries):
                approximation = pm.gp.HSGP(m=[6, 6], L=list(boundary), cov_func=covariance)
                _, weight_sd = approximation.prior_linearized(centered[groups == i])
                basis, _ = approximation.prior_linearized(centered_xy)
                bases.append(basis)
                weight_sds.append(weight_sd)

            weights_value = standard_weights * pt.stack(weight_sds, axis=1)
            weights = pm.Deterministic(f"{term}_weights", weights_value, dims=dims)
            group_surfaces = pt.stack(
                [pt.dot(basis, weights[:, i]) for i, basis in enumerate(bases)], axis=1
            )
            surface = pm.Deterministic(
                term, group_surfaces[pt.arange(centered_xy.shape[0]), group_data], dims="__obs__"
            )
            mu = pm.Deterministic("mu", surface, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("outcome", mu, sigma, observed=observed, dims="__obs__")

        return model


class TestWeightedNonlinearCurveWithMissingValue(ModelComparison):
    # Weighted nonlinear response with dropna=True
    # Aligned response, weights and nonlinear inputs
    data_fixture = "weighted_curve_data"

    @pytest.fixture
    def weighted_curve_data(self, data_n100):
        data = data_n100.rename(columns={"y1": "y", "y2": "x", "y3": "z"})
        data = data.assign(w=data["n1"] + 1.0)[["y", "x", "z", "w"]]
        data.loc[0, "z"] = np.nan
        return data

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("weighted(y, w) ~ a + b * x", "a ~ 1 + z", nlpars=("a", "b"))
        priors = {
            "a": {
                "Intercept": bmb.Prior("Normal", mu=0, sigma=2),
                "z": bmb.Prior("Normal", mu=0, sigma=2),
            },
            "b": bmb.Prior("Normal", mu=0, sigma=2),
            "sigma": bmb.Prior("HalfNormal", sigma=1),
        }
        return bmb.Model(
            formula, data, family="gaussian", priors=priors, center_predictors=False, dropna=True
        )

    @staticmethod
    def make_pymc_model(data):
        complete = data.dropna()
        y = complete["y"].to_numpy()
        x = complete["x"].to_numpy()
        z = complete["z"].to_numpy()
        weights = complete["w"].to_numpy(dtype=float)
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)
        n_obs = model.dim_lengths["__obs__"]

        def normal_draw(mu, sigma, _weights, size):
            return pm.Normal.dist(mu, sigma, size=size)

        def weighted_logp(value, mu, sigma, weights):
            return weights * pm.logp(pm.Normal.dist(mu, sigma), value)

        with model:
            z_data = pm.Data("a_z_data", z, dims="__obs__")
            x_data = pm.Data("mu__x_data", x, dims="__obs__")
            observed = pm.Data("y_data", y, dims="__obs__")
            weights_data = pm.Data("w_data", weights, dims="__obs__")

            slope = pm.Normal("a_z", np.float64(0), np.float64(2), shape=())
            intercept = pm.Normal("a_Intercept", np.float64(0), np.float64(2), shape=())
            b = pm.Normal("b", np.float64(0), np.float64(2), shape=())

            # Bambi adds the empty additive predictor of the nonlinear parameter.
            a_value = intercept + z_data * slope + 0
            a = pm.Deterministic("a", a_value, dims="__obs__")
            mu_value = pt.broadcast_to(a + b * x_data, (n_obs,))
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfNormal("sigma", np.float64(1), shape=())

            pm.CustomDist(
                "y",
                mu,
                sigma,
                weights_data,
                dist=normal_draw,
                logp=weighted_logp,
                observed=observed,
                dims="__obs__",
            )

        return model


class TestSmoothWithFixedCurvature(ModelComparison):
    # Smooth with fixed curvature coefficients
    # Concatenated random linear and fixed curvature blocks
    data_fixture = "early_impact"

    @pytest.fixture
    def early_impact(self, mcycle):
        return mcycle.query("times <= 10")

    @staticmethod
    def make_bambi_model(data):
        priors = {
            "cr(times, df=5)": {
                "linear": bmb.Prior("Normal", mu=0, sigma=10),
                "curvature": 0,
            }
        }
        return bmb.Model("accel ~ cr(times, df=5)", data, family="gaussian", priors=priors)

    @staticmethod
    def make_pymc_model(data):
        accel = data["accel"].to_numpy()
        response_mean, response_scale = accel.mean(), accel.std()
        basis = CRSpline()(data["times"].to_numpy(), df=5)
        term = "cr(times, df=5)"
        dim = f"{term}_dim"
        coords = {"__obs__": range(len(accel)), dim: range(5)}
        model = pm.Model(coords=coords)

        with model:
            design = pm.Data(f"{term}_data", basis, dims=("__obs__", dim))
            observed = pm.Data("accel_data", accel, dims="__obs__")

            intercept = pm.Normal("Intercept", response_mean, 2.5 * response_scale, shape=())
            linear = pm.Normal(f"{term}_linear", np.float64(0), np.float64(10), shape=())

            coefficients_value = pt.concatenate([linear[None], pt.zeros(4, dtype="int8")])
            coefficients = pm.Deterministic(term, coefficients_value, dims=dim)
            design_matrix = design.reshape((design.shape[0], -1))
            curve = pt.dot(design_matrix, coefficients)
            mu_value = intercept + curve
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())

            pm.Normal("accel", mu, sigma, observed=observed, dims="__obs__")

        return model

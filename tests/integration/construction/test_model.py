import pymc as pm
from tests.helpers import assert_ip_dlogp
import logging
import os
import subprocess
import sys
import textwrap
import numpy as np
import pandas as pd
import pytest
import bambi as bmb


@pytest.mark.parametrize("data", [None, {}, [], np.zeros((2, 2))])
def test_model_rejects_invalid_data_before_processing_formula(data):
    with pytest.raises(ValueError, match="'data' must be a pandas DataFrame"):
        bmb.Model("invalid formula", data)


@pytest.mark.parametrize("hash_seed", ["1", "3"])
def test_auxiliary_parameter_order_is_independent_of_hash_seed(hash_seed):
    script = textwrap.dedent("""
        import bambi as bmb
        import pandas as pd

        data = pd.DataFrame({"x": [0, 1, 2, 3], "y": [1.0, 2.5, 1.5, 3.0]})
        model = bmb.Model("y ~ x", data, family="t")
        model.build()

        assert model.family.auxiliary_parameters == ["sigma", "nu"]
        assert list(model.parameters) == ["nu", "sigma", "mu"]
        assert [rv.name for rv in model.backend.model.free_RVs] == [
            "nu", "sigma", "x", "Intercept_centered"
        ]
        """)
    subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONHASHSEED": hash_seed},
        check=True,
        timeout=120,
    )


def test_unbuilt_model(data_diabetes):
    model = bmb.Model("Y ~ AGE", data=data_diabetes)
    with pytest.raises(ValueError):
        model._check_built()


def test_model_categorical_argument():
    rng = np.random.default_rng(121195)
    data = pd.DataFrame(
        {
            "y": rng.normal(size=100),
            "x": rng.integers(2, size=100),
            "z": rng.integers(2, size=100),
        }
    )
    model = bmb.Model("y ~ 0 + x", data, categorical="x")
    assert model.parameters[model.family.likelihood.parent].terms["x"].categorical

    model = bmb.Model("y ~ 0 + x*z", data, categorical=["x", "z"])
    parent_parameter = model.parameters[model.family.likelihood.parent]
    assert parent_parameter.terms["x"].categorical
    assert parent_parameter.terms["z"].categorical
    assert parent_parameter.terms["x:z"].categorical


def test_data_is_copied():
    adults = bmb.load_data("adults")

    model_1 = bmb.Model("age ~ sex * race", adults)
    model_2 = bmb.Model("age ~ sex * race", adults, categorical=["age", "sex"])

    for model in [model_1, model_2]:
        assert id(adults) != id(model.data)
        assert all(model.data.dtypes[:3] == "category")

    # NOTE: https://pandas.pydata.org/docs/dev/whatsnew/v3.0.0.html#dedicated-string-data-type-by-default
    assert all(dtype in ("object", "str") for dtype in adults.dtypes[:3])


def test_extra_namespace():
    """Tests the formula can access an additional namespace"""
    data = bmb.load_data("carclaims")
    extra_namespace = {"levels": data["veh_body"].unique()}
    formula = "numclaims ~ 0 + C(veh_body, levels=levels)"
    model = bmb.Model(formula, data, family="poisson", link="log", extra_namespace=extra_namespace)
    term = model.parameters[model.family.likelihood.parent].terms["C(veh_body, levels=levels)"]
    assert set(np.asarray(term.levels)) == set(data["veh_body"].unique())


def test_drop_na(data_crossed, caplog):
    data_crossed_missing = data_crossed.copy()
    data_crossed_missing.loc[0, "Y"] = np.nan
    data_crossed_missing.loc[1, "continuous"] = np.nan
    data_crossed_missing.loc[2, "threecats"] = np.nan

    with caplog.at_level(logging.INFO):
        bmb.Model("Y ~ continuous + threecats", data_crossed_missing, dropna=True)
        assert "Automatically removing 3/120 rows from the dataset." in caplog.text

    with pytest.raises(ValueError, match="'data' contains 3 incomplete rows"):
        bmb.Model("Y ~ continuous + threecats", data_crossed_missing)


def test_model_graph(data_crossed):
    model = bmb.Model("Y ~ 0 + threecats", data_crossed)
    with pytest.raises(ValueError, match="Model is not built yet"):
        model.graph()
    model.build()
    model.graph()


def test_one_shot_formula_build(data_diabetes):
    model = bmb.Model("S3 ~ S1 + S2", data_diabetes)
    model.build()
    assert_ip_dlogp(model)
    named_vars = set(model.backend.model.named_vars)
    targets = {"S3", "S1", "Intercept"}
    assert len(named_vars & targets) == 3


def test_custom_likelihood_function(mock_pymc_sample):
    df = pd.DataFrame({"y": [1, 2, 3, 4, 5], "x": [1, 1, 2, 2, 3]})

    def CustomGaussian(*args, **kwargs):
        return pm.Normal(*args, **kwargs)

    sigma_prior = bmb.Prior("HalfNormal", sigma=1)
    likelihood = bmb.Likelihood(
        "CustomGaussian", params=["mu", "sigma"], parent="mu", dist=CustomGaussian
    )
    family = bmb.Family("custom_gaussian", likelihood, "identity")
    model = bmb.Model("y ~ x", df, family=family, priors={"sigma": sigma_prior})
    model.build()
    assert_ip_dlogp(model)
    assert (
        model.backend.model.observed_RVs[0].str_repr()
        == "y ~ Normal(f(Intercept_centered, x), sigma)"
    )

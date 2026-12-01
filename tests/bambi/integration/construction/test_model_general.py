import pymc as pm

import logging
import os
import subprocess
import sys
import textwrap
import numpy as np
import pandas as pd
import pytest
import bambi as bmb
from bambi.models import make_priors_summary
from bambi.terms import CommonTerm


def test_model_summary_term_distributions(smooth_data):
    data = smooth_data.assign(group=["a", "b"] * 20)
    model = bmb.Model(
        "y ~ x + (1 | group) + offset(x) + hsgp(x, m=5, c=1.5) + cr(x, df=6)",
        data,
        priors={
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "x": bmb.Prior("Normal", mu=0, sigma=1),
            "1|group": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1)),
            "hsgp(x, m=5, c=1.5)": {"sigma": 1, "ell": 2},
            "cr(x, df=6)": {
                "linear": bmb.Prior("Normal", mu=0, sigma=1),
                "curvature": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1)),
            },
        },
    )

    summary = make_priors_summary(model.parameters["mu"])

    expected = textwrap.dedent("""
    Common-level effects
        Intercept ~ Normal(mu: 0, sigma: 1)
        x ~ Normal(mu: 0, sigma: 1)

    Group-level effects
        1|group ~ Normal(mu: 0, sigma: HalfNormal(sigma: 1))

    Offset effects
        offset(x) ~ 1

    HSGP contributions
        hsgp(x, m=5, c=1.5)
            cov: ExpQuad
            sigma ~ 1
            ell ~ 2

    Smooth contributions
        cr(x, df=6)
            linear ~ Normal(mu: 0, sigma: 1)
            curvature ~ Normal(mu: 0, sigma: HalfNormal(sigma: 1))
    """).strip("\n")
    assert summary == expected

    expected = textwrap.dedent("""
    Observations: 40
          Family: gaussian
         Formula: y ~ x + (1 | group) + offset(x) + hsgp(x, m=5, c=1.5) + cr(x, df=6)

    Parameters:
        mu (link: identity)
            Common-level effects
                Intercept ~ Normal(mu: 0, sigma: 1)
                x ~ Normal(mu: 0, sigma: 1)

            Group-level effects
                1|group ~ Normal(mu: 0, sigma: HalfNormal(sigma: 1))

            Offset effects
                offset(x) ~ 1

            HSGP contributions
                hsgp(x, m=5, c=1.5)
                    cov: ExpQuad
                    sigma ~ 1
                    ell ~ 2

            Smooth contributions
                cr(x, df=6)
                    linear ~ Normal(mu: 0, sigma: 1)
                    curvature ~ Normal(mu: 0, sigma: HalfNormal(sigma: 1))

        sigma ~ HalfStudentT(nu: 4, sigma: 0.718)
    """).strip("\n")
    assert str(model) == expected


def test_model_summary_array_priors_fit_with_indentation(smooth_data):
    data = smooth_data.assign(group=pd.Categorical(np.arange(len(smooth_data)) % 16))
    model = bmb.Model("y ~ 0 + group + hsgp(x, m=5, c=1.5) + cr(x, df=6)", data)

    summary = str(model)

    expected = textwrap.dedent("""
    Observations: 40
          Family: gaussian
         Formula: y ~ 0 + group + hsgp(x, m=5, c=1.5) + cr(x, df=6)

    Parameters:
        mu (link: identity)
            Common-level effects
                group ~ Normal(
                    mu: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    sigma: [6.81, 6.81, 6.81, 6.81, 6.81, 6.81, 6.81, 6.81, ...] (16 values)
                )

            HSGP contributions
                hsgp(x, m=5, c=1.5)
                    cov: ExpQuad
                    sigma ~ Exponential(lam: 1)
                    ell ~ InverseGamma(alpha: 3, beta: 2)

            Smooth contributions
                cr(x, df=6)
                    linear ~ Normal(mu: 0, sigma: 1.79)
                    curvature ~ Normal(mu: 0, sigma: HalfNormal(sigma: 0.718))

        sigma ~ HalfStudentT(nu: 4, sigma: 0.718)
    """).strip("\n")
    assert summary == expected
    assert max(map(len, summary.splitlines())) <= 96


def test_model_summary_conditional_parameters_before_marginal():
    data = pd.DataFrame({"y": [1, 2, 3, 4], "x": [0, 1, 2, 3], "z": [1, 0, 1, 0]})
    model = bmb.Model(
        bmb.Formula("y ~ x", "sigma ~ z"),
        data,
        family="t",
        priors={
            "Intercept": bmb.Prior("Normal", mu=0, sigma=5),
            "x": bmb.Prior("Normal", mu=0, sigma=1),
            "nu": bmb.Prior("Gamma", alpha=2, beta=0.1),
        },
    )

    expected = textwrap.dedent("""
    Observations: 4
          Family: t
         Formula: y ~ x
                  sigma ~ z

    Parameters:
        mu (link: identity)
            Common-level effects
                Intercept ~ Normal(mu: 0, sigma: 5)
                x ~ Normal(mu: 0, sigma: 1)

        sigma (link: log)
            Common-level effects
                sigma_Intercept ~ Normal(mu: 0, sigma: 1)
                sigma_z ~ Normal(mu: 0, sigma: 1)

        nu ~ Gamma(alpha: 2, beta: 0.1)
    """).strip("\n")
    assert str(model) == expected


def test_model_summary_nonlinear_coefficients():
    data = pd.DataFrame({"y": [1, 2, 3, 4], "x": [0, 1, 2, 3], "z": [1, 0, 1, 0]})
    model = bmb.Model(
        bmb.Formula("y ~ a + b * x", "a ~ 1 + z", nlpars=("a", "b")),
        data,
        priors={
            "sigma": bmb.Prior("HalfNormal", sigma=1),
            "b": bmb.Prior("Normal", mu=1, sigma=2),
        },
    )

    expected = textwrap.dedent("""
    Observations: 4
          Family: gaussian
         Formula: y ~ a + b * x
                  a ~ 1 + z

    Parameters:
        mu (link: identity)
            Expression: a + b * x

        sigma ~ HalfNormal(sigma: 1)

    Nonlinear:
        a
            Common-level effects
                a_Intercept ~ Normal(mu: 0, sigma: 1)
                a_z ~ Normal(mu: 0, sigma: 1)

        b ~ Normal(mu: 1, sigma: 2)
    """).strip("\n")
    assert str(model) == expected


def test_model_summary_wraps_long_formula():
    rng = np.random.default_rng(123)
    names = [f"predictor_{i}" for i in range(8)]
    data = pd.DataFrame(rng.normal(size=(16, 9)), columns=["y", *names])
    model = bmb.Model(
        "y ~ " + " + ".join(names),
        data,
        priors={
            "common": bmb.Prior("Normal", mu=0, sigma=1),
            "sigma": bmb.Prior("HalfNormal", sigma=1),
        },
    )

    expected = textwrap.dedent("""
    Observations: 16
          Family: gaussian
         Formula: y ~ predictor_0 + predictor_1 + predictor_2 + predictor_3 + predictor_4 +
                  predictor_5 + predictor_6 + predictor_7

    Parameters:
        mu (link: identity)
            Common-level effects
                Intercept ~ Normal(mu: 0, sigma: 1)
                predictor_0 ~ Normal(mu: 0, sigma: 1)
                predictor_1 ~ Normal(mu: 0, sigma: 1)
                predictor_2 ~ Normal(mu: 0, sigma: 1)
                predictor_3 ~ Normal(mu: 0, sigma: 1)
                predictor_4 ~ Normal(mu: 0, sigma: 1)
                predictor_5 ~ Normal(mu: 0, sigma: 1)
                predictor_6 ~ Normal(mu: 0, sigma: 1)
                predictor_7 ~ Normal(mu: 0, sigma: 1)

        sigma ~ HalfNormal(sigma: 1)
    """).strip("\n")
    summary = str(model)
    assert summary == expected
    assert max(map(len, summary.splitlines())) <= 96


def test_model_summary_single_parameter():
    data = pd.DataFrame({"count": [1, 2, 1, 3]})
    model = bmb.Model(
        "count ~ 1",
        data,
        family="poisson",
        priors={"Intercept": bmb.Prior("Normal", mu=0, sigma=1)},
    )

    expected = textwrap.dedent("""
    Observations: 4
          Family: poisson
         Formula: count ~ 1

    Parameters:
        mu (link: log)
            Common-level effects
                Intercept ~ Normal(mu: 0, sigma: 1)
    """).strip("\n")
    assert str(model) == expected

    model.set_alias({"mu": "rate"})
    expected = expected.replace("mu (link: log)", "rate (link: log)")
    assert str(model) == expected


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
    assert isinstance(model.data["x"].dtype, pd.CategoricalDtype)
    assert isinstance(model.parameters[model.family.likelihood.parent].terms["x"], CommonTerm)

    model = bmb.Model("y ~ 0 + x*z", data, categorical=["x", "z"])
    parent_parameter = model.parameters[model.family.likelihood.parent]
    assert isinstance(model.data["x"].dtype, pd.CategoricalDtype)
    assert isinstance(model.data["z"].dtype, pd.CategoricalDtype)
    assert set(parent_parameter.common_terms) == {"x", "z", "x:z"}
    assert isinstance(parent_parameter.terms["x"], CommonTerm)
    assert isinstance(parent_parameter.terms["z"], CommonTerm)
    assert isinstance(parent_parameter.terms["x:z"], CommonTerm)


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
    levels = sorted(data["veh_body"].unique(), reverse=True)
    extra_namespace = {"levels": levels}
    formula = "numclaims ~ 0 + C(veh_body, levels=levels)"
    model = bmb.Model(formula, data, family="poisson", link="log", extra_namespace=extra_namespace)
    common_terms = model.parameters[model.family.likelihood.parent].common_terms
    assert set(common_terms) == {"C(veh_body, levels=levels)"}
    term = common_terms["C(veh_body, levels=levels)"]
    assert isinstance(term, CommonTerm)
    assert term.levels == levels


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


def test_custom_likelihood_function():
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
    assert (
        model.backend.model.observed_RVs[0].str_repr()
        == "y ~ Normal(f(Intercept_centered, x), sigma)"
    )

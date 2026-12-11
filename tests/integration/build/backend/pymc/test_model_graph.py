import os
import subprocess
import sys
import textwrap

import pytest

import numpy as np
import pandas as pd
import pymc as pm

import bambi as bmb
from bambi.backend.pymc.dist import CenteredNormal
from bambi.backend.pymc.model import PyMCModel


class TestTerms:
    def test_additive_and_group_specific_terms_share_predictor_data(self):
        """Common and group-specific contrasts share one predictor data variable."""
        data = pd.DataFrame(
            {
                "y": np.linspace(0, 1, 24),
                "g": np.tile(["u", "v"], 12),
                "h": np.tile(["a", "b", "c"], 8),
            }
        )
        model = bmb.Model("y ~ g + (g|h)", data, center_predictors=False)
        model.build()
        pm_model = model.backend.model
        coefficients = {
            pm_model["Intercept"]: 0.0,
            pm_model["g"]: [2.0],
            pm_model["1|h"]: np.zeros(3),
            pm_model["g|h"]: [[1.0], [3.0], [5.0]],
        }
        g = np.asarray(data["g"] == "u", dtype=float)

        pm.set_data({"g_data": g[:, None]}, model=pm_model)
        mu = pm_model["mu"].eval(coefficients)

        # Reversing the contrast updates both the common slope and each group's slope.
        assert "g_2_data" not in pm_model.named_vars
        assert pm_model.named_vars_to_dims["g_data"] == ("__obs__", "g_dim_reduced")
        np.testing.assert_allclose(mu, g * np.tile([3.0, 5.0, 7.0], 8))

    def test_distributional_parameters_share_offset_data(self):
        """Changing a shared offset updates both location and scale."""
        data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "exposure": [0.1, 0.2, 0.3]})
        model = bmb.Model(
            bmb.Formula("y ~ 0 + offset(exposure)", "sigma ~ 0 + offset(exposure)"), data
        )
        shared_offset = {"offset(exposure)": "exposure"}
        model.set_alias({"mu": shared_offset, "sigma": shared_offset})
        model.build()
        pm_model = model.backend.model
        new_exposure = np.array([0.6, -0.2, 0.0])

        np.testing.assert_array_equal(pm_model["exposure_data"].get_value(), data["exposure"])
        pm.set_data({"exposure_data": new_exposure}, model=pm_model)

        # One update reaches both predictors through their respective inverse links.
        assert set(pm_model.data_vars) == {pm_model["exposure_data"], pm_model["y_data"]}
        assert not pm_model.free_RVs
        assert pm_model.named_vars_to_dims["mu"] == ("__obs__",)
        np.testing.assert_allclose(pm_model["mu"].eval(), new_exposure)
        np.testing.assert_allclose(pm_model["sigma"].eval(), np.exp(new_exposure))


class TestPriors:
    @pytest.mark.parametrize("shape", [(1,), (1, 1)])
    @pytest.mark.parametrize("target", ["Intercept", "continuous2"])
    def test_singleton_normal_prior_arguments(self, data_random_n100, shape, target):
        """Singleton normal prior arguments produce scalar coefficients."""
        prior = bmb.Prior("Normal", mu=np.zeros(shape), sigma=np.ones(shape))
        model = bmb.Model(
            "continuous1 ~ continuous2 + (1|categorical1)",
            data_random_n100,
            priors={target: prior},
            noncentered=False,
            center_predictors=False,
        )

        model.build()

        pm_model = model.backend.model
        assert tuple(pm_model[target].shape.eval()) == ()

    @pytest.mark.parametrize("shape", [(1,), (1, 1)])
    def test_singleton_half_normal_prior_arguments(self, data_random_n100, shape):
        """A singleton scale argument leaves the residual scale scalar."""
        prior = bmb.Prior("HalfNormal", sigma=np.ones(shape))
        model = bmb.Model(
            "continuous1 ~ continuous2 + (1|categorical1)",
            data_random_n100,
            priors={"sigma": prior},
            noncentered=False,
            center_predictors=False,
        )

        model.build()

        pm_model = model.backend.model
        assert tuple(pm_model["sigma"].shape.eval()) == ()

    @pytest.mark.parametrize("shape", [(1,), (1, 1)])
    def test_singleton_hyperprior_arguments(self, data_random_n100, shape):
        """Singleton hyperprior arguments preserve one effect per group."""
        prior = bmb.Prior(
            "Normal",
            mu=np.zeros(shape),
            sigma=bmb.Prior("HalfNormal", sigma=np.ones(shape)),
        )
        model = bmb.Model(
            "continuous1 ~ continuous2 + (1|categorical1)",
            data_random_n100,
            priors={"1|categorical1": prior},
            noncentered=False,
            center_predictors=False,
        )

        model.build()

        pm_model = model.backend.model
        assert tuple(pm_model["1|categorical1"].shape.eval()) == (4,)

    def test_custom_prior(self, data_random_n100):
        """A custom prior callable supplies the coefficient distribution in PyMC."""

        def CustomPrior(name, *args, dims=None, **kwargs):
            return pm.Normal(name, *args, dims=dims, **kwargs)

        priors = {"continuous2": bmb.Prior("CustomPrior", mu=0, sigma=5, dist=CustomPrior)}
        model = bmb.Model("continuous1 ~ continuous2", data_random_n100, priors=priors)
        model.build()
        coefficient = next(rv for rv in model.backend.model.free_RVs if rv.name == "continuous2")
        assert coefficient.str_repr() == "continuous2 ~ Normal(0, 5)"


class TestNoncentered:
    # We have some noncentered tests in the frontend but these also cover the representation
    # in the generated PyMC model.
    def test_component_dict_missing_key_defaults_to_true(self, data_random_n100):
        """Omitted parameters keep the default noncentered group effects."""
        formula = bmb.Formula(
            "continuous1 ~ 1 + (1|binary_cat)",
            "sigma ~ 1 + (1|binary_cat)",
        )
        model = bmb.Model(formula, data_random_n100, noncentered={"sigma": False})
        model.build()
        transformed = {
            rv.name for rv, transform in model.backend.model.rvs_to_transforms.items() if transform
        }
        # Only the location keeps a noncentered group intercept.
        assert "1|binary_cat" in transformed
        assert "sigma_1|binary_cat" not in transformed

    def test_per_prior_still_overrides_component_dict(self, data_random_n100):
        """A centered prior overrides its parameter's noncentered setting."""
        formula = bmb.Formula(
            "continuous1 ~ 1 + (1|binary_cat)",
            "sigma ~ 1 + (1|binary_cat)",
        )
        priors = {
            "1|binary_cat": bmb.Prior(
                "Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1), noncentered=False
            )
        }
        model = bmb.Model(
            formula,
            data_random_n100,
            priors=priors,
            noncentered={"mu": True, "sigma": True},
        )
        model.build()
        pymc_model = model.backend.model
        assert pymc_model.rvs_to_transforms[pymc_model["1|binary_cat"]] is None
        assert pymc_model.rvs_to_transforms[pymc_model["sigma_1|binary_cat"]] is not None

    def test_per_prior_true_beats_model_false(self, data_random_n100):
        """A slope can be noncentered while the other effects stay centered."""
        priors = {
            "continuous2|binary_cat": bmb.Prior(
                "Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1), noncentered=True
            )
        }
        model = bmb.Model(
            "continuous1 ~ continuous2 + (continuous2|binary_cat)",
            data_random_n100,
            priors=priors,
            noncentered=False,
        )
        model.build()
        pymc_model = model.backend.model
        assert pymc_model.rvs_to_transforms[pymc_model["continuous2|binary_cat"]] is not None
        assert pymc_model.rvs_to_transforms[pymc_model["1|binary_cat"]] is None

    def test_per_prior_false_beats_model_true(self, data_random_n100):
        """A slope can be centered while the other effects stay noncentered."""
        priors = {
            "continuous2|binary_cat": bmb.Prior(
                "Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1), noncentered=False
            )
        }
        model = bmb.Model(
            "continuous1 ~ continuous2 + (continuous2|binary_cat)",
            data_random_n100,
            priors=priors,
            noncentered=True,
        )
        model.build()
        pymc_model = model.backend.model
        assert pymc_model.rvs_to_transforms[pymc_model["continuous2|binary_cat"]] is None
        assert pymc_model.rvs_to_transforms[pymc_model["1|binary_cat"]] is not None


class TestAliases:
    def test_alias_cannot_shadow_a_noncentered_offset(self, data_random_n100):
        model = bmb.Model("continuous1 ~ continuous2 + (1|binary_cat)", data_random_n100)
        model.set_alias({"continuous2": "1|binary_cat_offset"})

        message = r"reserved for non-centered offsets: 1\|binary_cat_offset"
        with pytest.raises(ValueError, match=message):
            model.build()

        centered = bmb.Model(
            "continuous1 ~ continuous2 + (1|binary_cat)", data_random_n100, noncentered=False
        )
        centered.set_alias({"continuous2": "1|binary_cat_offset"})
        centered.build()
        prior = centered.prior_predictive(draws=2, var_names="1|binary_cat_offset")
        assert "1|binary_cat_offset" in prior.prior

    def test_set_alias(self, data_random_n100):
        """Aliases name the coefficients, group scales, and residual scale in PyMC."""
        formula = "continuous1 ~ continuous2 + (continuous2|categorical1)"
        model = bmb.Model(formula, data_random_n100)
        aliases = {
            "Intercept": "α",
            "continuous2": "β",
            "1|categorical1": "α_group",
            "continuous2|categorical1": "β_group",
            "sigma": "σ",
        }
        model.set_alias(aliases)
        model.build()
        new_names = {"α", "β", "α_group", "α_group_σ", "β_group", "β_group_σ", "σ"}
        assert new_names.issubset(set(model.backend.model.named_vars))

    @pytest.mark.parametrize("sparse_dot", [False, True])
    @pytest.mark.parametrize(
        "formula,aliases,expected_names",
        [
            (
                "continuous1 ~ (1|categorical1)",
                {"sigma": "sd"},
                {"1|categorical1_sd"},
            ),
            (
                "continuous1 ~ continuous2 + (1 + continuous2|categorical1)",
                {"sigma": "group_sd"},
                {"1|categorical1_group_sd", "continuous2|categorical1_group_sd"},
            ),
            (
                "continuous1 ~ (1|categorical1) + (1|categorical2)",
                {
                    "1|categorical1": "by_categorical1",
                    "1|categorical2": "by_categorical2",
                    "sigma": "sd",
                },
                {"by_categorical1_sd", "by_categorical2_sd"},
            ),
        ],
    )
    def test_group_specific_hyperprior_aliases(
        self, data_random_n100, monkeypatch, sparse_dot, formula, aliases, expected_names
    ):
        """Group scales use their aliases for both sparse and indexed designs."""
        monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)
        model = bmb.Model(formula, data_random_n100)
        model.set_alias(aliases)
        model.build()

        assert expected_names.issubset(model.backend.model.named_vars)

    def test_aliases_on_distributional_parameters(self, data_random_n100):
        """Each parameter can give the same predictor a distinct alias."""
        formula = bmb.Formula("continuous1 ~ continuous2", "sigma ~ continuous2")
        model = bmb.Model(formula, data_random_n100)
        model.set_alias(
            {"mu": {"continuous2": "location_slope"}, "sigma": {"continuous2": "scale_slope"}}
        )
        model.build()

        # Check all names for completeness. See it uses aliases for mu and sigma coefficients.
        assert set(model.backend.model.named_vars) == {
            "Intercept",
            "continuous1",
            "continuous1_data",
            "location_slope",
            "location_slope_data",
            "mu",
            "scale_slope",
            "scale_slope_data",
            "sigma",
            "sigma_Intercept",
        }

    def test_alias_on_nonlinear_coefficient(self, decay_data):
        """A nonlinear coefficient's intercept takes its assigned alias."""
        formula = bmb.Formula("y ~ a * x", "a ~ z", nlpars=("a",))
        model = bmb.Model(formula, decay_data)
        model.set_alias({"a": {"Intercept": "baseline"}})
        model.build()

        assert "baseline" in model.backend.model.named_vars
        assert "a_Intercept" not in model.backend.model.named_vars

    def test_transformed_response_accepts_its_full_name_as_an_alias(self):
        """An alias keyed by the full response expression names the observed variable."""
        data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "status": ["none", "right", "none"]})
        model = bmb.Model("censored(y, status) ~ 1", data)
        model.set_alias({"censored(y, status)": "outcome"})
        model.build()

        assert model.response_term.label == "outcome"
        assert [rv.name for rv in model.backend.model.observed_RVs] == ["outcome"]


class TestRepresentations:
    def test_model_graph_requires_built_model(self, data_crossed):
        """Requesting a graph before building the model raises an error."""
        model = bmb.Model("Y ~ 0 + threecats", data_crossed)

        with pytest.raises(ValueError, match="Model is not built yet"):
            model.graph()

    def test_model_graph_contains_model_variables(self, data_crossed):
        """The rendered graph names the predictor, response parameter, and outcome."""
        model = bmb.Model("Y ~ 0 + threecats", data_crossed)
        model.build()

        graph = model.graph()

        assert all(name in graph.source for name in ("threecats", "mu", "Y"))

    @pytest.mark.parametrize("automatic", [False, True])
    def test_model_graph_hides_intercept_sampling_dependencies(self, data_random_n100, automatic):
        priors = None if automatic else {"Intercept": bmb.Prior("Normal", mu=0, sigma=1)}
        model = bmb.Model(
            "continuous1 ~ continuous2",
            data_random_n100,
            priors=priors,
        )
        model.build()

        source = model.graph().source
        assert 'Intercept [label="Intercept\n~\nNormal"' in source
        assert "continuous2 -> Intercept" not in source
        assert "continuous2 -> mu" in source
        assert "Intercept -> mu" in source

    def test_model_graph_preserves_prior_parents_when_removing_centering_edges(self):
        with pm.Model() as model:
            location = pm.Normal("location")
            slope = pm.Normal("slope")
            CenteredNormal("Intercept", mu=location, offset=slope)

        backend = PyMCModel(None)
        backend.model = model
        assert "slope -> Intercept" in pm.model_to_graphviz(model).source

        source = backend.graph().source
        assert "location -> Intercept" in source
        assert "slope -> Intercept" not in source
        assert "slope -> Intercept" in pm.model_to_graphviz(model).source


@pytest.mark.parametrize("hash_seed", ["1", "58"])
def test_auxiliary_parameter_order_is_independent_of_hash_seed(hash_seed):
    """Parameter and sampling order are reproducible across Python processes."""
    # NOTE: Regression test for https://github.com/bambinos/bambi/issues/1091
    script = textwrap.dedent("""
        import bambi as bmb
        import pandas as pd

        data = pd.DataFrame({"x": [0, 1, 2, 3], "y": [1.0, 2.5, 1.5, 3.0]})
        model = bmb.Model("y ~ x", data, family="t")
        model.build()

        assert model.family.auxiliary_parameters == ["sigma", "nu"]
        assert list(model.parameters) == ["nu", "sigma", "mu"]
        assert [rv.name for rv in model.backend.model.free_RVs] == [
            "nu", "sigma", "x", "Intercept"
        ]
        """)
    subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONHASHSEED": hash_seed},
        check=True,
        timeout=120,
    )


def test_custom_binomial_receives_trials_and_successes(data_beetle):
    """A custom binomial likelihood receives separate successes and trial counts."""
    received = {}

    def custom_binomial(name, p, observed, n, **kwargs):
        received["observed"] = observed
        received["n"] = n
        kwargs["dims"] = kwargs["dims"][0]
        return pm.Binomial(name, p=p, observed=observed, n=n, **kwargs)

    likelihood = bmb.Likelihood("CustomBinomial", params=["p"], parent="p", dist=custom_binomial)
    model = bmb.Model(
        "prop(y, n) ~ 1", data_beetle, family=bmb.Family("custom-binomial", likelihood, "logit")
    )

    model.build()

    pm_model = model.backend.model
    assert received["observed"] is pm_model["y_data"]
    assert received["n"] is pm_model["n_data"]

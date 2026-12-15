import textwrap
import warnings

import numpy as np
import pandas as pd
import pytest

import bambi as bmb
from bambi.backend.pymc.terms.group_specific import NONCENTERED_DISTRIBUTIONS
from bambi.terms import CommonTerm, GroupSpecificTerm, InterceptTerm, ResponseTerm


class TestDataAndFormula:
    @pytest.mark.parametrize("data", [None, {}, [], np.zeros((2, 2))])
    def test_model_rejects_invalid_data_before_processing_formula(self, data):
        """Data validation takes precedence over formula parsing."""
        with pytest.raises(ValueError, match="'data' must be a pandas DataFrame"):
            bmb.Model("invalid formula", data)

    def test_model_no_response(self):
        """A model formula must specify an outcome."""
        with pytest.raises(ValueError, match="No outcome variable is set"):
            bmb.Model("x", pd.DataFrame({"x": [1]}))

    @pytest.mark.parametrize(
        "formula",
        [
            "truncated(y, 5, -5) ~ 1",
            "truncated(y, 5, 5) ~ 1",
            "constrained(y, 5, -5) ~ 1",
            "truncated(y, lower, upper) ~ 1",
        ],
        ids=["reversed-scalars", "equal-scalars", "constrained", "reversed-array"],
    )
    def test_model_rejects_invalid_truncation_bounds(self, formula):
        """Reject reversed or equal truncation bounds when constructing a model."""
        # One reversed pair is enough to invalidate observation-specific bounds.
        data = pd.DataFrame(
            {"y": [1.0, 2.0, 3.0], "lower": [0.0, 0.0, 10.0], "upper": [5.0, 5.0, 5.0]}
        )

        with pytest.raises(
            ValueError, match="lower truncation bound must be smaller than the upper bound"
        ):
            bmb.Model(formula, data)

    def test_model_categorical_argument(self):
        """Integer predictors named as categorical also form categorical interactions."""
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

    def test_categorical_argument_preserves_input_data(self, data_random_n100):
        """Model construction converts categories without mutating the input frame."""
        data = data_random_n100
        original = data.copy(deep=True)
        model = bmb.Model("continuous1 ~ count1", data, categorical="count1")

        assert model.data["count1"].dtype == "category"
        pd.testing.assert_frame_equal(data, original)

    def test_extra_namespace(self, data_crossed):
        """Formula evaluation uses the category order supplied in the extra namespace."""
        formula = "Y ~ 0 + C(threecats, levels=category_order)"
        levels = sorted(data_crossed["threecats"].unique(), reverse=True)
        model = bmb.Model(formula, data_crossed, extra_namespace={"category_order": levels})
        term = model.parameters["mu"].common_terms["C(threecats, levels=category_order)"]

        assert term.levels == levels

    @pytest.mark.parametrize("column", ["y", "x", "z"])
    def test_missing_model_inputs_raise_without_dropna(self, decay_data, column):
        """Missing responses, predictors, and nonlinear inputs require explicit row dropping."""
        data = decay_data.iloc[:5].copy()
        data.loc[0, column] = np.nan
        with pytest.raises(ValueError, match="incomplete rows"):
            bmb.Model(bmb.Formula("y ~ a*x", "a ~ z", nlpars=("a",)), data)

    def test_dropna_rejects_no_complete_observations(self, decay_data):
        """Row dropping requires at least one complete observation."""
        data = decay_data.iloc[:5].assign(x=np.nan)
        with pytest.raises(ValueError, match="complete observation"):
            bmb.Model(bmb.Formula("y ~ a*x", "a ~ z", nlpars=("a",)), data, dropna=True)

    def test_mixed_predictor_missing_rows_are_aligned(self):
        """Linear and nonlinear predictors use the same complete observations."""
        data = pd.DataFrame(
            {"y": [1.0, 2.0, 3.0, 4.0], "x": [0.0, np.nan, 2.0, 3.0], "z": [1.0, 0.0, np.nan, 2.0]}
        )
        formula = bmb.Formula("y ~ nl(b * x) + z", nlpars=("b",))
        with pytest.raises(ValueError, match="2 incomplete rows"):
            bmb.Model(formula, data)
        model = bmb.Model(formula, data, dropna=True)
        assert list(model.data.index) == [0, 3]
        assert len(model.parameters["mu"].design.common.design_matrix) == 2
        model.build()

    @pytest.mark.parametrize(
        "additionals",
        [("a ~ 1 + b",), ("a ~ 1", "sigma ~ 1 + b")],
    )
    def test_data_name_collision_is_reported_before_parameter_dependency(
        self, decay_data, additionals
    ):
        """A nonlinear parameter cannot shadow a column used by the formula."""
        data = decay_data.iloc[:5].assign(b=1.0)
        formula = bmb.Formula("y ~ a + b * x", *additionals, nlpars=("a", "b"))

        with pytest.raises(ValueError, match=r"must not also be data columns: \['b'\]"):
            bmb.Model(formula, data)

    @pytest.mark.parametrize(
        ("main", "additionals", "message"),
        [
            ("y ~ mu + a * x", (), "cannot depend on themselves.*mu"),
            ("y ~ sigma * a", ("sigma ~ mu + 1",), "mu -> sigma -> mu"),
            (
                "y ~ a * x",
                ("a ~ sigma", "sigma ~ mu + 1"),
                "mu -> a -> sigma -> mu",
            ),
            (
                "y ~ a * x",
                ("sigma ~ 0 + nl(mu + unknown)",),
                "No nonlinear parameter formula or data column.*unknown",
            ),
        ],
    )
    def test_parameter_dependency_validation(self, decay_data, main, additionals, message):
        """Invalid dependency graphs identify the cycle or missing input."""
        formula = bmb.Formula(main, *additionals, nlpars=("a",))
        with pytest.raises(ValueError, match=message):
            bmb.Model(formula, decay_data)

    @pytest.mark.parametrize(
        ("rhs", "error"), [("I(b ** 2)", "function 'I'"), ("(1 | b)", "BitOr")]
    )
    def test_parameter_dependent_formula_requires_nonlinear_expression_syntax(
        self, decay_data, rhs, error
    ):
        """Parameter-dependent formulas reject unsupported formula operators."""
        formula = bmb.Formula("y ~ a + b * x", f"a ~ {rhs}", nlpars=("a", "b"))
        with pytest.raises(ValueError, match=error):
            bmb.Model(formula, decay_data)

    def test_malformed_expression(self, decay_data):
        """Incomplete nonlinear expressions raise a parsing error."""
        formula = bmb.Formula("y ~ a +", nlpars=("a",))
        with pytest.raises(ValueError, match="Malformed nonlinear expression"):
            bmb.Model(formula, decay_data)


class TestTerms:
    def test_model_term_names_property_interaction(self, data_crossed):
        """Factor interactions expose each nonreference combination under the interaction name."""
        model = bmb.Model("Y ~ threecats*fourcats", data_crossed)
        parent_parameter = model.parameters[model.family.likelihood.parent]
        assert parent_parameter.intercept_term.name == "Intercept"
        assert set(parent_parameter.common_terms) == {
            "threecats",
            "fourcats",
            "threecats:fourcats",
        }
        assert parent_parameter.common_terms["threecats:fourcats"].levels == [
            "b, b",
            "b, c",
            "b, d",
            "c, b",
            "c, c",
            "c, d",
        ]

    def test_distribute_group_specific_effect_over(self, data_diabetes):
        """A group intercept changes the contrasts used for group-specific factor slopes."""
        n_observations = len(data_diabetes)
        n_groups = data_diabetes["BMI"].nunique()
        model = bmb.Model("BP ~ (C(age_grp)|BMI)", data_diabetes)

        # Treatment encoding because of the intercept
        levels = sorted(list(data_diabetes["age_grp"].unique()))[1:]
        levels = [str(level) for level in levels]
        parent_parameter = model.parameters[model.family.likelihood.parent]
        assert "C(age_grp)|BMI" in parent_parameter.terms
        assert "1|BMI" in parent_parameter.terms
        assert parent_parameter.terms["C(age_grp)|BMI"].expr.levels == levels

        assert parent_parameter.terms["C(age_grp)|BMI"].data.shape == (
            n_observations,
            n_groups * 2,
        )

        # Without intercept. Reference level is not removed.
        model = bmb.Model("BP ~ (0 + C(age_grp)|BMI)", data_diabetes)
        parent_parameter = model.parameters[model.family.likelihood.parent]
        assert "C(age_grp)|BMI" in parent_parameter.terms
        assert not "1|BMI" in parent_parameter.terms
        assert parent_parameter.terms["C(age_grp)|BMI"].data.shape == (
            n_observations,
            n_groups * 3,
        )

    def test_model_term_classes(self):
        """The formula distinguishes common effects from group-specific intercepts and slopes."""
        rng = np.random.default_rng(121195)
        data = pd.DataFrame(
            {
                "y": rng.normal(size=50),
                "x": rng.normal(size=50),
                "s": ["s1"] * 25 + ["s2"] * 25,
                "g": rng.choice(["a", "b", "c"], size=50),
            }
        )

        model = bmb.Model("y ~ x*g + (x|s)", data)

        parent_parameter = model.parameters[model.family.likelihood.parent]
        assert isinstance(parent_parameter.terms["Intercept"], InterceptTerm)
        assert parent_parameter.intercept_term is parent_parameter.terms["Intercept"]
        assert set(parent_parameter.common_terms) == {"x", "g", "x:g"}
        assert isinstance(parent_parameter.terms["x"], CommonTerm)
        assert isinstance(parent_parameter.terms["g"], CommonTerm)
        assert isinstance(parent_parameter.terms["x:g"], CommonTerm)
        assert isinstance(parent_parameter.terms["1|s"], GroupSpecificTerm)
        assert isinstance(parent_parameter.terms["x|s"], GroupSpecificTerm)

        # Also check 'categorical' attribute is right
        assert parent_parameter.terms["g"].categorical

    def test_constant_terms(self):
        """A constant numeric or categorical predictor cannot serve as a slope."""
        rng = np.random.default_rng(121195)
        data = pd.DataFrame(
            {
                "y": rng.normal(size=10),
                "x": rng.choice([1], size=10),
                "z": rng.choice(["A"], size=10),
            }
        )

        with pytest.raises(ValueError):
            bmb.Model("y ~ 0 + x", data)

        with pytest.raises(ValueError):
            bmb.Model("y ~ 0 + z", data)

    def test_poisson_formula_order_preserves_design_and_priors(self, data_crossed):
        """Reordering Poisson predictors preserves each term's design and prior."""
        data_crossed["count"] = (data_crossed["Y"] - data_crossed["Y"].min()).round()
        model0 = bmb.Model("count ~ dummy + continuous + threecats", data_crossed, family="poisson")

        model1 = bmb.Model("count ~ threecats + continuous + dummy", data_crossed, family="poisson")

        mu0 = model0.parameters["mu"]
        mu1 = model1.parameters["mu"]
        assert mu0.terms.keys() == mu1.terms.keys()

        common_terms1 = mu1.common_terms
        for name, term in mu0.common_terms.items():
            expected = common_terms1[name]
            expected_data = expected.data
            assert term.data.shape == expected_data.shape, name
            if term.levels is not None:
                assert expected.levels is not None, name
                assert sorted(term.levels) == sorted(expected.levels), name
                level_indices = [expected.levels.index(level) for level in term.levels]
                expected_data = expected_data[:, level_indices]
            else:
                assert expected.levels is None, name
            np.testing.assert_array_equal(term.data, expected_data, err_msg=name)

        for name, term in mu0.terms.items():
            expected = mu1.terms[name].prior
            assert term.prior.name == expected.name
            for argument, value in term.prior.args.items():
                np.testing.assert_allclose(value, expected.args[argument])


class TestPriors:
    def test_unused_prior_in_model_warns(self, data_random_n100):
        """The default warning identifies unused prior names."""
        # Issue #815: unused prior names used to be silently ignored.
        prior = bmb.Prior("Normal", mu=0, sigma=1)
        with pytest.warns(UserWarning, match=r"Unused name\(s\) in `priors`: \['TYPO'\]"):
            bmb.Model("continuous1 ~ continuous2", data_random_n100, priors={"TYPO": prior})

    def test_unused_prior_error_mode(self, data_random_n100, monkeypatch):
        """Strict prior validation lists the invalid name and available alternatives."""
        monkeypatch.setattr(bmb.config, "UNUSED_PRIORS", "error")
        prior = bmb.Prior("Normal", mu=0, sigma=1)
        with pytest.raises(ValueError, match=r"Unused name\(s\) in `priors`: \['TYPO'\]") as info:
            bmb.Model("continuous1 ~ continuous2", data_random_n100, priors={"TYPO": prior})

        message = str(info.value)
        assert "continuous2" in message
        assert "Intercept" in message
        assert "UNUSED_PRIORS" in message

    def test_unused_prior_ignore_mode(self, data_random_n100, monkeypatch, recwarn):
        """Unused prior names are silent in ignore mode."""
        monkeypatch.setattr(bmb.config, "UNUSED_PRIORS", "ignore")
        prior = bmb.Prior("Normal", mu=0, sigma=1)
        bmb.Model("continuous1 ~ continuous2", data_random_n100, priors={"TYPO": prior})
        assert not [w for w in recwarn.list if "Unused name" in str(w.message)]

    @pytest.mark.parametrize(
        "formula, parameter_name",
        [
            (bmb.Formula("continuous1 ~ continuous2", "sigma ~ continuous2"), "sigma"),
            (
                bmb.Formula("continuous1 ~ a * continuous2", "a ~ continuous2", nlpars=("a",)),
                "a",
            ),
            (bmb.Formula("continuous1 ~ a * continuous2", "a ~ 1", nlpars=("a",)), "a"),
        ],
    )
    def test_unused_prior_nested_component(
        self, data_random_n100, monkeypatch, formula, parameter_name
    ):
        """Errors identify the owning parameter of an unknown nested prior."""
        monkeypatch.setattr(bmb.config, "UNUSED_PRIORS", "error")
        prior = bmb.Prior("Normal", mu=0, sigma=1)
        with pytest.raises(ValueError, match=rf"{parameter_name}\.TYPO"):
            bmb.Model(formula, data_random_n100, priors={parameter_name: {"TYPO": prior}})

    @pytest.mark.parametrize("component", ["mu", "sigma"])
    def test_set_priors_common_key_matches_model(self, data_random_n100, component):
        """The common prior key targets the same terms at construction and update."""
        prior = bmb.Prior("Normal", mu=0, sigma=7.5)
        priors = {"common": prior} if component == "mu" else {"sigma": {"common": prior}}
        formula = bmb.Formula("continuous1 ~ continuous2", "sigma ~ continuous2")

        via_init = bmb.Model(formula, data_random_n100, priors=priors)
        via_set = bmb.Model(formula, data_random_n100)
        via_set.set_priors(priors=priors)

        assert via_init.parameters[component].intercept_term.prior != prior
        assert via_init.parameters[component].common_terms["continuous2"].prior == prior
        for name in ("Intercept", "continuous2"):
            expected = via_init.parameters[component].terms[name].prior
            assert via_set.parameters[component].terms[name].prior == expected

    def test_common_prior_preserves_explicit_intercept(self, group_data):
        """Updating common slopes leaves the intercept prior unchanged."""
        intercept = bmb.Prior("Normal", mu=3, sigma=2)
        slope = bmb.Prior("Normal", mu=0, sigma=1)
        model = bmb.Model("z ~ x", group_data, priors={"Intercept": intercept})

        model.set_priors(common=slope)

        assert model.parameters["mu"].intercept_term.prior == intercept
        assert model.parameters["mu"].common_terms["x"].prior == slope

    def test_common_prior_includes_full_rank_factor(self, group_data):
        """A full-rank factor remains a common term when the formula omits the intercept."""
        prior = bmb.Prior("Normal", mu=0, sigma=2)
        model = bmb.Model("z ~ 0 + g + x", group_data, priors={"common": prior})

        mu = model.parameters["mu"]
        assert mu.intercept_term is None
        assert mu.common_terms["g"].prior == prior
        assert mu.common_terms["x"].prior == prior

    def test_set_priors_dict_wins_over_arguments(self, data_random_n100):
        """A keyed prior takes precedence over the common argument."""
        # Entries in `priors` take precedence over the `common`/`group_specific` arguments, just as
        # term-specific entries always have.
        keyed = bmb.Prior("Normal", mu=0, sigma=7.5)
        argued = bmb.Prior("Normal", mu=0, sigma=1.5)
        model = bmb.Model("continuous1 ~ continuous2", data_random_n100)
        model.set_priors(priors={"common": keyed}, common=argued)
        assert model.parameters["mu"].terms["continuous2"].prior == keyed

    def test_set_priors_applies_bare_terms_with_several_components(self, data_random_n100):
        """A bare term name updates the parent parameter's prior."""
        # `_set_priors` used to dispatch strictly by component name here, so a bare term name was
        # silently dropped while `Model(priors=...)` applied it.
        prior = bmb.Prior("Normal", mu=0, sigma=7.5)
        formula = bmb.Formula("continuous1 ~ continuous2", "sigma ~ continuous2")
        model = bmb.Model(formula, data_random_n100)
        model.set_priors(priors={"continuous2": prior})
        assert model.parameters["mu"].terms["continuous2"].prior == prior

    @pytest.mark.parametrize("update", [False, True], ids=["construction", "set_priors"])
    def test_named_parameter_prior_takes_precedence(self, data_random_n100, update, monkeypatch):
        """Parameter-specific priors take precedence over bare term names."""
        monkeypatch.setattr(bmb.config, "UNUSED_PRIORS", "error")
        formula = "continuous1 ~ continuous2"
        priors = {
            "mu": {"continuous2": bmb.Prior("Normal", mu=0, sigma=2)},
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "continuous2": bmb.Prior("Normal", mu=0, sigma=3),
        }
        if update:
            model = bmb.Model(formula, data_random_n100)
            model.set_priors(priors)
        else:
            model = bmb.Model(formula, data_random_n100, priors=priors)

        terms = model.parameters["mu"].terms
        assert terms["continuous2"].prior.args["sigma"] == 2
        assert terms["Intercept"].prior.args["sigma"] == 1

    @pytest.mark.parametrize("update", [False, True], ids=["construction", "set_priors"])
    @pytest.mark.parametrize(
        ("family", "parameter"), [("gaussian", "sigma"), ("negativebinomial", "alpha")]
    )
    def test_marginal_parameter_prior(self, data_random_n100, family, parameter, update):
        """Marginal priors can be supplied at construction or updated later."""
        formula = "count2 ~ continuous1"
        prior = bmb.Prior("Uniform", auto_scale=False, lower=1, upper=20)
        if update:
            model = bmb.Model(formula, data_random_n100, family=family)
            model.set_priors({parameter: prior})
        else:
            model = bmb.Model(formula, data_random_n100, family=family, priors={parameter: prior})

        assert model.marginal_parameters[parameter].prior == prior

    def test_auto_scale(self, data_diabetes):
        """Automatic scaling adjusts default priors and preserves user-specified priors."""
        # By default, should scale everything except custom bmb.Prior() objects
        priors = {"BP": bmb.Prior("Cauchy", alpha=1, beta=17.5)}
        model = bmb.Model("BMI ~ S1 + S2 + BP", data_diabetes, priors=priors)
        parent_parameter = model.parameters[model.family.likelihood.parent]
        p1 = parent_parameter.terms["S1"].prior
        p2 = parent_parameter.terms["S2"].prior
        p3 = parent_parameter.terms["BP"].prior
        assert p1.name == p2.name == "Normal"
        assert 0 < p1.args["sigma"] < 1
        assert p2.args["sigma"] > p1.args["sigma"]
        assert p3.name == "Cauchy"
        assert p3.args["beta"] == 17.5

        # With auto_scale off, custom priors are considered.
        priors = {"BP": bmb.Prior("Cauchy", alpha=1, beta=17.5)}
        model = bmb.Model("BMI ~ S1 + S2 + BP", data_diabetes, priors=priors, auto_scale=False)
        parent_parameter = model.parameters[model.family.likelihood.parent]
        p2_off = parent_parameter.terms["S2"].prior
        p3_off = parent_parameter.terms["BP"].prior
        assert p2_off.name == "Flat"
        assert "sigma" not in p2_off.args
        assert p3_off.name == "Cauchy"

    @pytest.mark.parametrize("link", ["logit", "probit"])
    @pytest.mark.parametrize("predictor", ["poly(continuous2, 2)", "bs(continuous2, df=4)"])
    def test_scales_each_column_of_a_bernoulli_predictor(self, data_random_n100, link, predictor):
        """Each Bernoulli basis coefficient uses its own predictor column's scale."""
        # NOTE: Regression test for https://github.com/bambinos/bambi/issues/1088
        model = bmb.Model(
            f"binary_num ~ {predictor}", data_random_n100, family="bernoulli", link=link
        )
        term = model.parameters["p"].common_terms[predictor]

        np.testing.assert_array_equal(term.prior.args["mu"], np.zeros(term.data.shape[1]))
        np.testing.assert_allclose(term.prior.args["sigma"], 1 / term.data.std(axis=0))

    @pytest.mark.parametrize("family", ["gaussian", "t"])
    @pytest.mark.parametrize(
        "response",
        [
            "censored(y, status)",
            "truncated(y, lb=-2, ub=2)",
            "truncated(y, lb=-2)",
            "constrained(y, lb=-2, ub=2)",
            "constrained(y, ub=2)",
        ],
    )
    @pytest.mark.parametrize("explicit", [False, True], ids=["default", "explicit"])
    def test_scale_priors_with_response_metadata(self, family, response, explicit):
        """Response bounds and censoring leave location and scale priors unchanged."""
        data = pd.DataFrame(
            {
                "y": [-1.5, -0.25, 0.5, 1.75],
                "status": ["left", "none", "none", "right"],
                "x": [-1.0, 0.0, 1.0, 2.0],
            }
        )

        def get_prior_args(formula):
            priors = None
            if explicit:
                priors = {
                    "Intercept": bmb.Prior("Normal", mu=2, sigma=3),
                    "x": bmb.Prior("Normal", mu=0, sigma=4),
                    "sigma": bmb.Prior("HalfNormal", sigma=5),
                }
            model = bmb.Model(formula, data, family=family, priors=priors)
            parent = model.parameters[model.family.likelihood.parent]
            intercept = parent.intercept_term.prior
            slope = parent.common_terms["x"].prior
            sigma = model.parameters["sigma"].prior
            return np.array(
                [
                    intercept.args["mu"],
                    intercept.args["sigma"],
                    slope.args["sigma"],
                    sigma.args["sigma"],
                ]
            )

        baseline = get_prior_args("y ~ x")
        transformed = get_prior_args(f"{response} ~ x")
        assert np.isfinite(transformed).all()
        np.testing.assert_allclose(transformed, baseline)

    def test_group_specific_key_in_model(self, data_random_n100):
        """The group-specific prior key supplies the group intercept's prior."""
        gs_prior = bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1))
        model = bmb.Model(
            "continuous1 ~ continuous2 + (1|binary_cat)",
            data_random_n100,
            priors={"group_specific": gs_prior},
        )
        assert model.parameters["mu"].terms["1|binary_cat"].prior == gs_prior

    def test_marginal_coefficient_rejects_term_prior_dictionary(self, decay_data):
        """A marginal nonlinear coefficient requires a single prior."""
        with pytest.raises(ValueError, match="not a valid prior"):
            bmb.Model(
                bmb.Formula("y ~ a * x", nlpars=("a",)),
                decay_data,
                priors={"a": {"Intercept": bmb.Prior("Normal", mu=0, sigma=1)}},
            )

    @pytest.mark.parametrize("basis", ["cr", "tp"])
    @pytest.mark.parametrize("distribution", ["Normal", "StudentT"])
    def test_grouped_spline_rejects_incompatible_curvature_prior(
        self, grouped_smooth_data, basis, distribution
    ):
        """Grouped spline curvature priors must match the coefficient shape."""
        term = f"{basis}(x, df=6, by=group, center=True, shared=False)"
        kwargs = {"nu": 4} if distribution == "StudentT" else {}
        priors = {
            term: {
                "linear": bmb.Prior("Normal", mu=0, sigma=1),
                "curvature": bmb.Prior(
                    distribution, mu=[0, 1], sigma=bmb.Prior("HalfNormal", sigma=1), **kwargs
                ),
            },
        }
        model = bmb.Model(f"y ~ {term}", grouped_smooth_data, priors=priors)

        with pytest.raises(ValueError, match="target shape are incompatible"):
            model.build()


class TestNoncentered:
    def test_component_dict_rejects_unknown_keys(self, data_random_n100):
        """Noncentering settings must refer to model parameters."""
        with pytest.raises(ValueError, match=r"Unknown parameter name\(s\) in `noncentered`"):
            bmb.Model(
                "continuous1 ~ 1 + (1|binary_cat)",
                data_random_n100,
                noncentered={"vv": True},
            )

    def test_unsupported_noncentered_prior_raises(self, data_random_n100):
        """The error lists supported priors and explains how to use the centered parametrization."""
        prior = bmb.Prior(
            "SkewNormal",
            alpha=2,
            mu=0,
            sigma=bmb.Prior("HalfNormal", sigma=1),
            noncentered=True,
        )
        model = bmb.Model(
            "continuous1 ~ continuous2 + (continuous2|binary_cat)",
            data_random_n100,
            priors={"continuous2|binary_cat": prior},
        )

        with pytest.raises(NotImplementedError, match=r"SkewNormal.*noncentered=False") as exc:
            model.build()

        assert ", ".join(NONCENTERED_DISTRIBUTIONS) in str(exc.value)


class TestAliases:
    def test_set_alias_distributional_model_errors(self, data_random_n100):
        """Distributional aliases must follow the parameter and term hierarchy."""
        formula = bmb.Formula("continuous1 ~ continuous2", "sigma ~ continuous2")
        model = bmb.Model(formula, data_random_n100)

        # Term names must be nested under the name of the parameter they belong to
        with pytest.raises(ValueError, match="'continuous2' is not a parameter of the model"):
            model.set_alias({"continuous2": "b"})

        with pytest.raises(TypeError, match="aliases for the parameter 'mu' must be a dictionary"):
            model.set_alias({"mu": "m"})

        with pytest.raises(TypeError, match="The alias for 'continuous1' must be a string"):
            model.set_alias({"continuous1": {"continuous1": "response"}})

    def test_alias_unknown_names_and_types(self, data_random_n100):
        """Alias validation reports unknown names and invalid value types."""
        formula = bmb.Formula(
            "continuous1 ~ a * continuous2", "a ~ 1 + (1 | categorical1)", nlpars=("a",)
        )
        model = bmb.Model(formula, data_random_n100, center_predictors=True, noncentered=True)

        with pytest.raises(ValueError, match="'absent' is not a parameter of the model"):
            model.set_alias({"absent": {"Intercept": "other"}})

        with pytest.warns(UserWarning, match="their aliases were not assigned: missing"):
            model.set_alias({"a": {"missing": "unused"}})

        with pytest.raises(AssertionError, match="Alias must be a string"):
            model.set_alias({"mu": {"mu": 5}})

        with pytest.raises(ValueError, match="must be a dictionary"):
            model.set_alias("a")

        with pytest.raises(TypeError, match="The alias for 'sigma' must be a string"):
            model.set_alias({"sigma": {"sigma": "noise"}})

    def test_alias_collision_is_rejected_by_backend(self, data_random_n100):
        """A coefficient alias cannot reuse a model variable's name."""
        model = bmb.Model("continuous1 ~ continuous2", data_random_n100)
        model.set_alias({"continuous2": "mu"})

        with pytest.raises(ValueError, match="already exists"):
            model.build()


class TestRepresentations:
    def test_model_summary_conditional_parameters_before_marginal(self):
        """The summary lists conditional parameters before marginal parameters."""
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
                    Intercept ~ Normal(mu: 0, sigma: 5) (with centered predictors)
                    x ~ Normal(mu: 0, sigma: 1)

            sigma (link: log)
                Common-level effects
                    sigma_Intercept ~ Normal(mu: 0, sigma: 1) (with centered predictors)
                    sigma_z ~ Normal(mu: 0, sigma: 1)

            nu ~ Gamma(alpha: 2, beta: 0.1)
        """).strip("\n")
        assert str(model) == expected
        assert repr(model) == expected

    def test_model_summary_nonlinear_coefficients(self):
        """The summary includes the priors for nonlinear coefficients."""
        data = pd.DataFrame({"y": [1, 2, 3, 4], "x": [0, 1, 2, 3], "z": [1, 0, 1, 0]})
        model = bmb.Model(
            bmb.Formula("y ~ a + b * x", "a ~ 1 + z", nlpars=("a", "b")),
            data,
            center_predictors=False,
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

    def test_model_summary_distributional_group_effects_and_aliases(self):
        """The summary shows group effects and aliases for each distributional parameter."""
        data = pd.DataFrame(
            {
                "y": [1.0, 2.0, 1.5, 3.0, 2.5, 5.0],
                "x": [0.0, 1.0, 2.0, 0.5, 1.5, 2.5],
                "treatment": ["control", "active"] * 3,
                "site": ["a", "a", "b", "b", "c", "c"],
                "exposure": [0.0, 0.1, 0.2, 0.0, 0.1, 0.2],
            }
        )
        formula = bmb.Formula(
            "y ~ x * treatment + (1 + x | site) + offset(exposure)",
            "sigma ~ 0 + treatment + (1 | site)",
        )
        priors = {
            "mu": {
                "Intercept": bmb.Prior("Normal", mu=0, sigma=2),
                "common": bmb.Prior("Normal", mu=0, sigma=1),
                "group_specific": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1)),
            },
            "sigma": {
                "treatment": bmb.Prior("Normal", mu=0, sigma=0.5),
                "1|site": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=0.5)),
            },
            "nu": bmb.Prior("Gamma", alpha=2, beta=0.1),
        }
        model = bmb.Model(
            formula,
            data,
            family="t",
            link={"mu": "identity", "sigma": "logexpm1", "nu": "log"},
            priors=priors,
        )
        model.set_alias(
            {
                "mu": {"mu": "location", "x": "slope", "1|site": "site_intercept"},
                "sigma": {"sigma": "scale", "1|site": "site_scale"},
                "nu": "degrees_of_freedom",
            }
        )

        expected = textwrap.dedent("""
        Observations: 6
              Family: t
             Formula: y ~ x * treatment + (1 + x | site) + offset(exposure)
                      sigma ~ 0 + treatment + (1 | site)

        Parameters:
            location (link: identity)
                Common-level effects
                    Intercept ~ Normal(mu: 0, sigma: 2) (with centered predictors)
                    slope ~ Normal(mu: 0, sigma: 1)
                    treatment ~ Normal(mu: 0, sigma: 1)
                    x:treatment ~ Normal(mu: 0, sigma: 1)

                Group-level effects
                    site_intercept ~ Normal(mu: 0, sigma: HalfNormal(sigma: 1))
                    x|site ~ Normal(mu: 0, sigma: HalfNormal(sigma: 1))

                Offset effects
                    offset(exposure) ~ 1

            scale (link: logexpm1)
                Common-level effects
                    sigma_treatment ~ Normal(mu: 0, sigma: 0.5)

                Group-level effects
                    site_scale ~ Normal(mu: 0, sigma: HalfNormal(sigma: 0.5))

            degrees_of_freedom ~ Gamma(alpha: 2, beta: 0.1)
        """).strip("\n")
        assert str(model) == expected

    def test_model_summary_nonlinear_mean_and_scale(self):
        """The summary describes nonlinear predictors for both mean and scale."""
        data = pd.DataFrame(
            {
                "y": [1.0, 0.8, 0.7, 0.5, 0.6, 0.4],
                "x": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5],
                "z": [0.0, 1.0] * 3,
                "site": ["a", "a", "b", "b", "c", "c"],
            }
        )
        formula = bmb.Formula(
            "y ~ z + nl(amplitude * exp(-rate * x))",
            "sigma ~ 0 + nl(log(noise + 0.1 * mu**2))",
            "rate ~ 1 + z + (1 | site)",
            nlpars=("amplitude", "noise", "rate"),
        )
        priors = {
            "mu": {
                "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
                "common": bmb.Prior("Normal", mu=0, sigma=1),
            },
            "amplitude": bmb.Prior("HalfNormal", sigma=2),
            "noise": bmb.Prior("HalfNormal", sigma=0.5),
            "rate": {
                "Intercept": bmb.Prior("Normal", mu=0.5, sigma=0.5),
                "z": bmb.Prior("Normal", mu=0, sigma=0.5),
                "1|site": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=0.5)),
            },
        }
        model = bmb.Model(
            formula, data, family="gaussian", link={"mu": "identity", "sigma": "log"}, priors=priors
        )

        expected = textwrap.dedent("""
        Observations: 6
              Family: gaussian
             Formula: y ~ z + nl(amplitude * exp(-rate * x))
                      sigma ~ 0 + nl(log(noise + 0.1 * mu**2))
                      rate ~ 1 + z + (1 | site)

        Parameters:
            mu (link: identity)
                Expression: + (amplitude * exp(-rate * x))

                Common-level effects
                    Intercept ~ Normal(mu: 0, sigma: 1) (with centered predictors)
                    z ~ Normal(mu: 0, sigma: 1)

            sigma (link: log)
                Expression: + (log(noise + 0.1 * mu ** 2))

        Nonlinear:
            rate
                Common-level effects
                    rate_Intercept ~ Normal(mu: 0.5, sigma: 0.5) (with centered predictors)
                    rate_z ~ Normal(mu: 0, sigma: 0.5)

                Group-level effects
                    rate_1|site ~ Normal(mu: 0, sigma: HalfNormal(sigma: 0.5))

            amplitude ~ HalfNormal(sigma: 2)
            noise ~ HalfNormal(sigma: 0.5)
        """).strip("\n")
        assert str(model) == expected

    def test_model_summary_hsgp_and_spline(self, decay_data):
        """The summary includes priors for Gaussian process and spline terms."""
        data = decay_data.rename(columns={"x": "elapsed_time", "z": "temperature"})
        data = data.assign(calibration_offset=data["elapsed_time"] / 10)
        formula = (
            "y ~ hsgp(elapsed_time, m=4, c=1.5) + cr(temperature, df=4) "
            "+ offset(calibration_offset)"
        )
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=2),
            "hsgp(elapsed_time, m=4, c=1.5)": {
                "sigma": bmb.Prior("Exponential", lam=1),
                "ell": bmb.Prior("InverseGamma", alpha=3, beta=2),
            },
            "cr(temperature, df=4)": {
                "linear": bmb.Prior("Normal", mu=0, sigma=1),
                "curvature": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1)),
            },
            "sigma": bmb.Prior("HalfNormal", sigma=1),
        }
        model = bmb.Model(formula, data, family="gaussian", link="identity", priors=priors)

        expected = textwrap.dedent("""
        Observations: 100
              Family: gaussian
             Formula: y ~ hsgp(elapsed_time, m=4, c=1.5) + cr(temperature, df=4) +
                      offset(calibration_offset)

        Parameters:
            mu (link: identity)
                Common-level effects
                    Intercept ~ Normal(mu: 0, sigma: 2)

                Offset effects
                    offset(calibration_offset) ~ 1

                HSGP contributions
                    hsgp(elapsed_time, m=4, c=1.5)
                        cov: ExpQuad
                        sigma ~ Exponential(lam: 1)
                        ell ~ InverseGamma(alpha: 3, beta: 2)

                Smooth contributions
                    cr(temperature, df=4)
                        linear ~ Normal(mu: 0, sigma: 1)
                        curvature ~ Normal(mu: 0, sigma: HalfNormal(sigma: 1))

            sigma ~ HalfNormal(sigma: 1)
        """).strip("\n")
        assert str(model) == expected


class TestFamilies:
    def test_bernoulli_bad_numeric(self, data_n100):
        """Numeric Bernoulli outcomes must be zero or one."""
        error_msg = "Numeric response must be all 0 and 1 for 'bernoulli' family"
        with pytest.raises(ValueError, match=error_msg):
            model = bmb.Model("y1 ~ y2", data_n100, family="bernoulli")
            model.build()

    @pytest.mark.parametrize("categories", [1, 2])
    @pytest.mark.parametrize(
        "additionals", [(), ("delta ~ x",), ("alpha ~ x", "delta ~ x"), ("delta ~ nl(x)",)]
    )
    def test_ordered_stereotype_requires_three_response_categories(self, categories, additionals):
        """Ordered stereotype models need at least three response categories."""
        data = pd.DataFrame(
            {
                "y": pd.Categorical(np.arange(6) % categories, ordered=True),
                "x": np.linspace(-1, 1, 6),
            }
        )
        with pytest.raises(
            ValueError, match="'osm' family requires at least three response categories"
        ):
            bmb.Model(bmb.Formula("y ~ 0 + x", *additionals), data, family="osm")

    def test_custom_family_requires_valid_auxiliary_prior(self, data_random_n100):
        """A custom family needs a valid prior for each marginal auxiliary parameter."""
        likelihood = bmb.Likelihood("Normal", params=["mu", "sigma"], parent="mu")
        family = bmb.Family("MyNormal", likelihood, "identity")
        # Required prior is missing
        with pytest.raises(ValueError, match="The parameter 'sigma' needs a prior."):
            bmb.Model("continuous1 ~ continuous2", data_random_n100, family=family)

        with pytest.raises(ValueError, match="'Whatever' is not a valid prior."):
            bmb.Model(
                "continuous1 ~ continuous2",
                data_random_n100,
                family=family,
                priors={"sigma": "Whatever"},
            )


class TestPotentials:
    def test_intercept_potential(self):
        """A potential constrains the intercept on the original predictor scale."""
        data = pd.DataFrame({"x": [8, 10, 12], "y": [2, 3, 4]})
        model = bmb.Model("y ~ x", data, potentials=[("Intercept", lambda a: -(a**2))])
        model.build()
        graph = model.backend.model

        value = graph["pot_0"].eval({graph["Intercept"]: 3.0})

        assert value == -9

    @pytest.mark.parametrize(
        ("potential", "error", "message"),
        [
            (("not_a_variable", lambda x: x), ValueError, "not found.*not_a_variable.*Intercept"),
            (("Intercept", 1), TypeError, "must be callable"),
        ],
        ids=["unknown-variable", "non-callable"],
    )
    def test_invalid_potential(self, data_random_n100, potential, error, message):
        """Potentials require existing model variables and a callable."""
        model = bmb.Model("continuous1 ~ continuous2", data_random_n100, potentials=[potential])

        with pytest.raises(error, match=message):
            model.build()


class TestDeprecated:
    @pytest.mark.parametrize(
        ("deprecated_name", "replacement_name"),
        [
            ("components", "parameters"),
            ("distributional_components", "conditional_parameters"),
            ("constant_components", "marginal_parameters"),
        ],
    )
    def test_deprecated_component_properties(self, deprecated_name, replacement_name):
        """Legacy component properties warn and return their replacement values."""
        data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [0.0, 1.0, 2.0]})
        model = bmb.Model("y ~ x", data)

        message = f"'{deprecated_name}'.*'{replacement_name}'"
        with pytest.warns(FutureWarning, match=message) as record:
            value = getattr(model, deprecated_name)

        assert value == getattr(model, replacement_name)
        assert record[0].filename == __file__

    def test_deprecated_response_component(self):
        """The legacy response adapter warns and exposes the original term and model."""
        data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [0.0, 1.0, 2.0]})
        model = bmb.Model("y ~ x", data)

        with pytest.warns(FutureWarning, match="'response_component'.*'response_term'") as record:
            response_component = model.response_component

        assert response_component.term is model.response_term
        assert response_component.response.term.term is model.response_term.term
        assert response_component.spec is model
        # The warning's stacklevel should point to the caller's file.
        assert record[0].filename == __file__

    @pytest.mark.parametrize("family", ["multinomial", "dirichlet_multinomial"])
    def test_c_response_is_deprecated_alias_for_counts(self, family):
        """Legacy multivariate count responses warn and use the counts transformation."""
        data = pd.DataFrame(
            {
                "y1": [1, 2, 3],
                "y2": [3, 4, 3],
                "x": [0.0, 1.0, 2.0],
            }
        )

        with pytest.warns(FutureWarning, match="Use 'counts") as record:
            model = bmb.Model(bmb.Formula("c(y1, y2) ~ x"), data, family=family)

        assert record[0].filename == __file__
        assert model.formula.main == "counts(y1, y2) ~ x"
        assert isinstance(model.response_term, ResponseTerm)
        assert model.response_term.name == "y1_y2"

    @pytest.mark.parametrize("family", ["multinomial", "dirichlet_multinomial"])
    def test_counts_response_and_c_predictor_do_not_warn(self, family):
        """The counts response and c predictor can be used together without a warning."""
        data = pd.DataFrame(
            {"y1": [1, 2, 3], "y2": [3, 4, 3], "x1": [0.0, 1.0, 2.0], "x2": [2.0, 1.0, 0.0]}
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = bmb.Model("counts(y1, y2) ~ c(x1, x2)", data, family=family)
            model.build()

        assert [warning for warning in caught if warning.category is FutureWarning] == []
        assert model.response_term.name == "y1_y2"
        assert model.response_term.is_counts is True
        parameter = model.conditional_parameters[model.family.likelihood.parent]
        assert "c(x1, x2)" in parameter.common_terms

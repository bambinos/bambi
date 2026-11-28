from pytensor.sparse import StructuredDot
from tests.helpers import graph_contains_op
import numpy as np
import pandas as pd
import pytest
import bambi as bmb
from bambi.backend.pymc.parameters import remove_group_specific_contributions
from bambi.terms import CommonTerm, GroupSpecificTerm
from tests.helpers import assert_ip_dlogp


def test_distribute_group_specific_effect_over(data_diabetes):
    # 163 unique levels of BMI in data_diabetes
    # With intercept
    model = bmb.Model("BP ~ (C(age_grp)|BMI)", data_diabetes)

    # Treatment encoding because of the intercept
    levels = sorted(list(data_diabetes["age_grp"].unique()))[1:]
    levels = [str(level) for level in levels]
    parent_parameter = model.parameters[model.family.likelihood.parent]
    assert "C(age_grp)|BMI" in parent_parameter.terms
    assert "1|BMI" in parent_parameter.terms
    assert parent_parameter.terms["C(age_grp)|BMI"].expr.levels == levels

    # This is equal to the sub-matrix of Z that corresponds to this term.
    # 442 is the number of observations. 163 the number of groups.
    # 2 is the number of levels of the categorical variable 'C(age_grp)' after removing
    # the reference level. Then the number of columns is 326 = 163 * 2.
    assert parent_parameter.terms["C(age_grp)|BMI"].data.shape == (442, 326)

    # Without intercept. Reference level is not removed.
    model = bmb.Model("BP ~ (0 + C(age_grp)|BMI)", data_diabetes)
    parent_parameter = model.parameters[model.family.likelihood.parent]
    assert "C(age_grp)|BMI" in parent_parameter.terms
    assert not "1|BMI" in parent_parameter.terms
    assert parent_parameter.terms["C(age_grp)|BMI"].data.shape == (442, 489)


def test_additive_and_group_specific_terms_share_predictor_data():
    data = pd.DataFrame(
        {
            "y": np.linspace(0, 1, 24),
            "g": np.tile(["u", "v"], 12),
            "h": np.tile(["a", "b", "c"], 8),
        }
    )

    model = bmb.Model("y ~ g + (g|h)", data)
    model.build()

    pymc_model = model.backend.model
    assert pymc_model.named_vars_to_dims["g_data"] == ("__obs__", "g_dim_reduced")
    assert "g_2_data" not in pymc_model.named_vars
    assert_ip_dlogp(model)


def test_model_term_names_property(data_diabetes):
    model = bmb.Model("BMI ~ age_grp + BP + S1", data_diabetes)
    parent_parameter = model.parameters[model.family.likelihood.parent]
    assert parent_parameter.intercept_term.name == "Intercept"
    assert set(parent_parameter.common_terms) == {"age_grp", "BP", "S1"}


def test_model_term_names_property_interaction(data_crossed):
    data_crossed["fourcats"] = sum([[x] * 10 for x in ["a", "b", "c", "d"]], list()) * 3
    model = bmb.Model("Y ~ threecats*fourcats", data_crossed)
    parent_parameter = model.parameters[model.family.likelihood.parent]
    assert parent_parameter.intercept_term.name == "Intercept"
    assert set(parent_parameter.common_terms) == {
        "threecats",
        "fourcats",
        "threecats:fourcats",
    }


def test_model_terms_levels_interaction(data_crossed):
    data_crossed["fourcats"] = sum([[x] * 10 for x in ["a", "b", "c", "d"]], list()) * 3
    model = bmb.Model("Y ~ threecats*fourcats", data_crossed)

    assert model.parameters[model.family.likelihood.parent].terms["threecats:fourcats"].levels == [
        "b, b",
        "b, c",
        "b, d",
        "c, b",
        "c, c",
        "c, d",
    ]


def test_model_terms_levels():
    rng = np.random.default_rng(121195)
    data = pd.DataFrame(
        {
            "y": rng.normal(size=50),
            "x": rng.normal(size=50),
            "z": np.repeat([f"Group {x}" for x in ["1", "2", "3", "1", "2"]], 10),
            "time": list(range(1, 11)) * 5,
            "subject": np.repeat([f"Subject {x}" for x in range(1, 6)], 10),
        }
    )
    model = bmb.Model("y ~ x + z + time + (time|subject)", data)
    parent_parameter = model.parameters[model.family.likelihood.parent]
    assert parent_parameter.terms["z"].levels == ["Group 2", "Group 3"]
    assert parent_parameter.terms["1|subject"].groups == [f"Subject {x}" for x in range(1, 6)]
    assert parent_parameter.terms["time|subject"].groups == [f"Subject {x}" for x in range(1, 6)]


def test_model_term_classes():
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
    assert isinstance(parent_parameter.terms["x"], CommonTerm)
    assert isinstance(parent_parameter.terms["g"], CommonTerm)
    assert isinstance(parent_parameter.terms["x:g"], CommonTerm)
    assert isinstance(parent_parameter.terms["1|s"], GroupSpecificTerm)
    assert isinstance(parent_parameter.terms["x|s"], GroupSpecificTerm)

    # Also check 'categorical' attribute is right
    assert parent_parameter.terms["g"].categorical


def test_constant_terms():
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


def test_1d_group_specific(data_random_n100):
    # Since there's 1|g, there's only one column for x|g
    # We need to ensure x|g is of shape (100,) and not of shape (100, 1)
    # We do so by checking the mean is (100, ) because shape of x|g still returns (100, 1)
    # The difference is that we do .squeeze() on it after creation.
    model = bmb.Model("continuous1 ~ (binary_cat|categorical1)", data_random_n100)
    model.build()
    assert model.backend.model["mu"].shape.eval() == (100,)


@pytest.mark.parametrize("sparse_dot", [False, True])
def test_prune_discards_group_specific_predictors(monkeypatch, sparse_dot):
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)
    data = pd.DataFrame(
        {
            "y": [0.1, -0.1, 0.2, -0.2],
            "x": [1, 2, 3, 4],
            "group": ["a", "b", "a", "b"],
        }
    )
    model = bmb.Model("y ~ 1 + (1 + x|group)", data)
    model.build()

    assert not any(name.endswith("__selected") for name in model.backend.model.named_vars)
    assert not hasattr(model.backend.model, "__bambi_metadata__")
    assert "mu" in model.backend._group_specific_state.parameters

    reduced_model = remove_group_specific_contributions(
        model.backend._group_specific_state,
        model.backend.model,
    )

    if sparse_dot:
        assert "1|group_data" not in reduced_model.named_vars
        assert "x|group_data" not in reduced_model.named_vars
    else:
        assert "group__idx" not in reduced_model.named_vars
        assert "x_data" not in reduced_model.named_vars
    assert "1|group" not in reduced_model.named_vars
    assert "x|group" not in reduced_model.named_vars


class TestGaussian:
    def test_many_common_many_group_specific(self, data_crossed):
        # Comparing implicit/explicit intercepts for group specific effects work the same way.
        terms0 = [
            "continuous",
            "dummy",
            "threecats",
            "(threecats|subj)",
            "(1|item)",
            "(0 + continuous|item)",
            "(dummy|item)",
            "(threecats|site)",
        ]
        terms1 = [
            "continuous",
            "dummy",
            "threecats",
            "(threecats|subj)",
            "(continuous|item)",
            "(dummy|item)",
            "(threecats|site)",
        ]

        model0 = bmb.Model("Y ~ " + " + ".join(terms0), data_crossed)
        model0.build()
        assert_ip_dlogp(model0)

        model1 = bmb.Model("Y ~ " + " + ".join(terms1), data_crossed)
        model1.build()
        assert_ip_dlogp(model1)

        # Check that the group specific effects design matrices have the same shape
        X0 = pd.concat(
            [
                pd.DataFrame(term.data.toarray())
                for term in model0.parameters["mu"].group_specific_terms.values()
            ],
            axis=1,
        )
        X1 = pd.concat(
            [
                pd.DataFrame(term.data.toarray())
                for term in model1.parameters["mu"].group_specific_terms.values()
            ],
            axis=1,
        )
        assert X0.shape == X1.shape

        # check that the group specific effect design matrix contain the same columns,
        # even if term names / columns names / order of columns is different
        X0_set = set(tuple(X0.iloc[:, i]) for i in range(len(X0.columns)))
        X1_set = set(tuple(X1.iloc[:, i]) for i in range(len(X1.columns)))
        assert X0_set == X1_set

        # check that common effect design matrices are the same,
        # even if term names / level names / order of columns is different
        X0_list = []
        X1_list = []
        for term in model0.parameters["mu"].common_terms.values():
            if term.levels is not None:
                for level_idx in range(len(term.levels)):
                    X0_list.append(tuple(term.data[:, level_idx]))
            else:
                X0_list.append(tuple(term.data))

        for term in model1.parameters["mu"].common_terms.values():
            if term.levels is not None:
                for level_idx in range(len(term.levels)):
                    X1_list.append(tuple(term.data[:, level_idx]))
            else:
                X1_list.append(tuple(term.data))

        assert set(X0_list) == set(X1_list)

        # check that models have same priors for common effects
        priors0 = {
            x.name: x.prior.args
            for x in model0.parameters["mu"].terms.values()
            if not isinstance(x, GroupSpecificTerm)
        }
        priors1 = {
            x.name: x.prior.args
            for x in model1.parameters["mu"].terms.values()
            if not isinstance(x, GroupSpecificTerm)
        }

        # check dictionary keys
        assert set(priors0) == set(priors1)

        # check dictionary values
        def dicts_close(a, b):
            if set(a) != set(b):
                return False
            else:
                return [np.allclose(a[x], b[x], atol=0, rtol=0.01) for x in a.keys()]

        assert all([dicts_close(priors0[x], priors1[x]) for x in priors0.keys()])

        # check that fit and add models have same priors for group specific effects
        priors0 = {
            x.name: x.prior.args["sigma"].args
            for x in model0.parameters["mu"].group_specific_terms.values()
        }
        priors1 = {
            x.name: x.prior.args["sigma"].args
            for x in model1.parameters["mu"].group_specific_terms.values()
        }

        # check dictionary keys
        assert set(priors0) == set(priors1)

        # check dictionary values
        def dicts_close(a, b):
            if set(a) != set(b):
                return False
            else:
                return [np.allclose(a[x], b[x], atol=0, rtol=0.01) for x in a.keys()]

        assert all([dicts_close(priors0[x], priors1[x]) for x in priors0.keys()])

    def test_cell_means_with_many_group_specific_effects(self, data_crossed):
        # Group specific intercepts are added in different way, but the final result should be the same.
        terms0 = [
            "0",
            "threecats",
            "(threecats|subj)",
            "(1|subj)",
            "(0 + continuous|item)",
            "(dummy|item)",
            "(0 + threecats|site)",
            "(1|site)",
        ]

        terms1 = [
            "0",
            "threecats",
            "(threecats|subj)",
            "(continuous|item)",
            "(dummy|item)",
            "(threecats|site)",
        ]
        model0 = bmb.Model("Y ~ " + " + ".join(terms0), data_crossed)
        model0.build()
        assert_ip_dlogp(model0)

        model1 = bmb.Model("Y ~ " + " + ".join(terms1), data_crossed)
        model1.build()
        assert_ip_dlogp(model1)

        # check that the group specific effects design matrices have the same shape
        X0 = pd.concat(
            [
                pd.DataFrame(term.data.toarray())
                for term in model0.parameters["mu"].group_specific_terms.values()
            ],
            axis=1,
        )
        X1 = pd.concat(
            [
                pd.DataFrame(term.data.toarray())
                for term in model0.parameters["mu"].group_specific_terms.values()
            ],
            axis=1,
        )
        assert X0.shape == X1.shape

        # check that the group specific effect design matrix contain the same columns,
        # even if term names / columns names / order of columns is different
        X0_set = set(tuple(X0.iloc[:, i]) for i in range(len(X0.columns)))
        X1_set = set(tuple(X1.iloc[:, i]) for i in range(len(X1.columns)))
        assert X0_set == X1_set

        # check that common effect design matrices are the same,
        # even if term names / level names / order of columns is different
        X0 = set(
            [
                tuple(t.data[:, lev])
                for t in model0.parameters["mu"].common_terms.values()
                for lev in range(len(t.levels))
            ]
        )
        X1 = set(
            [
                tuple(t.data[:, lev])
                for t in model1.parameters["mu"].common_terms.values()
                for lev in range(len(t.levels))
            ]
        )
        assert X0 == X1

        # check that fit and add models have same priors for common effects
        priors0 = {
            x.name: x.prior.args
            for x in model0.parameters["mu"].terms.values()
            if not isinstance(x, GroupSpecificTerm)
        }
        priors1 = {
            x.name: x.prior.args
            for x in model1.parameters["mu"].terms.values()
            if not isinstance(x, GroupSpecificTerm)
        }
        assert set(priors0) == set(priors1)

        # check that fit and add models have same priors for group specific effects
        priors0 = {
            x.name: x.prior.args["sigma"].args
            for x in model0.parameters["mu"].terms.values()
            if isinstance(x, GroupSpecificTerm)
        }
        priors1 = {
            x.name: x.prior.args["sigma"].args
            for x in model1.parameters["mu"].terms.values()
            if isinstance(x, GroupSpecificTerm)
        }
        assert set(priors0) == set(priors1)


def test_poisson_formula_order_preserves_design_and_priors(data_crossed):
    data_crossed["count"] = (data_crossed["Y"] - data_crossed["Y"].min()).round()
    model0 = bmb.Model("count ~ dummy + continuous + threecats", data_crossed, family="poisson")
    model0.build()
    assert_ip_dlogp(model0)

    model1 = bmb.Model("count ~ threecats + continuous + dummy", data_crossed, family="poisson")
    model1.build()
    assert_ip_dlogp(model1)

    # check that term names agree
    assert set(model0.parameters["mu"].terms) == set(model1.parameters["mu"].terms)

    # check that common effect design matrices are the same,
    # even if term names / level names / order of columns is different

    X0_list = []
    X1_list = []
    for term in model0.parameters["mu"].common_terms.values():
        if term.levels is not None:
            for level_idx in range(len(term.levels)):
                X0_list.append(tuple(term.data[:, level_idx]))
        else:
            X0_list.append(tuple(term.data))

    for term in model1.parameters["mu"].common_terms.values():
        if term.levels is not None:
            for level_idx in range(len(term.levels)):
                X1_list.append(tuple(term.data[:, level_idx]))
        else:
            X1_list.append(tuple(term.data))

    assert set(X0_list) == set(X1_list)

    # check that models have same priors for common effects
    priors0 = {
        x.name: x.prior.args
        for x in model0.parameters["mu"].terms.values()
        if not isinstance(x, GroupSpecificTerm)
    }
    priors1 = {
        x.name: x.prior.args
        for x in model1.parameters["mu"].terms.values()
        if not isinstance(x, GroupSpecificTerm)
    }
    # check dictionary keys
    assert set(priors0) == set(priors1)

    # check dictionary values
    def dicts_close(a, b):
        if set(a) != set(b):
            return False
        else:
            return [np.allclose(a[x], b[x], atol=0, rtol=0.01) for x in a.keys()]

    assert all([dicts_close(priors0[x], priors1[x]) for x in priors0.keys()])


def test_sparse_dot_univariate(monkeypatch):
    rng = np.random.default_rng(121195)
    data = pd.DataFrame(
        {
            "y": rng.normal(size=6),
            "x1": rng.normal(size=6),
            "x2": [1, 1, 0, 0, 1, 1],
            "g1": ["a"] * 3 + ["b"] * 3,
            "g2": ["x", "x", "z", "z", "y", "y"],
        }
    )

    formula = "y ~ x1 + x2 + g1 + (g1|g2) + (x2|g2)"
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", False)
    model_dense = bmb.Model(formula, data)
    model_dense.build()

    monkeypatch.setattr(bmb.config, "SPARSE_DOT", True)
    model_sparse = bmb.Model(formula, data)
    model_sparse.build()

    assert graph_contains_op(model_sparse.backend.model["mu"], StructuredDot)

    logp_dense = model_dense.backend.model.compile_logp()
    dlogp_dense = model_dense.backend.model.compile_dlogp()
    ip_dense = model_dense.backend.model.initial_point()

    logp_sparse = model_sparse.backend.model.compile_logp()
    dlogp_sparse = model_sparse.backend.model.compile_dlogp()
    ip_sparse = model_sparse.backend.model.initial_point()

    # Keys of initial point are equal
    assert set(ip_dense) == set(ip_sparse)

    # Initial point values are equal
    for key in ip_dense:
        assert np.allclose(ip_dense[key], ip_sparse[key])

    # Initial logps and dlogps are equal
    assert np.allclose(logp_dense(ip_dense), logp_sparse(ip_sparse))
    assert np.allclose(dlogp_dense(ip_dense), dlogp_sparse(ip_sparse))


def test_sparse_dot_multivariate(data_inhaler, monkeypatch):
    formula = "rating ~ 1 + period + treat + (1 + treat|subject)"

    monkeypatch.setattr(bmb.config, "SPARSE_DOT", False)
    model_dense = bmb.Model(formula, data_inhaler, family="categorical")
    model_dense.build()

    monkeypatch.setattr(bmb.config, "SPARSE_DOT", True)
    model_sparse = bmb.Model(formula, data_inhaler, family="categorical")
    model_sparse.build()

    assert graph_contains_op(model_sparse.backend.model["p"], StructuredDot)

    logp_dense = model_dense.backend.model.compile_logp()
    dlogp_dense = model_dense.backend.model.compile_dlogp()
    ip_dense = model_dense.backend.model.initial_point()

    logp_sparse = model_sparse.backend.model.compile_logp()
    dlogp_sparse = model_sparse.backend.model.compile_dlogp()
    ip_sparse = model_sparse.backend.model.initial_point()

    # Keys of initial point are equal
    assert set(ip_dense) == set(ip_sparse)

    # Initial point values are equal
    for key in ip_dense:
        assert np.allclose(ip_dense[key], ip_sparse[key])

    # Initial logps and dlogps are equal
    assert np.allclose(logp_dense(ip_dense), logp_sparse(ip_sparse))
    assert np.allclose(dlogp_dense(ip_dense), dlogp_sparse(ip_sparse))

import numpy as np
import pandas as pd
import pytest
import bambi as bmb
from bambi.backend.pymc.parameters import remove_group_specific_contributions
from bambi.terms import CommonTerm, GroupSpecificTerm


def test_model_term_classes(data_random_n100):
    model = bmb.Model(
        "continuous1 ~ continuous2*categorical1 + (continuous2|binary_cat)", data_random_n100
    )

    parent_parameter = model.parameters[model.family.likelihood.parent]
    assert isinstance(parent_parameter.intercept_term, CommonTerm)
    assert parent_parameter.intercept_term.kind == "intercept"
    assert isinstance(parent_parameter.terms["continuous2"], CommonTerm)
    assert isinstance(parent_parameter.terms["categorical1"], CommonTerm)
    assert isinstance(parent_parameter.terms["continuous2:categorical1"], CommonTerm)
    assert isinstance(parent_parameter.terms["1|binary_cat"], GroupSpecificTerm)
    assert isinstance(parent_parameter.terms["continuous2|binary_cat"], GroupSpecificTerm)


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


def test_distribute_group_specific_effect_over(data_diabetes):
    model = bmb.Model("BP ~ (C(age_grp)|BMI)", data_diabetes)
    parent_parameter = model.parameters[model.family.likelihood.parent]

    assert set(parent_parameter.group_specific_terms) == {"C(age_grp)|BMI", "1|BMI"}
    assert isinstance(parent_parameter.terms["C(age_grp)|BMI"], GroupSpecificTerm)
    assert isinstance(parent_parameter.terms["1|BMI"], GroupSpecificTerm)
    assert parent_parameter.terms["1|BMI"].kind == "intercept"

    model = bmb.Model("BP ~ (0 + C(age_grp)|BMI)", data_diabetes)
    parent_parameter = model.parameters[model.family.likelihood.parent]
    assert set(parent_parameter.group_specific_terms) == {"C(age_grp)|BMI"}
    assert isinstance(parent_parameter.terms["C(age_grp)|BMI"], GroupSpecificTerm)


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
        assert {
            "mu__group_specific_data",
            "mu__group_specific_indices",
            "mu__group_specific_indptr",
            "mu__group_specific_ncols",
        } <= model.backend.model.named_vars.keys()
        assert "1|group_data" not in model.backend.model.named_vars
        assert "x|group_data" not in model.backend.model.named_vars
        assert "1|group_data" not in reduced_model.named_vars
        assert "x|group_data" not in reduced_model.named_vars
    else:
        assert "group__idx" not in reduced_model.named_vars
        assert "x_data" not in reduced_model.named_vars

    assert "1|group" not in reduced_model.named_vars
    assert "x|group" not in reduced_model.named_vars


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


def test_1d_group_specific(data_random_n100):
    # Since there's 1|g, there's only one column for x|g
    # We need to ensure x|g is of shape (100,) and not of shape (100, 1)
    # We do so by checking the mean is (100, ) because shape of x|g still returns (100, 1)
    # The difference is that we do .squeeze() on it after creation.
    model = bmb.Model("continuous1 ~ (binary_cat|categorical1)", data_random_n100)
    model.build()
    assert tuple(model.backend.model["mu"].shape.eval()) == (100,)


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

        model1 = bmb.Model("Y ~ " + " + ".join(terms1), data_crossed)
        model1.build()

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

        model1 = bmb.Model("Y ~ " + " + ".join(terms1), data_crossed)
        model1.build()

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

    model1 = bmb.Model("count ~ threecats + continuous + dummy", data_crossed, family="poisson")
    model1.build()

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

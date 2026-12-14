"""Named groups of numeric columns in model formulas."""

import numpy as np
import pytest
from pytensor.graph import ancestors

import bambi as bmb


def test_matrix_term(group_data):
    """A matrix term creates one coefficient vector indexed by its original columns."""
    columns = [f"x{i}" for i in range(10)]
    data = group_data.assign(**{name: group_data.x + i for i, name in enumerate(columns)})
    formula = bmb.Formula("z ~ sensors", terms={"sensors": columns})
    priors = {
        "tau": bmb.Prior("HalfNormal", sigma=1),
        "sensors": bmb.Prior("Normal", mu=0, sigma=bmb.Param("tau")),
    }
    model = bmb.Model(formula, data, priors=priors)

    model.build()

    graph = model.backend.model
    assert set(model.get_covariates()) == set(columns)
    assert graph.coords["sensors_dim"] == tuple(columns)
    assert graph.named_vars_to_dims["sensors"] == ("sensors_dim",)
    assert graph["sensors"] in graph.free_RVs
    assert graph["tau"] in ancestors([graph["sensors"]])
    assert "x9" not in str(model)


@pytest.fixture
def incomplete_data(group_data):
    data = group_data.assign(y=group_data.x**2)
    data.loc[0, "x"] = np.nan
    data.loc[1, "z"] = np.nan
    return data


def test_matrix_term_missing_rows(incomplete_data):
    """Missing values in an auxiliary formula count toward the incomplete rows."""
    formula = bmb.Formula("y ~ c", "sigma ~ sensors", terms={"sensors": ["x", "z"]})

    with pytest.raises(ValueError, match="2 incomplete rows"):
        bmb.Model(formula, incomplete_data)


def test_matrix_term_in_multiple_formulas(incomplete_data):
    """All formulas use the same complete rows and preserve the matrix column order."""
    formula = bmb.Formula("y ~ c * sensors", "sigma ~ sensors", terms={"sensors": ["x", "z"]})
    model = bmb.Model(formula, incomplete_data, dropna=True)

    model.build()

    graph = model.backend.model
    assert model.data.index.tolist() == incomplete_data.index[2:].tolist()
    assert graph.named_vars_to_dims["c:sensors"] == ("c_dim_reduced", "sensors_dim")
    assert graph.coords["sigma_sensors_dim"] == ("x", "z")
    np.testing.assert_array_equal(
        graph["sigma_sensors_data"].get_value(), incomplete_data.loc[2:, ["x", "z"]]
    )


@pytest.mark.parametrize(
    "term, columns",
    [
        ("sensors", ["x"]),
        ("w:sensors", ["z", "x"]),
    ],
)
def test_matrix_slope_dimensions(group_data, term, columns):
    """Common and group-specific slopes retain the matrix axis, even for one column."""
    data = group_data.assign(y=group_data.x**2, w=group_data.z**2)
    formula = bmb.Formula(f"y ~ {term} + ({term} | g)", terms={"sensors": columns})
    model = bmb.Model(formula, data)

    model.build()

    graph = model.backend.model
    assert graph.coords["sensors_dim"] == tuple(columns)
    assert graph.named_vars_to_dims[term] == ("sensors_dim",)
    assert graph.named_vars_to_dims[f"{term}|g"] == ("g_dim", "sensors_dim")


@pytest.mark.parametrize("name", ["mu", "common"])
def test_reserved_matrix_term_names(group_data, name):
    """Matrix term names cannot shadow likelihood parameters or prior keys."""
    formula = bmb.Formula(f"z ~ {name}", terms={name: ["x"]})

    with pytest.raises(ValueError, match=f"Conflicting matrix term names.*{name}"):
        bmb.Model(formula, group_data)


@pytest.mark.parametrize(
    "prior",
    [
        bmb.Prior("MvNormal", mu=np.zeros(3), cov=np.eye(3)),
        bmb.Prior(
            "NormalMixture", w=np.array([0.8, 0.2]), mu=np.zeros(2), sigma=np.array([0.05, 1])
        ),
    ],
)
def test_matrix_prior_parameter_dimensions(group_data, prior):
    """Covariances and mixture weights retain their own dimensions."""
    data = group_data.assign(y=group_data.x**2, z2=group_data.z**2)
    formula = bmb.Formula("y ~ sensors", terms={"sensors": ["x", "z", "z2"]})
    model = bmb.Model(formula, data, priors={"sensors": prior})

    model.build()

    graph = model.backend.model
    assert graph.initial_point()["sensors"].shape == (3,)
    inputs = graph["sensors"].owner.inputs
    if prior.name == "MvNormal":
        np.testing.assert_array_equal(inputs[-1].eval(), prior.args["cov"])
    else:
        np.testing.assert_array_equal(inputs[1].eval(), prior.args["w"])

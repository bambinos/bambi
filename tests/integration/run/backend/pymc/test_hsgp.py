"""Integration tests for HSGP bases and predictions."""

import numpy as np
import pandas as pd
import xarray as xr

import bambi as bmb


def laplace_basis(x, length, size):
    """Return the one-dimensional Laplace eigenfunctions on a fixed domain."""
    orders = np.arange(1, size + 1)
    return np.sin(np.pi * (x[:, None] + length) * orders / (2 * length)) / np.sqrt(length)


def test_hsgp_predicts_using_the_training_domain():
    """Test HSGP predictions retain the training domain for new observations."""
    data = pd.DataFrame({"x": [6.0, 7.0, 8.0, 9.0, 10.0], "y": [0.2, 0.3, 0.1, 0.4, 0.5]})
    term = "hsgp(x, m=3, L=5, centered=True)"
    model = bmb.Model(f"y ~ 0 + {term}", data, priors={term: {"sigma": 1, "ell": 2}, "sigma": 1})
    model.build()

    dims = ("chain", "draw")
    base_weights = np.array([0.2, -0.5, 0.3])
    weights = base_weights + 0.03 * np.arange(10).reshape(2, 5, 1)
    posterior = xr.Dataset({f"{term}_weights": ((*dims, f"{term}_weights_dim"), weights)})
    idata = xr.DataTree.from_dict({"posterior": posterior})
    new_data = pd.DataFrame({"x": [6.5, 7.0, 9.5, 10.5]})

    result = model.predict(idata, data=new_data, inplace=False)
    basis = laplace_basis(new_data["x"].to_numpy() - 8, 5, 3)
    expected = weights @ basis.T

    # The basis remains anchored at the training-domain center.
    assert result["predictions"]["mu"].dims == ("chain", "draw", "__obs__")
    np.testing.assert_allclose(result["predictions"]["mu"], expected)


def test_grouped_hsgp_in_auxiliary_formula_keeps_group_bases():
    """Test grouped HSGP bases remain aligned in a distributional submodel."""
    data = pd.DataFrame(
        {
            "x": [0.0, 2.0, 4.0, 10.0, 12.0, 14.0],
            "group": ["a"] * 3 + ["b"] * 3,
            "y": range(6),
        }
    )

    label = "sigma_hsgp(x, by=group, m=2, L=5, centered=True)"
    model = bmb.Model(
        bmb.Formula("y ~ 1", f"sigma ~ 0 + hsgp(x, by=group, m=2, L=5, centered=True)"),
        data,
        priors={"sigma": {"hsgp(x, by=group, m=2, L=5, centered=True)": {"sigma": 1, "ell": 2}}},
    )
    model.build()

    # Rows index basis coefficients; columns index group levels.
    base_weights = np.array([[0.25, -0.1], [0.4, 0.7]])
    weights = base_weights + 0.02 * np.arange(10).reshape(2, 5, 1, 1)
    posterior = xr.Dataset(
        {
            "Intercept": (("chain", "draw"), np.ones((2, 5))),
            f"{label}_weights": (
                ("chain", "draw", f"{label}_weights_dim", f"{label}_by"),
                weights,
            ),
        },
        coords={f"{label}_by": ["a", "b"]},
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})
    new_data = pd.DataFrame({"x": [13.0, 1.0, 11.0], "group": ["b", "a", "b"]})

    result = model.predict(idata, data=new_data, inplace=False)
    basis = laplace_basis(np.array([1.0, -1.0, -1.0]), 5, 2)
    group_weights = weights[..., [1, 0, 1]]
    expected = np.exp(np.einsum("ij,cdij->cdj", basis.T, group_weights))

    # Group coefficients follow labels, not the order of rows in new data.
    assert result["predictions"]["sigma"].dims == ("chain", "draw", "__obs__")
    assert result["predictions"]["sigma"].shape == (2, 5, len(new_data))
    np.testing.assert_allclose(result["predictions"]["sigma"], expected)

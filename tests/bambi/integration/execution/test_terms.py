import arviz as az

from pytensor.sparse import StructuredDot
from tests.helpers import graph_contains_op
import numpy as np
import pandas as pd
import bambi as bmb


def test_sparse_dot_univariate(monkeypatch, mock_pymc_sample):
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
    dense_gradient = dlogp_dense(ip_dense)
    assert np.isfinite(dense_gradient).all()
    assert np.allclose(dense_gradient, dlogp_sparse(ip_sparse))

    names = {
        "Intercept",
        "Intercept_centered",
        "x1",
        "x2",
        "g1[b]",
        "1|g2_sigma",
        "g1|g2_sigma[b]",
        "x2|g2_sigma",
        "sigma",
        "1|g2[x]",
        "1|g2[y]",
        "1|g2[z]",
        "g1|g2[x, b]",
        "g1|g2[y, b]",
        "g1|g2[z, b]",
        "x2|g2[x]",
        "x2|g2[y]",
        "x2|g2[z]",
    }
    assert set(az.summary(model_dense.fit(chains=2)).index) == names
    assert set(az.summary(model_sparse.fit(chains=2)).index) == names


def test_sparse_dot_multivariate(data_inhaler, monkeypatch, mock_pymc_sample):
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

    dense_names = az.summary(model_dense.fit(chains=2)).index
    sparse_names = az.summary(model_sparse.fit(chains=2)).index
    assert set(dense_names) == set(sparse_names)

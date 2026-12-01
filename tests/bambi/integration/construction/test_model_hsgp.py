from bambi.terms import HSGPTerm
import numpy as np
import pymc as pm
import pytest
import bambi as bmb
from tests.helpers import assert_ip_dlogp


@pytest.mark.parametrize("shape", [(), (1,), (1, 1)])
def test_custom_priors_1d(data_1d_single_group, shape):
    priors = {
        "hsgp(x, c=1.5, m=10)": {
            "sigma": bmb.Prior("Exponential", lam=np.full(shape, 0.75)),
            "ell": bmb.Prior("Exponential", lam=np.full(shape, 1.25)),
        }
    }
    model = bmb.Model("y ~ 0 + hsgp(x, c=1.5, m=10)", data_1d_single_group, priors=priors)
    term = model.parameters["mu"].hsgp_terms["hsgp(x, c=1.5, m=10)"]
    assert isinstance(term, HSGPTerm)
    model.build()

    weights_rv = model.backend.model["hsgp(x, c=1.5, m=10)_weights_raw"]
    ell_rv = model.backend.model["hsgp(x, c=1.5, m=10)_ell"]
    sigma_rv = model.backend.model["hsgp(x, c=1.5, m=10)_sigma"]
    shapes = model.backend.model.eval_rv_shapes()
    assert shapes[weights_rv.name] == (10,)
    assert shapes[ell_rv.name] == ()
    assert shapes[sigma_rv.name] == ()

    # Weird, but this is how we can check it.
    # PyMC asks for lam but then PyTensor uses 1 / lam
    assert 1 / sigma_rv.owner.inputs[-1].eval() == 0.75
    assert 1 / ell_rv.owner.inputs[-1].eval() == 1.25
    assert weights_rv.owner.inputs[-2].eval() == 0  # mu
    assert weights_rv.owner.inputs[-1].eval() == 1  # sigma


def test_custom_priors_2d_by_groups(data_2d_multiple_groups):
    priors = {
        "hsgp(x, y, by=group, c=1.5, m=10, share_cov=False)": {
            "sigma": bmb.Prior("Exponential", lam=5),
            "ell": bmb.Prior("Exponential", lam=2),
        }
    }
    model = bmb.Model(
        "outcome ~ 0 + hsgp(x, y, by=group, c=1.5, m=10, share_cov=False)",
        data_2d_multiple_groups,
        priors=priors,
    )
    model.set_alias({"hsgp(x, y, by=group, c=1.5, m=10, share_cov=False)": "phi"})
    model.build()

    weights_rv = model.backend.model["phi_weights_raw"]
    ell_rv = model.backend.model["phi_ell"]
    sigma_rv = model.backend.model["phi_sigma"]

    shapes = model.backend.model.eval_rv_shapes()
    assert shapes[weights_rv.name] == (100, 3)  # (10x10, 3)
    assert shapes[ell_rv.name] == (3,)
    assert shapes[sigma_rv.name] == (3,)

    # Weird, but this is how we can check it.
    # PyMC asks for lam but then PyTensor uses 1 / lam
    assert 1 / sigma_rv.owner.inputs[-1].eval() == 5
    assert 1 / ell_rv.owner.inputs[-1].eval() == 2
    assert weights_rv.owner.inputs[-2].eval() == 0  # mu
    assert weights_rv.owner.inputs[-1].eval() == 1  # sigma


def test_custom_priors_2d_by_groups_anisotropic(data_2d_multiple_groups):
    priors = {
        "hsgp(x, y, by=group, c=1.5, m=10, share_cov=False, iso=False)": {
            "sigma": bmb.Prior("Exponential", lam=5),
            "ell": bmb.Prior("Exponential", lam=2),
        }
    }
    model = bmb.Model(
        "outcome ~ 0 + hsgp(x, y, by=group, c=1.5, m=10, share_cov=False, iso=False)",
        data_2d_multiple_groups,
        priors=priors,
    )
    model.set_alias({"hsgp(x, y, by=group, c=1.5, m=10, share_cov=False, iso=False)": "phi"})
    model.build()

    weights_rv = model.backend.model["phi_weights_raw"]
    ell_rv = model.backend.model["phi_ell"]
    sigma_rv = model.backend.model["phi_sigma"]

    shapes = model.backend.model.eval_rv_shapes()
    assert shapes[weights_rv.name] == (100, 3)  # (10x10, 3)
    assert shapes[ell_rv.name] == (2, 3)  # (vars_n, groups_n)
    assert shapes[sigma_rv.name] == (3,)  # (groups_n, )

    # Weird, but this is how we can check it.
    # PyMC asks for lam but then PyTensor uses 1 / lam
    assert 1 / sigma_rv.owner.inputs[-1].eval() == 5
    assert 1 / ell_rv.owner.inputs[-1].eval() == 2
    assert weights_rv.owner.inputs[-2].eval() == 0  # mu
    assert weights_rv.owner.inputs[-1].eval() == 1  # sigma


def test_hsgp_contributes_to_conditional_parameter(data_1d_single_group):
    model = bmb.Model("y ~ 0 + hsgp(x, c=1.5, m=10)", data_1d_single_group)
    model.build()
    assert_ip_dlogp(model)
    term = model.parameters["mu"].hsgp_terms["hsgp(x, c=1.5, m=10)"]
    assert isinstance(term, HSGPTerm)

    np.testing.assert_allclose(model.backend.model[f"{term.label}_data"].get_value(), term.data)

    mu, contribution = pm.draw(
        [model.backend.model["mu"], model.backend.model["hsgp(x, c=1.5, m=10)"]]
    )

    np.testing.assert_allclose(mu, contribution)


def test_fixed_covariance_parameters_2d_by_groups(data_2d_multiple_groups):
    term = "hsgp(x, y, by=group, c=1.5, m=10, share_cov=False)"
    priors = {term: {"sigma": 1.5, "ell": 2.0}}
    model = bmb.Model(f"outcome ~ 0 + {term}", data_2d_multiple_groups, priors=priors)

    model.build()
    assert_ip_dlogp(model)

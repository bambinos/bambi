import numpy as np
import pymc as pm
import pytensor.tensor as pt

from bambi.backend.pymc.coords import coords_for_coefficients, coords_for_hyperparameter
from bambi.backend.pymc.utils import get_distribution_from_prior
from bambi.parameters import Hyperparameter, Marginal, MarginalParameter

TRANSFORMS = {"ordered": pm.distributions.transforms.ordered}


def build_marginal_parameter(parameter, family, model: pm.Model):
    if isinstance(parameter.prior, (int, float)):
        return pm.Data(parameter.label, parameter.prior, model=model)

    is_hyperparameter = isinstance(parameter, Hyperparameter)
    dims = None if is_hyperparameter else ()
    param_spec = (
        family.get_param_spec(parameter.name) if isinstance(parameter, MarginalParameter) else None
    )
    if param_spec is not None and param_spec.ndim > 0:
        if param_spec.coefs_dim == "response_cutpoints_reduced":
            dims = tuple(model.__bambi_attrs__["response_coords_cutpoints"])
        else:
            dims = tuple(coords_for_coefficients(param_spec, model))

    dist = get_distribution_from_prior(parameter.prior)

    kwargs = {}
    for key, value in parameter.prior.args.items():
        if key == "transform" and isinstance(value, str):
            kwargs[key] = TRANSFORMS[value]
        elif isinstance(value, np.ndarray) and not is_hyperparameter:
            kwargs[key] = value.squeeze()
        elif isinstance(value, Marginal):
            kwargs[key] = model[value.label]
        else:
            kwargs[key] = value

    if dist is pm.Dirichlet and dims:
        # A scalar concentration applies to every component of the simplex: () -> (K, ).
        shape = tuple(len(model.coords[dim]) for dim in dims)
        kwargs["a"] = pt.broadcast_to(kwargs["a"], shape)
        if shape[-1] == 1:
            # A one-component simplex is fixed at one and it has no free coordinates.
            # This is done manually because PyMC fails to build the initial point for
            # pm.Dirichlet("delta", a=np.ones(1), shape=1) with its default simplex transform.
            return pm.Deterministic(parameter.label, pt.ones(shape), dims=dims, model=model)

    with model:
        rv = dist(parameter.label, **kwargs, dims=dims)

    # Let PyMC infer the prior's shape before naming its axes.
    if is_hyperparameter and rv.ndim and rv.name not in model.named_vars_to_dims:
        coords = coords_for_hyperparameter(parameter.label, rv.type.shape)
        lengths = {dim: rv.shape[i] for i, dim in enumerate(coords) if coords[dim] is None}
        model.add_coords(coords, lengths=lengths)
        model.named_vars_to_dims[rv.name] = tuple(coords)
    return rv

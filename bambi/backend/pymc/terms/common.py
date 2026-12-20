import numpy as np
import pymc as pm
import pytensor.tensor as pt
from pytensor.tensor.random.op import RandomVariable

from bambi.backend.pymc.coords import coords_for_coefficients
from bambi.backend.pymc.terms.coefs import align_prior_arg, build_coefficient_rv, build_distribution
from bambi.backend.pymc.terms.intercept import build_centered_intercept
from bambi.backend.pymc.utils import get_distribution_from_prior
from bambi.backend.pymc.types import Coords
from bambi.backend.pymc.data import predictor_data_name, shape_common_data
from bambi.families.types import ParamSpec
from bambi.parameters import Marginal
from bambi.priors import Prior


def flatten_data(data: pt.Variable, coords: Coords) -> pt.Variable:
    if not coords:
        return data
    # The linear predictor is computed with dot(data, params),
    # so named term dimensions are flattened back into design-matrix columns.
    # (n, C1, C2) -> (n, p_j) for an interaction with p_j = C1 * C2 columns.
    return data.reshape((data.shape[0], -1))


def flatten_param(param: pt.Variable, term_coords: Coords, response_coords: Coords) -> pt.Variable:
    if not term_coords:
        return param

    # Match the flattened term data, keeping the K outputs of the linear predictor.
    # Multivariate linear predictor: (C1, C2, K) -> (p_j, K)
    # Univariate linear predictor:   (C1, C2)    -> (p_j, )
    response_shape = tuple(len(coord) for coord in response_coords.values())
    if response_shape:
        return param.reshape((-1, *response_shape))
    return param.reshape((-1,))


def shape_prior_arg(
    value: np.ndarray | pt.Variable, shape: tuple[int, ...]
) -> np.ndarray | pt.Variable:
    if isinstance(value, pt.Variable):
        return pt.broadcast_to(value, shape)
    return np.broadcast_to(align_prior_arg(value, shape), shape)


def build_coefficient(
    term, term_coords: Coords, response_coords: Coords, model: pm.Model, offset=None
) -> pt.Variable:
    """Build the prior for an intercept or a common coefficient outside a block."""
    coords = term_coords | response_coords
    param_shape = tuple(len(coord) for coord in coords.values())
    dist = get_distribution_from_prior(term.prior)
    op = getattr(dist, "rv_op", None)

    # Only apply shape_prior_arg when all distribution parameters are inherently scalar.
    # ndims_params gives the number of dimensions each parameter requires before
    # broadcasting. Normal has [0, 0] (scalar mu and sigma), MvNormal has [1, 2]
    # (vector mu and matrix cov).
    scalar_params = isinstance(op, RandomVariable) and not any(op.ndims_params)
    kwargs = {}
    for name, value in term.prior.args.items():
        if isinstance(value, Prior):
            value = build_distribution(
                prior=value,
                label=f"{term.label}_{name}",
                dims_factor=(),
                dims_expr=tuple(term_coords),
                dims_output=tuple(response_coords),
                noncentered=False,
                hyperprior_aliases=None,
                model=model,
            )
        elif isinstance(value, Marginal):
            value = model[value.label]
        if scalar_params:
            value = shape_prior_arg(value, param_shape)
        kwargs[name] = value

    if offset is not None:
        with model:
            return build_centered_intercept(term, dist, kwargs, coords, offset)

    noncentered = bool(term.prior.noncentered)
    return build_coefficient_rv(term.prior, term.label, kwargs, tuple(coords), noncentered, model)


def build_common_term(
    term_info, param_spec: ParamSpec, model: pm.Model, coefficient=None
) -> tuple[pt.Variable, pt.Variable]:

    term = term_info.term
    param_name = term.label
    coords = term_info.coords
    data_name = predictor_data_name(term.label, term_info.data_dims, model)

    # Register coords
    if data_name not in model or param_name not in model:
        model.add_coords(coords)

    # Register data
    if data_name not in model:
        data = shape_common_data(term.data, coords)
        pm.Data(data_name, data, dims=term_info.data_dims, model=model)

    # Register parameter
    response_coords = coords_for_coefficients(param_spec, model)

    if coefficient is not None:
        # Restore the term's axes after slicing the block, e.g. (p_j, K) -> (C1, C2, K).
        param_coords = coords | response_coords
        shape = tuple(len(coord) for coord in param_coords.values())
        coefficient = pm.Deterministic(
            param_name, coefficient.reshape(shape), dims=tuple(param_coords), model=model
        )
    elif term.prior is None:
        # R2D2 and R2D2M2 blocks build the coefficient before this step, leaving no term prior.
        coefficient = model[param_name]
    else:
        coefficient = build_coefficient(term, coords, response_coords, model)

    data = flatten_data(model[data_name], coords)
    param = flatten_param(coefficient, coords, response_coords)
    return data, param


def build_common_blocks(parameter, param_spec, model):
    """Build the joint random variables and extract each term's coefficients."""
    if not parameter.blocks:
        return {}

    response = coords_for_coefficients(param_spec, model)
    coefficients = {}

    for name, joint in parameter.named_blocks.items():
        # A categorical or matrix term can contribute several design columns.
        term_columns = {key: parameter.terms[key].term.labels for key in joint.names}
        columns = [label for group in term_columns.values() for label in group]
        shape = (len(columns), *(len(values) for values in response.values()))

        dist = get_distribution_from_prior(joint.prior)
        if not hasattr(dist, "dist"):
            raise ValueError(f"{name} requires a distribution with a PyMC dist method.")

        kwargs = {
            key: model[value.label] if isinstance(value, Marginal) else value
            for key, value in joint.prior.args.items()
        }
        rv = dist.dist(**kwargs)

        # Align from the right to share K outputs across the block's p columns.
        # (K, ) -> (p, K)
        offset = len(shape) - rv.ndim
        if offset < 0 or any(
            size not in (1, shape[i]) for i, size in enumerate(rv.type.shape, start=offset)
        ):
            raise ValueError(
                f"{name} requires a prior broadcastable to {shape}, got {rv.type.shape}."
            )

        # Register the variable before broadcasting to count its log density only once.
        axes = [(f"{name}_column", columns), *response.items()]
        dims = []
        for i, size in enumerate(rv.type.shape, start=offset):
            axis, coords = axes[i]

            # Keep singleton axes when a parameter is shared across columns or logits.
            if size != len(coords):
                axis, coords = f"{name}_shared_{i}", ["shared"]

            if axis not in model.coords:
                model.add_coord(axis, coords)
            dims.append(axis)

        model.register_rv(rv, name, dims=tuple(dims))

        # Split in selection order. The predictor uses the original design order.
        values = pt.broadcast_to(rv, shape)
        start = 0
        for term_name, labels in term_columns.items():
            stop = start + len(labels)
            coefficients[parameter.terms[term_name].label] = values[start:stop]
            start = stop

    return coefficients

"""Tools to build the coefficients of common and group-specific terms."""

import numpy as np
import pymc as pm
import pytensor.tensor as pt

from bambi.backend.pymc.types import Dims
from bambi.backend.pymc.utils import get_distribution_from_prior, loc_scale_transform
from bambi.parameters import Marginal
from bambi.priors import Prior

# LocScaleTransform expects location and scale as the last two inputs of the PyMC RV.
# The following distributions support it.
NONCENTERED_DISTRIBUTIONS = {
    "Normal": pm.Normal,
    "StudentT": pm.StudentT,
    "Laplace": pm.Laplace,
    "Cauchy": pm.Cauchy,
    "Logistic": pm.Logistic,
    "Gumbel": pm.Gumbel,
    "Moyal": pm.Moyal,
    "SkewStudentT": pm.SkewStudentT,
}


def align_prior_arg(value: np.ndarray, shape: tuple[int, ...], group_specific=False) -> np.ndarray:
    """Align a prior argument without expanding axes shared by several coefficients."""
    if value.size == 1:
        return value.reshape(())

    if value.shape == shape:
        return value

    if value.size == np.prod(shape):
        # Flat arguments follow coordinate order, e.g. (G * C * K, ) -> (G, C, K).
        return value.reshape(shape)

    if not group_specific and value.shape == shape[: value.ndim]:
        # Share column scales across K outputs, e.g. (C, ) -> (C, 1) for target (C, K).
        return value.reshape(value.shape + (1,) * (len(shape) - value.ndim))

    if np.broadcast_shapes(value.shape, shape) != shape:
        raise ValueError(f"Cannot broadcast prior argument with shape {value.shape} to {shape}.")

    return value


def build_coefficient_rv(prior, label, kwargs, dims, noncentered, model: pm.Model) -> pt.Variable:
    """Register coefficients, sampled as standardized offsets if they are noncentered."""
    dist = get_distribution_from_prior(prior)

    # With a fixed location and scale there is nothing to gain from the offsets.
    if not noncentered or not any(isinstance(v, pt.TensorVariable) for v in kwargs.values()):
        with model:
            return dist(label, **kwargs, dims=dims)

    if dist not in NONCENTERED_DISTRIBUTIONS.values():
        raise NotImplementedError(
            f"Non-centered parametrization is not supported for {prior.name} priors. "
            f"Supported priors are {', '.join(NONCENTERED_DISTRIBUTIONS)}. "
            "Set noncentered=False on the prior."
        )

    with model:
        rv = dist(label, **kwargs, dims=dims, transform=loc_scale_transform)
    model.__bambi_attrs__["offset_terms"].append(label)
    return rv


def build_distribution(
    prior: Prior,
    label: str,
    dims_factor: Dims,
    dims_expr: Dims,
    dims_output: Dims,
    noncentered: bool,
    hyperprior_aliases: dict[str, str] | None,
    model: pm.Model,
) -> pt.Variable:
    """Build prior distributions for common and group-specific effects.

    For common effects, this function builds only the hyperpriors. For group-specific
    effects, it builds both the coefficients and their hyperpriors, which are shared
    across groups.
    """
    kwargs = {}
    hyperprior_aliases = hyperprior_aliases or {}
    # From slowest to fastest changing
    dims = dims_factor + dims_expr + dims_output
    shape = tuple(len(model.coords[dim]) for dim in dims)

    for name, value in prior.args.items():
        if isinstance(value, Prior):
            # A term's own hyperprior has a name like 1|g_sigma.
            hyperparam_label = f"{label}_{hyperprior_aliases.get(name, name)}"
            kwargs[name] = build_distribution(
                prior=value,
                label=hyperparam_label,
                dims_factor=tuple(),
                dims_expr=dims_expr,
                dims_output=dims_output,
                # Hyperpriors don't inherit the group-specific term's noncentered setting.
                noncentered=False,
                hyperprior_aliases=None,
                model=model,
            )
        elif isinstance(value, Marginal):
            # A shared parameter already exists under its own name or alias.
            kwargs[name] = model[value.label]
        elif isinstance(value, pt.Variable):
            kwargs[name] = value
        else:
            kwargs[name] = align_prior_arg(value, shape, group_specific=bool(dims_factor))

    effective_noncentered = prior.noncentered if prior.noncentered is not None else noncentered
    return build_coefficient_rv(prior, label, kwargs, dims, effective_noncentered, model)

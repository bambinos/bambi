"""Tools to build the coefficients of common and group-specific terms."""

import numpy as np
import pymc as pm
import pytensor.tensor as pt

from bambi.backend.pymc.utils import get_distribution_from_prior, loc_scale_transform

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

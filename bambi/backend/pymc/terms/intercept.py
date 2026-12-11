import warnings

import numpy as np
import pymc as pm
import pytensor.tensor as pt

from bambi.backend.pymc.coords import coords_for_coefficients
from bambi.backend.pymc.dist import CENTERED_DISTRIBUTIONS
from bambi.backend.pymc.utils import get_distribution_from_prior
from bambi.families.types import ParamSpec
from bambi.terms.common import CommonTerm


def build_intercept_term(
    term: CommonTerm,
    data_mean: np.ndarray | None,
    common_params: pt.Variable | None,
    param_spec: ParamSpec,
    model: pm.Model,
) -> tuple[pt.Variable, bool]:
    """Return the intercept contribution and whether to center the common predictors."""
    coords = coords_for_coefficients(param_spec, model)

    dims = tuple(coords)
    param_shape = tuple(len(coord) for coord in coords.values())
    kwargs = {
        name: None if value is None else np.broadcast_to(np.squeeze(value), param_shape)
        for name, value in term.prior.args.items()
    }
    dist = get_distribution_from_prior(term.prior)

    with model:
        if data_mean is None or common_params is None:
            return dist(term.label, **kwargs, dims=dims), False

        centered_dist = CENTERED_DISTRIBUTIONS.get(dist) if isinstance(dist, type) else None
        if centered_dist is None:
            warnings.warn(
                f"The {term.prior.name} prior for {term.label!r} cannot use a centered sampling "
                "coordinate. Predictors use their original scale.",
                UserWarning,
                stacklevel=2,
            )
            return dist(term.label, **kwargs, dims=dims), False

        if common_params.ndim == 1:
            offset = pt.sum(data_mean * common_params)  # (p,) * (p,) -> (p,) -> ()
        else:
            offset = pt.dot(data_mean, common_params)  # (p,) @ (p, K) -> (K,)

        intercept = centered_dist(term.label, offset=offset, **kwargs, dims=dims)
        # Adding the offset compensates for subtracting the training means from the predictors.
        return intercept + offset, True

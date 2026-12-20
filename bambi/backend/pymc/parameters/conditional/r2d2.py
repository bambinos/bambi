import numpy as np
import pymc as pm
import pytensor.tensor as pt

from bambi.backend.pymc.terms.coefs import build_coefficient_rv
from bambi.parameters import ResolvedBlock
from bambi.priors import Prior

from .state import ConditionalInfo


def build_r2d2_block(
    block: ResolvedBlock, parameter_info: ConditionalInfo, model: pm.Model
) -> None:
    """Register the scales and coefficients in the block's selection order."""
    # A scale is shared across groups, so only the coefficients get the factor axes.
    coords = {info.term.name: ({}, info.coords) for info in parameter_info.common_terms}
    for info in parameter_info.group_specific_terms:
        coords[info.term.name] = (info.factor_coords, info.expression_coords)

    sigma = model[block.inputs["sigma"].label]
    r2 = model[block.inputs["R2"].label]

    # A single column can still have a named axis of length one.
    if "phi" in block.inputs:
        phi = model[block.inputs["phi"].label]
    else:
        phi = np.ones(1)

    variance_ratio = r2 / (1 - r2)

    # Assign weights in block order to match the Dirichlet concentrations.
    start = 0
    for name in block.names:
        label = parameter_info.parameter.terms[name].label
        factor_coords, expr_coords = coords[name]
        model.add_coords(factor_coords | expr_coords)
        shape = tuple(len(levels) for levels in expr_coords.values())
        stop = start + np.prod(shape, dtype=int)

        if shape:
            weights = phi[start:stop]
            if len(shape) > 1:
                # Restore the predictor axes in the same order as the design columns.
                weights = weights.reshape(shape)
        else:
            weights = phi[start]
        start = stop

        scale_factor = np.reshape(block.prior.scale_factors[name], shape)
        scale = sigma * pt.sqrt(variance_ratio * weights) * scale_factor
        scale = pm.Deterministic(f"{label}_scale", scale, dims=tuple(expr_coords), model=model)
        dims = (*factor_coords, *expr_coords)
        build_coefficient_rv(
            prior=Prior("Normal"),
            label=label,
            kwargs={"mu": 0.0, "sigma": scale},
            dims=dims,
            noncentered=block.prior.noncentered,
            model=model,
        )

import numpy as np
import pymc as pm
import pytensor.tensor as pt

from bambi.backend.pymc.coords import coords_for_coefficients
from bambi.backend.pymc.data import predictor_data_name, shape_common_data
from bambi.backend.pymc.terms.coefs import align_prior_arg, build_coefficient_rv
from bambi.backend.pymc.terms.info import GroupSpecificTermInfo
from bambi.backend.pymc.types import Dims
from bambi.parameters import Marginal
from bambi.priors import Prior
from bambi.families.types import ParamSpec


def flatten_group_axes(coefficients: pt.Variable, factor_ndim: int) -> pt.Variable:
    """Index crossed factors by a single group code, keeping expression and response axes.

    In `(0 + c | g:h)`, each observation belongs to a group defined by a pair of
    levels of `g` and `h`. Formulae returns one group index per observation.
    It numbers the pairs from zero, cycling through all levels of `h` for each level of `g`.
    With two levels of `g` and three of `h`, the indices are

        (A, x)  (A, y)  (A, z)  (B, x)  (B, y)  (B, z)
           0       1       2       3       4       5

    The coefficient array has separate axes for `g` and `h`, so the coefficients
    for `(B, y)` are at `coefficients[1, 1]`. Flattening those axes in the same
    order puts them at `flat[4]` and lets us select the coefficients for all
    observations at once with `flat[group_index]`.

    With three levels of `c` and two response contrasts, the shape changes from
    `(2, 3, 3, 2)` to `(6, 3, 2)`. Each group keeps its full `(3, 2)` array.
    """
    if factor_ndim == 1:
        return coefficients
    # Two crossed factors and one expression axis, with G = G1 * G2:
    # (G1, G2, C)    -> (G, C)
    # (G1, G2, C, K) -> (G, C, K)
    return coefficients.reshape((-1, *coefficients.shape[factor_ndim:]))


def sparse_coefficient_block(coefficients: pt.Variable, is_univariate: bool) -> pt.Variable:
    """Match the columns of the sparse design matrix, keeping any response axis.

    `is_univariate` is `True` when the linear predictor for the parameter being modeled
    is scalar per observation, as for the mean of a Gaussian model. It is `False` when
    the predictor has an output axis, as for the logits of a categorical model.

    For `(0 + c | g)` with six groups and three levels of `c`, the design matrix has
    18 columns, one per group and predictor level. With two response contrasts,
    reshaping `(6, 3, 2)` to `(18, 2)` gives each design column one row of coefficients.
    """
    # For G groups and C expression columns, term j contributes q_j = G * C columns.
    # Multivariate linear predictor: (G, C, K) -> (q_j, K)
    # Univariate linear predictor:   (G, C)    -> (q_j, )
    if is_univariate:
        return coefficients.flatten()
    return coefficients.reshape((-1, coefficients.shape[-1]))


def build_group_specific_term_dot(
    term_info: GroupSpecificTermInfo, param_spec: ParamSpec, model: pm.Model
) -> pt.Variable:
    """Build a group-specific coefficient block for a shared sparse design matrix."""
    term = term_info.term
    param_name = term.label

    coords = term_info.factor_coords | term_info.expression_coords
    dims_expr = tuple(term_info.expression_coords)
    dims_factor = tuple(term_info.factor_coords)

    # Register coords
    if param_name not in model:
        model.add_coords(coords)

    # Register parameter
    dims_output = tuple(coords_for_coefficients(param_spec, model))

    if term.prior is None:
        # An R2D2M2 block builds the coefficient before this step, leaving no term prior.
        param_rv = model[param_name]
    else:
        param_rv = build_distribution(
            prior=term.prior,
            label=param_name,
            dims_expr=dims_expr,
            dims_factor=dims_factor,
            dims_output=dims_output,
            noncentered=term.noncentered,
            hyperprior_aliases=term.hyperprior_alias,
            model=model,
        )

    return sparse_coefficient_block(param_rv, is_univariate=not dims_output)


def build_group_specific_term_idx(
    term_info: GroupSpecificTermInfo, param_spec: ParamSpec, model: pm.Model
) -> tuple[pt.Variable, pt.Variable]:
    term = term_info.term
    is_intercept = term.is_intercept
    data_idx_name = f"{term.factor_name}__idx"
    param_name = term.label

    coords = term_info.factor_coords | term_info.expression_coords
    dims_expr = tuple(term_info.expression_coords)
    dims_factor = tuple(term_info.factor_coords)

    # Register coords
    if param_name not in model:
        model.add_coords(coords)

    # Register data: predictor
    predictor_data = None
    if not is_intercept:
        predictor_dims = ("__obs__",) + dims_expr
        data_value_name = predictor_data_name(term.expr_name, predictor_dims, model)
        if data_value_name in model:
            predictor_data = model[data_value_name]
        else:
            predictor = shape_common_data(term.predictor, term_info.expression_coords)
            predictor_data = pm.Data(data_value_name, predictor, dims=predictor_dims, model=model)

    # Register data: group index
    if data_idx_name in model:
        group_idx_data = model[data_idx_name]
    else:
        group_idx_data = pm.Data(data_idx_name, term.group_index, dims=("__obs__",), model=model)

    # Register parameter
    dims_output = tuple(coords_for_coefficients(param_spec, model))

    if term.prior is None:
        # An R2D2M2 block builds the coefficient before this step, leaving no term prior.
        param_rv = model[param_name]
    else:
        param_rv = build_distribution(
            prior=term.prior,
            label=param_name,
            dims_factor=dims_factor,
            dims_expr=dims_expr,
            dims_output=dims_output,
            noncentered=term.noncentered,
            hyperprior_aliases=term.hyperprior_alias,
            model=model,
        )

    # Index G groups by n observations. C stands for an optional expression axis.
    # Multivariate linear predictor: (G, C, K) -> (n, C, K)
    # Univariate linear predictor:   (G, C)    -> (n, C)
    selected_param = flatten_group_axes(param_rv, len(dims_factor))[group_idx_data]

    if is_intercept:
        return selected_param, selected_param

    if dims_output and predictor_data is not None:
        # (n, )  -> (n, 1)
        # (n, C) -> (n, C, 1)
        predictor_data = predictor_data[..., np.newaxis]

    # (n, ) * (n, )         -> (n, )
    # (n, C) * (n, C)       -> (n, C)
    # (n, K) * (n, 1)       -> (n, K)
    # (n, C, K) * (n, C, 1) -> (n, C, K)
    contribution = selected_param * predictor_data
    if dims_expr:
        # Sum over all expression axes, e.g. C1 and C2 for a two-way interaction.
        # Multivariate linear predictor: (n, C1, C2, K) -> (n, K)
        # Univariate linear predictor:   (n, C1, C2)    -> (n, )
        axes = tuple(range(1, len(dims_expr) + 1))
        contribution = contribution.sum(axis=axes)

    return selected_param, contribution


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

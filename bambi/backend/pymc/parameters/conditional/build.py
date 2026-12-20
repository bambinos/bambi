import numpy as np
import pymc as pm
import pytensor
import pytensor.sparse as ps
import pytensor.tensor as pt
import scipy.sparse as sp

from bambi.backend.pymc.coords import coords_for_coefficients
from bambi.backend.pymc.nonlinear import build_nonlinear_predictor
from bambi.backend.pymc.terms import (
    build_common_term,
    build_group_specific_term_dot,
    build_group_specific_term_idx,
    build_hsgp_term,
    build_smooth_term,
)
from bambi.backend.pymc.data import predictor_data_name, shape_common_data
from bambi.backend.pymc.terms.common import build_coefficient, build_common_blocks
from bambi.backend.pymc.terms.info import CommonTermInfo, GroupSpecificTermInfo
from bambi.backend.pymc.transform import transforms_registry
from bambi.backend.pymc.utils import INVERSE_LINKS
from bambi.config import config as bmb_config
from bambi.families import Family
from bambi.families.types import ParamSpec
from bambi.parameters import ConditionalParameter
from bambi.priors import R2D2

from .r2d2 import build_r2d2_block
from .state import (
    ConditionalInfo,
    DenseGroupSpecificParameterGraph,
    DenseGroupSpecificTermGraph,
    GroupSpecificGraphState,
    SparseGroupSpecificParameterGraph,
    make_sparse_matrix_data,
)


def build_conditional_parameter(
    parameter_info: ConditionalInfo,
    family: Family,
    group_specific_state: GroupSpecificGraphState,
    model: pm.Model,
    parameter_values: dict[str, pt.Variable],
    data,
) -> pt.Variable:
    parameter = parameter_info.parameter
    is_likelihood_parameter = isinstance(parameter, ConditionalParameter)
    param_spec = (
        family.get_param_spec(parameter.name)
        if is_likelihood_parameter
        else ParamSpec(links=["identity"])
    )
    coefficient_coords = coords_for_coefficients(param_spec, model)
    dims = ("__obs__", *coefficient_coords)

    predictor_spec = param_spec
    if parameter.is_nonlinear:
        # Ordinal probabilities have a response axis, but their predictor is scalar.
        predictor_spec = param_spec._replace(ndim=int(param_spec.coefs_dim is not None))

    for block in parameter.blocks.values():
        if isinstance(block.prior, R2D2):
            build_r2d2_block(block, parameter_info, model)

    value = build_additive_predictor(parameter_info, predictor_spec, group_specific_state, model)
    if parameter.is_nonlinear:
        nonlinear_value, dims = build_nonlinear_predictor(
            parameter, parameter_values, data, model, dims if is_likelihood_parameter else None
        )
        value = pt.as_tensor_variable(value)
        if value.ndim == 1 and len(dims) > 1:
            # (n, ) -> (n, 1) to add the same value to each output.
            value = value[:, None]
        value = value + nonlinear_value

    if param_spec.coefs_dim is not None:
        value = pt.broadcast_to(value, tuple(model.dim_lengths[dim] for dim in dims))

    if is_likelihood_parameter:
        link = family.link[parameter.name]
        inverse_link = INVERSE_LINKS.get(link.name, link.inverse_link)
        transform_predictor = transforms_registry.get_predictor_transform(family, parameter.name)
        if transform_predictor:
            value = transform_predictor(value, parameter_values, inverse_link)
        else:
            value = inverse_link(value)
        dims = ("__obs__",)

        if param_spec.coefs_dim == "response_cutpoints_reduced":
            dims += tuple(model.__bambi_attrs__["response_coords_cutpoints"])
        elif param_spec.coefs_dim is not None and parameter.name != family.likelihood.parent:
            dims += tuple(coords_for_coefficients(param_spec, model))
        elif param_spec.ndim > 0:
            dims += tuple(model.__bambi_attrs__["response_coords"])

    only_intercept = (
        parameter.intercept_term
        and not parameter.common_terms
        and not parameter.group_specific_terms
        and not parameter.offset_terms
        and not parameter.hsgp_terms
        and not parameter.smooth_terms
    )
    value = pt.as_tensor_variable(value)
    if any(value is variable for variable in model.deterministics):
        # Keep direct deterministic views distinct when PyMC clones the graph.
        value = value.copy()
    if value.ndim < len(dims) or only_intercept:
        value = pt.broadcast_to(value, tuple(model.dim_lengths[dim] for dim in dims))
    return pm.Deterministic(parameter.label, value, dims=dims, model=model)


def build_additive_predictor(
    parameter_info: ConditionalInfo,
    param_spec: ParamSpec,
    group_specific_state: GroupSpecificGraphState,
    model: pm.Model,
) -> pt.Variable:
    """Build the sum of formula terms before applying a parameter's inverse link."""
    parameter = parameter_info.parameter
    value = 0

    if parameter_info.common_terms or parameter.intercept_term:
        value += _build_common_and_intercept(
            parameter_info=parameter_info,
            param_spec=param_spec,
            model=model,
        )

    if parameter_info.group_specific_terms:
        group_specific_contribution = _build_group_specific(
            parameter_info=parameter_info,
            param_spec=param_spec,
            group_specific_state=group_specific_state,
            model=model,
        )
        value += group_specific_contribution

    offset = _build_offset_terms(parameter_info.offset_terms, model)
    if param_spec.coefs_dim is not None and getattr(offset, "ndim", 0) == 1:
        # (n, ) -> (n, 1) to share each observation's offset across K outputs.
        offset = offset[:, None]
    value += offset

    for term_info in parameter_info.hsgp_terms:
        value += build_hsgp_term(term_info, param_spec, model)

    for term_info in parameter_info.smooth_terms:
        data, param = build_smooth_term(term_info, param_spec, model)
        value += pt.dot(data, param)

    return value


_ENSURE_NDIM_MAPPING = {
    0: pt.atleast_1d,
    1: pt.atleast_2d,
}


def _ensure_2d(x: pt.Variable) -> pt.Variable:
    # A single predictor contributes one column to the design matrix: (n, ) -> (n, 1).
    if x.ndim == 1:
        return x[:, np.newaxis]
    return x


def _build_offset_terms(offset_terms: tuple[CommonTermInfo, ...], model: pm.Model) -> pt.Variable:
    contribution = 0
    for term_info in offset_terms:
        term = term_info.term
        data_name = predictor_data_name(term.label, term_info.data_dims, model)

        if data_name not in model:
            model.add_coords(term_info.coords)
            data = shape_common_data(term.data, term_info.coords)
            pm.Data(data_name, data, dims=term_info.data_dims, model=model)

        contribution += model[data_name]
    return contribution


def _build_common_and_intercept(
    parameter_info: ConditionalInfo,
    param_spec: ParamSpec,
    model: pm.Model,
) -> pt.Variable:
    common_terms = parameter_info.common_terms
    intercept_term = parameter_info.parameter.intercept_term
    ndim = 0 if param_spec.coefs_dim is None else 1
    ensure_ndim = _ENSURE_NDIM_MAPPING[ndim]
    offset = None
    intercept_contribution = 0
    common_contribution = 0

    if common_terms:
        data_list = []
        param_list = []

        # Build the joint random variables before adding the individual terms to the predictor.
        coefficients = build_common_blocks(parameter_info.parameter, param_spec, model)

        for term_info in common_terms:
            data, param = build_common_term(
                term_info, param_spec, model, coefficients.get(term_info.term.label)
            )
            data_list.append(_ensure_2d(data))
            param_list.append(ensure_ndim(param))

        # p is the sum of the column counts p_j of the common terms.
        params = pt.concatenate(param_list, axis=0)  # (p, ) or (p, K)
        data = pt.concatenate(data_list, axis=1)  # (n, p)

        if parameter_info.parameter.center_predictors:
            # Keep the training means fixed when predicting with new data.
            design = np.column_stack([info.term.data for info in common_terms])
            means = design.astype(pytensor.config.floatX, copy=False).mean(axis=0)
            offset = pt.dot(means, params)
            data = data - means

        # (n, p) @ (p, )   -> (n, )
        # (n, p) @ (p, K) -> (n, K)
        common_contribution = pt.dot(data, params)

    if intercept_term:
        response_coords = coords_for_coefficients(param_spec, model)
        intercept = build_coefficient(intercept_term, {}, response_coords, model, offset)
        # The RV is on the original scale, but the design uses centered columns.
        if offset is not None:
            intercept = intercept + offset
        # () -> (1, ) or (K, ) -> (1, K) to share the intercept across observations.
        intercept_contribution = ensure_ndim(intercept)

    return intercept_contribution + common_contribution


def _build_group_specific(
    parameter_info: ConditionalInfo,
    param_spec: ParamSpec,
    group_specific_state: GroupSpecificGraphState,
    model: pm.Model,
) -> pt.Variable:
    terms = parameter_info.group_specific_terms
    contribution_dims = ("__obs__",)

    contribution_dims += tuple(coords_for_coefficients(param_spec, model))

    if bmb_config["SPARSE_DOT"]:
        return _build_sparse_group_specific(
            parameter_info, param_spec, contribution_dims, group_specific_state, model
        )

    return _build_dense_group_specific(
        parameter_info, terms, param_spec, contribution_dims, group_specific_state, model
    )


def _build_sparse_group_specific(
    parameter_info: ConditionalInfo,
    param_spec: ParamSpec,
    contribution_dims: tuple[str, ...],
    group_specific_state: GroupSpecificGraphState,
    model: pm.Model,
) -> pt.Variable:
    contribution, term_labels, matrix = _build_sparse_group_specific_dot(
        parameter_info, param_spec, model
    )
    group_specific_state.parameters[parameter_info.label] = SparseGroupSpecificParameterGraph(
        contribution=contribution,
        contribution_dims=contribution_dims,
        term_labels=term_labels,
        matrix=matrix,
    )
    return contribution


def _build_dense_group_specific(
    parameter_info: ConditionalInfo,
    terms: tuple[GroupSpecificTermInfo, ...],
    param_spec: ParamSpec,
    contribution_dims: tuple[str, ...],
    group_specific_state: GroupSpecificGraphState,
    model: pm.Model,
) -> pt.Variable:
    contribution, term_graphs = _build_dense_group_specific_idx(terms, param_spec, model)
    group_specific_state.parameters[parameter_info.label] = DenseGroupSpecificParameterGraph(
        contribution=contribution,
        contribution_dims=contribution_dims,
        terms=term_graphs,
    )
    return contribution


def _build_sparse_group_specific_dot(
    parameter_info: ConditionalInfo, param_spec: ParamSpec, model: pm.Model
) -> tuple[pt.Variable, tuple[str, ...], pt.Variable]:
    terms = parameter_info.group_specific_terms
    data = sp.hstack([term_info.term.data for term_info in terms], format="csr")
    sparse_data = make_sparse_matrix_data(parameter_info.label)
    data_buffer = pm.Data(
        sparse_data.data_name,
        data.data.astype(pytensor.config.floatX),
        dims=sparse_data.entry_dim,
        model=model,
    )
    indices_buffer = pm.Data(
        sparse_data.indices_name, data.indices, dims=sparse_data.entry_dim, model=model
    )
    indptr_buffer = pm.Data(
        sparse_data.indptr_name, data.indptr, dims=sparse_data.indptr_dim, model=model
    )
    ncols_buffer = pm.Data(sparse_data.ncols_name, np.asarray(data.shape[1]), model=model)
    matrix = ps.CSR(
        data_buffer,
        indices_buffer,
        indptr_buffer,
        pt.stack([model.dim_lengths["__obs__"], ncols_buffer]),
    )

    param_blocks = []
    term_labels = []
    for term_info in terms:
        param = build_group_specific_term_dot(term_info, param_spec, model)
        param_blocks.append(param)
        term_labels.append(term_info.term.label)

    # q is the sum of the column counts q_j of the group-specific terms.
    # (q, ) or (q, K)
    coefs = pt.concatenate(param_blocks, axis=0)

    is_univariate = coefs.ndim == 1
    if is_univariate:
        # structured_dot requires a matrix: (q, ) -> (q, 1).
        coefs = coefs[:, np.newaxis]

    # (n, q) @ (q, 1) -> (n, 1)
    # (n, q) @ (q, K) -> (n, K)
    dot_output = ps.structured_dot(matrix, coefs)
    if is_univariate:
        return dot_output.squeeze(), tuple(term_labels), matrix

    return dot_output, tuple(term_labels), matrix


def _build_dense_group_specific_idx(
    terms: tuple[GroupSpecificTermInfo, ...], param_spec: ParamSpec, model: pm.Model
) -> tuple[pt.Variable, dict[str, DenseGroupSpecificTermGraph]]:
    contribution = 0
    term_graphs = {}
    for term_info in terms:
        lookup, term_contribution = build_group_specific_term_idx(term_info, param_spec, model)
        term_graphs[term_info.term.label] = DenseGroupSpecificTermGraph(lookup=lookup)
        contribution += term_contribution
    return contribution, term_graphs

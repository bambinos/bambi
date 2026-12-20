import pymc as pm
import pytensor.tensor as pt
from pymc.distributions.distribution import support_point
from pymc.distributions.shape_utils import change_dist_size, rv_size_is_none
from pymc.logprob.transforms import Transform
from pytensor.graph import ancestors
from pytensor.graph.replace import graph_replace


class InterceptShift(Transform):
    """Sample the intercept at the training means and report it at zero."""

    name = "center"

    def __init__(self, prior, transform, ndim_supp):
        self.prior = prior
        self.transform = transform
        self.ndim_supp = ndim_supp

    def forward(self, value, *inputs):
        _, offset, *args = inputs
        centered = value + offset
        if self.transform is None:
            return centered
        return self.transform.forward(centered, *self.prior(args).owner.inputs)

    def backward(self, value, *inputs):
        _, offset, *args = inputs
        if self.transform is not None:
            value = self.transform.backward(value, *self.prior(args).owner.inputs)
        return value - offset

    def log_jac_det(self, value, *inputs):
        _, _, *args = inputs
        # Translation has unit Jacobian. Only the prior's support transform contributes.
        if self.transform is not None:
            return self.transform.log_jac_det(value, *self.prior(args).owner.inputs)
        return pt.zeros(value.shape[: value.ndim - self.ndim_supp], dtype=value.dtype)


def build_centered_intercept(term, distribution, kwargs, coords, offset):
    """Shift the prior to the original scale and sample on the centered scale."""
    # Let PyMC resolve the prior and its support transform without registering a second RV.
    dims = tuple(coords)
    with pm.Model(model=None) as temporary:
        rv = distribution(term.label, **kwargs, dims=None)
    native = temporary.rvs_to_transforms[rv]
    op = rv.owner.op
    ndim_supp = op.ndim_supp

    # PyMC may transform the prior arguments before they reach the distribution.
    # Trace them back to the shared inputs to distinguish batch and support axes.
    parameters = {v: 0 for v in kwargs.values() if isinstance(v, pt.Variable)}
    if parameters and op.ndims_params is not None:
        for arg, ndim in zip(op.dist_params(rv.owner), op.ndims_params, strict=True):
            if not ndim:
                continue
            dependencies = ancestors([arg], blockers=parameters)
            for param in parameters.keys() & set(dependencies):
                parameters[param] = max(parameters[param], min(param.ndim, ndim))

    def prior(inputs):
        if not parameters:
            return rv
        # PyMC appends RNGs to the inputs passed to the transform.
        replacements = dict(zip(parameters, inputs[: len(parameters)], strict=True))
        return graph_replace(rv, replace=replacements)

    def dist(shift, *inputs):
        *args, size = inputs
        base = prior(args)
        if not rv_size_is_none(size):
            base = change_dist_size(base, size)
        return base - shift

    def logp(value, shift, *args):
        return pm.logp(prior(args), value + shift)

    def initial_point(_rv, _size, shift, *args):
        return support_point(prior(args)) - shift

    # The prior applies at the training means. CustomDist subtracts mean(X) @ beta
    # to report the intercept at zero, and InterceptShift adds it back for sampling.
    return pm.CustomDist(
        term.label,
        offset,
        *parameters,
        dist=dist,
        logp=logp,
        support_point=initial_point,
        transform=InterceptShift(prior, native, ndim_supp),
        class_name=term.prior.name,
        ndim_supp=ndim_supp,
        ndims_params=[ndim_supp, *parameters.values()],
        dims=dims,
    )

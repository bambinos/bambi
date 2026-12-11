from inspect import Parameter, signature

import pymc as pm
from pymc.logprob.transforms import LocTransform
from pymc.model.fgraph import ModelFreeRV, model_free_rv

center_intercept_transform = LocTransform(lambda _size, offset, *_inputs: offset)


def _centered_distribution(distribution):
    """Add a location transform to a scalar real-valued distribution."""
    dist_signature = signature(distribution.dist)
    parameters = [
        parameter
        for parameter in dist_signature.parameters.values()
        if parameter.kind not in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD)
    ]
    dist_signature = dist_signature.replace(parameters=parameters)

    def centered(name, *args, offset, **kwargs):
        dist_kwargs = {key: kwargs.pop(key) for key in dist_signature.parameters if key in kwargs}
        params = dist_signature.bind(*args, **dist_kwargs).arguments
        # Keep optional None values as Python arguments for the wrapped distribution.
        none_params = {key: None for key, value in params.items() if value is None}
        tensor_params = {key: value for key, value in params.items() if value is not None}
        tensor_param_names = tuple(tensor_params)

        def base_dist(inputs, **options):
            values = dict(zip(tensor_param_names, inputs, strict=True))
            return distribution.dist(**values, **none_params, **options)

        def dist(_offset, *inputs_and_size):
            *inputs, size = inputs_and_size
            return base_dist(inputs, size=size)

        def logp(value, _offset, *inputs):
            # Keep the outer node in the logp graph so the transform receives the offset.
            return pm.logp(base_dist(inputs), value)

        # An explicit offset input lets PyMC evaluate the transform at the current slopes.
        return pm.CustomDist(
            name,
            offset,
            *tensor_params.values(),
            dist=dist,
            logp=logp,
            transform=center_intercept_transform,
            class_name=distribution.__name__,
            **kwargs,
        )

    return centered


# pylint: disable=invalid-name
CenteredAsymmetricLaplace = _centered_distribution(pm.AsymmetricLaplace)
CenteredCauchy = _centered_distribution(pm.Cauchy)
CenteredExGaussian = _centered_distribution(pm.ExGaussian)
CenteredFlat = _centered_distribution(pm.Flat)
CenteredGumbel = _centered_distribution(pm.Gumbel)
CenteredLaplace = _centered_distribution(pm.Laplace)
CenteredLogistic = _centered_distribution(pm.Logistic)
CenteredMoyal = _centered_distribution(pm.Moyal)
CenteredNormal = _centered_distribution(pm.Normal)
CenteredSkewNormal = _centered_distribution(pm.SkewNormal)
CenteredSkewStudentT = _centered_distribution(pm.SkewStudentT)
CenteredStudentT = _centered_distribution(pm.StudentT)
# pylint: enable=invalid-name

CENTERED_DISTRIBUTIONS = {
    pm.AsymmetricLaplace: CenteredAsymmetricLaplace,
    pm.Cauchy: CenteredCauchy,
    pm.ExGaussian: CenteredExGaussian,
    pm.Flat: CenteredFlat,
    pm.Gumbel: CenteredGumbel,
    pm.Laplace: CenteredLaplace,
    pm.Logistic: CenteredLogistic,
    pm.Moyal: CenteredMoyal,
    pm.Normal: CenteredNormal,
    pm.SkewNormal: CenteredSkewNormal,
    pm.SkewStudentT: CenteredSkewStudentT,
    pm.StudentT: CenteredStudentT,
}


def unwrap_centered_distributions(graph):
    """Inline the original intercept distributions without their sampling transform."""
    for var in tuple(graph.outputs):
        op = var.owner_op
        if isinstance(op, ModelFreeRV) and op.transform is center_intercept_transform:
            centered_rv, _ = var.owner.inputs
            centered_op = centered_rv.owner.op
            inputs = dict(zip(centered_op.inner_inputs, centered_rv.owner.inputs, strict=True))
            # The forward graph contains the prior's actual dependencies.
            original = centered_op.fgraph.bind(inputs)[0]
            value = original.type(name=op.name)
            replacement = model_free_rv(original, value, None, op.name, *op.dims)
            graph.replace(var, replacement, import_missing=True)

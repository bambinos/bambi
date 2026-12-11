import numpy as np
import pymc as pm
import pytensor.tensor as pt
from pymc.distributions.custom import CustomDistRV, CustomSymbolicDistRV
from pymc.model.fgraph import fgraph_from_model, model_from_fgraph, model_potential
from pymc.testing import assert_equivalent_model
from pytensor.graph.rewriting.utils import rewrite_graph

from bambi.backend.pymc.dist import unwrap_centered_distributions
from bambi.backend.pymc.utils import loc_scale_transform


def centered_linear_predictor(intercept, data, slope, mean):
    mean = np.atleast_1d(mean)
    return pt.add(intercept, pt.sum(mean * slope[None]), pt.dot(data[:, None] - mean, slope[None]))


def noncentered_normal(name, sigma, *, dims):
    """Define a reference Normal with PyMC's standardized sampling coordinates."""
    model = pm.modelcontext(None)
    dims = (dims,) if isinstance(dims, str) else dims
    location = np.zeros(tuple(len(model.coords[dim]) for dim in dims))
    return pm.Normal(name, location, sigma, dims=dims, transform=loc_scale_transform)


def _has_custom_distribution(rv):
    if isinstance(rv.owner.op, pm.Censored.rv_type):
        rv = rv.owner.inputs[0]
    return isinstance(rv.owner.op, (CustomDistRV, CustomSymbolicDistRV))


def canonical_model(model):
    graph, variables = fgraph_from_model(model)
    custom_responses = [variables[rv] for rv in model.observed_RVs if _has_custom_distribution(rv)]

    unwrap_centered_distributions(graph)

    # Normalize parameter graphs before expanding the logp for custom distributions.
    rewrite_graph(graph, include=("canonicalize",))
    for node in custom_responses:
        # PyMC creates a distinct operator type for each CustomDist.
        rv, value = node.owner.inputs
        logp = pm.logp(rv, value, warn_rvs=False)
        dims = node.owner.op.dims
        graph.replace(node, model_potential(logp, node.name, *dims), import_missing=True)

    if custom_responses:
        rewrite_graph(graph, include=("canonicalize",))
    return model_from_fgraph(graph)


def assert_models_equivalent(actual, expected):
    actual_censored = {
        rv.name for rv in actual.observed_RVs if isinstance(rv.owner.op, pm.Censored.rv_type)
    }
    expected_censored = {
        rv.name for rv in expected.observed_RVs if isinstance(rv.owner.op, pm.Censored.rv_type)
    }
    assert actual_censored == expected_censored
    assert_equivalent_model(canonical_model(actual), canonical_model(expected))
    assert actual.coords == expected.coords


class ModelComparison:
    def test_bambi_matches_pymc(self, request):
        """The generated graph and coordinates match the reference PyMC model."""
        data = request.getfixturevalue(self.data_fixture)

        model = self.make_bambi_model(data)
        expected = self.make_pymc_model(data)

        model.build()

        assert_models_equivalent(model.backend.model, expected)

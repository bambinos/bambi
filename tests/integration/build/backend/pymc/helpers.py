import numpy as np
import pymc as pm
from pymc.distributions.custom import CustomDistRV, CustomSymbolicDistRV
from pymc.model.fgraph import fgraph_from_model, model_free_rv, model_from_fgraph, model_potential
from pymc.testing import assert_equivalent_model
from pytensor.graph.fg import Output
from pytensor.graph.rewriting.utils import rewrite_graph

from bambi.backend.pymc.terms.intercept import InterceptShift
from bambi.backend.pymc.utils import loc_scale_transform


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

    # Compare centered intercepts in the sampling coordinates of the reference model.
    for rv in model.free_RVs:
        transform = model.rvs_to_transforms[rv]
        if not isinstance(transform, InterceptShift):
            continue
        node = variables[rv]
        shifted = node.owner.inputs[0]
        op = shifted.owner.op
        inputs = dict(zip(op.inner_inputs, shifted.owner.inputs, strict=True))
        native, offset = op.fgraph.bind(inputs)[0].owner.inputs
        centered = model_free_rv(
            native, native.type(name=rv.name), None, rv.name, *node.owner.op.dims
        )
        original = centered - offset
        for client, index in list(graph.clients[node]):
            replacement = centered if isinstance(client.op, Output) else original
            # Binding the inner graph can leave the response axis length symbolic.
            graph.change_node_input(client, index, replacement, import_missing=True, check=False)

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

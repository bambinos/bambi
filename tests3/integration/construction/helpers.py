import pymc as pm
from pymc.distributions.custom import CustomSymbolicDistRV
from pymc.model.fgraph import fgraph_from_model, model_from_fgraph, model_potential
from pymc.testing import assert_equivalent_model
from pytensor.graph.rewriting.utils import rewrite_graph


def canonical_model(model):
    graph, variables = fgraph_from_model(model)

    for observed in model.observed_RVs:
        if isinstance(observed.owner.op, CustomSymbolicDistRV):
            # PyMC creates a different Op type for each CustomDist, even with the same logp.
            node = variables[observed]
            rv, value = node.owner.inputs
            logp = pm.logp(rv, value, warn_rvs=False)
            dims = node.owner.op.dims
            graph.replace(node, model_potential(logp, node.name, *dims), import_missing=True)

    rewrite_graph(graph, include=("canonicalize",))
    return model_from_fgraph(graph)


class ModelComparison:
    def test_bambi_matches_pymc(self, request):
        data = request.getfixturevalue(self.data_fixture)

        model = self.make_bambi_model(data)
        expected = self.make_pymc_model(data)

        model.build()

        actual = model.backend.model
        assert_equivalent_model(canonical_model(actual), canonical_model(expected))
        assert actual.coords == expected.coords

import bambi as bmb
import pandas as pd
import pytest
from xarray import DataTree


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(("y ~ x + category", "gaussian"), id="gaussian-common"),
        pytest.param(("y ~ x + category + (1 + x | group)", "gaussian"), id="gaussian-group"),
        pytest.param(("choice ~ x + category", "categorical"), id="categorical"),
    ],
)
def _built_model_draws(request):
    formula, family = request.param
    data = pd.DataFrame(
        {
            "y": [0.2, 0.5, 0.3, 0.8, 0.4, 0.7],
            "x": [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5],
            "category": pd.Categorical(["a", "b"] * 3),
            "group": ["g1", "g1", "g2", "g2", "g3", "g3"],
            "choice": pd.Categorical(["one", "two", "three"] * 2),
        }
    )
    model = bmb.Model(formula, data, family=family)
    model.build()
    prior = model.prior_predictive(draws=4, omit_offsets=True, random_seed=1234)
    # These checks only need draws, so use the prior without fitting the model.
    idata = DataTree.from_dict({"posterior": prior["prior"].to_dataset()})
    return model, idata


@pytest.fixture
def built_model_draws(_built_model_draws):
    model, idata = _built_model_draws
    return model, idata.copy(deep=True)

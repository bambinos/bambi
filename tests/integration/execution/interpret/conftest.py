import pytest


@pytest.fixture
def nonlinear_interpret_fixture(nonlinear_interpret_model, mock_pymc_sample):
    model = nonlinear_interpret_model
    return model, model.fit(draws=4, chains=2)

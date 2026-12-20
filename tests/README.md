# Testing Bambi

Bambi separates tests of individual components, model construction, and model
execution. This structure reduces overlap between end-to-end tests, makes
failures easier to locate, and lets you check most construction behavior
without running inference. [Issue #1062](https://github.com/bambinos/bambi/issues/1062)
describes the motivation for the reorganization.

## Test layout

| Directory | What to test |
| --- | --- |
| [`tests/unit/`](unit/) | A function or class in isolation, such as formula parsing, prior validation, a parameter transformation, or a backend term builder. The directory structure follows the package. |
| [`tests/integration/build/`](integration/build/) | How Bambi initializes and builds a model. Check terms, priors, constraints, data, dimensions, coordinates, or the PyMC graph. |
| [`tests/integration/run/`](integration/run/) | What a model returns when you fit, predict, draw posterior predictive samples, or compute quantities such as log likelihoods and gradients. Use public APIs when they expose the behavior under test. |
| [`tests/subpackages/interpret/`](subpackages/interpret/) | Tests for the interpretation subpackage. Its `unit/` directory covers individual components, and its `integration/` directory covers public operations such as comparisons, slopes, predictions, and plots. |

## Add a test

1. **Choose the directory.** For a change in a subpackage, use its directory
   under `tests/subpackages/` and choose the unit or integration level there.
   For a core Bambi change, start with the relevant module under `tests/unit/`
   if you can exercise the behavior in isolation.
2. **Add an integration test when the behavior depends on multiple components.**
   Use `integration/build/` if the assertion concerns the model Bambi assembles.
   Use `integration/run/` if you need to run the model to observe the result.
   For a bug fix, reproduce the failure at the lowest level that can detect it.
3. **Keep the setup focused.** Use small inputs and check an expected value,
   shape, or error that would change if the behavior broke. Put shared fixtures
   in the nearest common `conftest.py`. Read shared datasets from `tests/data/`
   using `tests.helpers.DATA_DIR`.
4. **Structure the test.** Start with a short docstring that describes the
   expected behavior. Follow Arrange–Act–Assert and use blank lines to separate
   setup, the operation under test, and assertions. For regression tests, add
   a brief comment where the setup depends on an input that triggered the bug.
5. **Separate scenarios.** Use separate tests when scenarios need different
   setup or assertions. Parameterize inputs and expected values when the cases
   share the same steps. Keep scenario-specific `if`/`else` branches out of tests.

For execution tests, use fixed draws when they let you calculate the expected
result. If you need to exercise the `fit()` path without depending on inference,
request `mock_pymc_sample` explicitly. Mark tests that require actual inference
with `@pytest.mark.real_sampling`, including tests whose fixtures fit a model.
Give tests a fresh copy of shared draws when they modify them in place. See the
[execution fixtures](integration/run/backend/pymc/conftest.py) and
[sampler tests](integration/run/backend/pymc/test_fit.py).

## Compare models with PyMC

The directories under the [PyMC build tests](integration/build/backend/pymc/)
group models by two dimensions of the family. The first part of the directory
name comes from `family.RESPONSE_NDIM`, the rank of one observed response. The
second comes from `family.get_param_spec(name).ndim`, the rank of the modeled
likelihood parameter for that observation. In both positions, `scalar` means
rank 0 and `vector` means rank 1. The observation axis is excluded from both ranks.

| Directory | `RESPONSE_NDIM` | Parameter `ndim` | Example for one observation |
| --- | ---: | ---: | --- |
| `scalar_scalar/` | 0 | 0 | Gaussian: one observed value and one mean `mu`. |
| `scalar_vector/` | 0 | 1 | Categorical: one observed category and a vector `p` of category probabilities. |
| `vector_scalar/` | 1 | 0 | Bivariate normal: a pair of observed values and one correlation `rho`. |
| `vector_vector/` | 1 | 1 | Multinomial: a vector of observed counts and a vector `p` of category probabilities. |

Within each group, use a representative family to test shared construction
behavior in depth. For example, the Gaussian tests exercise interactions,
group-specific effects, smooth terms, and distributional formulas across many
model configurations. Other families get a small set of targeted comparisons
that cover their likelihood, supported links, parameter transformations, or
other family-specific behavior. Families in the same group share the
construction code for predictors and terms, so those combinations only need
additional cases when a family introduces a distinct construction path.
[Gaussian build tests](integration/build/backend/pymc/scalar_scalar/test_family_gaussian.py) -
[Gamma build tests](integration/build/backend/pymc/scalar_scalar/test_family_gamma.py).

For a new comparison, subclass `ModelComparison` and provide `data_fixture`,
`make_bambi_model`, and `make_pymc_model`. Both methods receive the same data.
Write the reference model directly in PyMC. The helper builds the Bambi model
and compares its graph and coordinates with the reference.
[Model comparison helper](integration/build/backend/pymc/helpers.py)

## Run the tests

From the repository root, run the relevant file first. Use the marker filter
for a broader check without real inference. Run the full suite before
submitting code changes.

```bash
pixi run -e dev python -m pytest tests/integration/build/test_model.py
pixi run -e dev python -m pytest -m "not real_sampling" tests
pixi run -e dev python -m pytest tests
```

See the [contribution guide](../CONTRIBUTING.md) for development setup.

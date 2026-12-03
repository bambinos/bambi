# Test suite

| CI job | Path | What it checks |
| --- | --- | --- |
| Unit | `tests/bambi/unit` | Individual functions, terms, priors, families, and backend distributions |
| Construction | `tests/bambi/integration/construction` | Model initialization and the generated PyMC model |
| Execution | `tests/bambi/integration/execution` | Inference, prediction, log densities, and gradients |
| Interpret | `tests/interpret` | Summaries and plots, including tests that use a Bambi model as input |

Run a group from the repository root with Pixi. Use `tests` to run every group.

```bash
pixi run -e dev pytest tests/bambi/unit
pixi run -e dev pytest tests/bambi/integration/construction
pixi run -e dev pytest tests/bambi/integration/execution
pixi run -e dev pytest tests/interpret
pixi run -e dev pytest tests --cov=bambi --cov-branch
```

Use `mock_pymc_sample` when posterior storage and downstream computation are the
subject of the test. Mark tests that depend on real inference with `real_sampling`.
Keep local data in `tests/data` and share fixtures through the nearest common
`conftest.py`.

## Coverage retained when combining cases

| Previous duplication | Where the assertions run |
| --- | --- |
| Family gradient tests repeated the same setup as fit and prediction tests | The matching tests in `test_families.py` still evaluate the initial gradient. The constrained response test checks gradients and predictions for lower, upper, and two-sided bounds. The bounded beta initial-density matrix checks finite density and gradients with marginal and modeled `kappa`, and the weighted cases check both gradients and predictions. |
| Dense and sparse group effects rebuilt the same models for `fit`, density, and gradient checks | The univariate and multivariate tests in `test_terms.py` check for a sparse graph, compare initial points, densities and gradients, and verify posterior names. |
| Cure-family construction, gradient, and prediction tests crossed every family with every auxiliary formula combination | `test_cure_model_construction` checks parent and auxiliary names for each family. `test_cure_model_initial_log_density` and `test_cure_models_predict_and_log_likelihood` compare marginal and modeled parameters for each family, plus separate cure-only and shape-only models. Each predictive case retains its distribution-specific reference and censoring checks. The Weibull-specific tests retain both mixed cases and the conditional prediction bounds. |
| Response metadata and multicolumn priors crossed inputs that share scaling code | `test_scale_priors_with_response_metadata` checks Gaussian and Student-t, default and explicit priors, censoring, and one- and two-sided truncation or constraints. `test_auto_scale_sigmoid_multicolumn_numeric_term` checks both sigmoid links and both numeric basis transforms. |
| Aliases repeated all group layouts for both dot-product implementations and all auxiliary combinations for prior updates | `test_group_specific_hyperprior_aliases` still checks the three layouts and exercises both implementations on varying intercepts and slopes. `test_nonlinear_aliases_survive_prior_update` checks a bare coefficient and an explicit formula, including marginal and modeled aliases. `test_alias_predictions_likelihood_and_rebuild` retains the full cross for numerical alias propagation. |
| Two construction tests checked that `c(...)` as a predictor avoids the response deprecation | `test_counts_response_and_c_predictor_do_not_warn` checks that behavior for both count families and verifies the response data and predictor registration. |
| Spline prediction tests rebuilt and sampled the same model for training and new data | The three `test_predict` groups in `test_smooth.py` compare the numerical result for both inputs with the same draws. `test_reset_smooth_priors` checks term registration and builds the restored defaults for cyclic and thin-plate splines. Coordinate order and the numerical prediction assertions remain separate. |
| Interpretation deprecation tests repeated a fitted-model run for every warning value | `test_sample_new_groups_is_deprecated_and_not_forwarded` checks all six public entry points, warning text and call site, and the arguments passed to `Model.predict`. It checks `None`, `False`, and `True` through the shared warning path. |
| Plot prediction smoke tests crossed the response name with grouping, transforms, and figure options | Tests in `TestPredictions` still exercise each input form, grouping, transform, and plotting option. `test_multiple_outputs_with_alias` checks both the default and explicit target. `TestCommon` still checks both invalid probability bounds at every plotting entry point. |

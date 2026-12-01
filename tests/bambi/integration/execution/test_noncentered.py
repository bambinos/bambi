from tests.bambi.integration.helpers import _hyper_normal
import bambi as bmb

"""Per-Prior and per-component non-centered parameterization."""


def test_predict_and_omit_offsets_with_mixed_noncentering(data_random_n100, mock_pymc_sample):
    priors = {
        "1|binary_cat": _hyper_normal(noncentered=True),
        "continuous2|binary_cat": _hyper_normal(noncentered=False),
    }
    model = bmb.Model(
        "continuous1 ~ continuous2 + (continuous2|binary_cat)",
        data_random_n100,
        priors=priors,
    )

    idata_keep = model.fit(chains=2, omit_offsets=False)
    keep_offsets = {v for v in idata_keep.posterior.data_vars if v.endswith("_offset")}
    assert keep_offsets == {"1|binary_cat_offset"}

    idata_drop = model.fit(chains=2, omit_offsets=True)
    drop_offsets = {v for v in idata_drop.posterior.data_vars if v.endswith("_offset")}
    assert drop_offsets == set()

    model.predict(idata_drop, kind="response")
    model.predict(idata_drop, kind="response_params")

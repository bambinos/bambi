import numpy as np


def test_inplace(built_model_draws):
    model, idata = built_model_draws
    assert "log_prior" not in idata
    assert model.compute_log_prior(idata, inplace=True) is None
    assert "log_prior" in idata

    idata_out = model.compute_log_prior(idata, inplace=False)
    assert "log_prior" in idata_out
    assert idata_out is not idata


def test_inplace_false(built_model_draws):
    model, idata = built_model_draws
    out = model.compute_log_prior(idata, inplace=False)
    assert "log_prior" not in idata
    assert "log_prior" in out
    assert out is not idata


def test_exclusion(built_model_draws):
    model, idata = built_model_draws
    out = model.compute_log_prior(idata, inplace=False)

    det_names = {d.name for d in model.backend.model.deterministics}
    free_names = {rv.name for rv in model.backend.model.free_RVs}
    assert set(out.log_prior.data_vars) == (free_names & set(idata.posterior))
    assert set(out.log_prior.data_vars).isdisjoint(det_names)
    assert free_names - set(idata.posterior) == {
        name for name in free_names if name.endswith("_offset")
    }
    for value in out.log_prior.values():
        assert value.dims[:2] == ("chain", "draw")
        assert value.shape[:2] == (1, 4)
        assert np.isfinite(value.to_numpy()).all()

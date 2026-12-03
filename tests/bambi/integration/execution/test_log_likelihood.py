import pandas as pd
import bambi as bmb


def test_compute_log_likelihood_transformed_response(data_beetle, mock_pymc_sample):
    model = bmb.Model("prop(y, n) ~ x", data_beetle, family="binomial")
    idata = model.fit(draws=4, chains=2)

    model.compute_log_likelihood(idata)
    assert idata.log_likelihood["y"].shape == (2, 4, len(data_beetle))

    same_data_result = model.compute_log_likelihood(idata, data=data_beetle, inplace=False)
    assert (same_data_result.log_likelihood["y"] == idata.log_likelihood["y"]).all()

    result = model.compute_log_likelihood(idata, data=data_beetle.head(3), inplace=False)
    assert result.log_likelihood["y"].shape == (2, 4, 3)


def test_sparse_dot_out_of_sample_log_likelihood(mock_pymc_sample, monkeypatch):
    data = pd.DataFrame(
        {
            "y": [0.1, 0.3, -0.2, 0.5, 0.7, -0.4],
            "x": [1, 2, 3, 4, 5, 6],
            "group": ["a", "a", "b", "b", "c", "c"],
        }
    )
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", True)
    model = bmb.Model("y ~ x + (1 + x|group)", data)
    idata = model.fit(draws=4, chains=2)

    result = model.compute_log_likelihood(idata, data=data.head(3), inplace=False)

    assert result.log_likelihood["y"].shape == (2, 4, 3)

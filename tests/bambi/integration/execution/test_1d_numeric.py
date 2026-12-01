import pytest

import bambi as bmb
import numpy as np
import pandas as pd
import pymc as pm


class FittedModelChecks:
    @staticmethod
    def check_r2(model, idata):
        chains = idata.posterior.sizes["chain"]
        draws = idata.posterior.sizes["draw"]
        r2_idata = idata.copy()
        r2 = model.r2_score(r2_idata, summary=False)

        assert model.family.likelihood.parent in r2_idata.posterior
        assert r2.shape == (chains * draws,)
        assert np.all((0 <= r2) & (r2 <= 1))

    @staticmethod
    def check_r2_unsupported(model, idata):
        with pytest.raises(NotImplementedError, match="R² is not available"):
            model.r2_score(idata)

    @staticmethod
    def check_fitted_model(model, idata, rows, conditional_params):
        random_seed = sum(map(ord, "check fitted model"))
        response = model.response_term.label
        # Row positions refer to the data retained by the model after dropna.
        new_data = model.data.iloc[rows]

        # 'response' also performs the computation of 'response_params' but it does not hurt
        # to double check.
        idata_params = model.predict(
            idata, kind="response_params", inplace=False, random_seed=random_seed
        )
        idata_response = model.predict(
            idata, kind="response", inplace=False, random_seed=random_seed
        )
        idata_params_new = model.predict(
            idata, kind="response_params", data=new_data, inplace=False, random_seed=random_seed
        )
        idata_response_new = model.predict(
            idata, kind="response", data=new_data, inplace=False, random_seed=random_seed
        )

        # Log likelihood can be computed in-sample and out-of-sample
        model.compute_log_likelihood(idata_response)
        model.compute_log_likelihood(idata_response_new, data=new_data)

        # Log prior is only in-sample
        log_prior = model.compute_log_prior(idata, inplace=False).log_prior

        chains = idata.posterior.sizes["chain"]
        draws = idata.posterior.sizes["draw"]
        n_obs_in = idata.observed_data.sizes["__obs__"]
        n_obs_out = len(new_data)

        for param in model.family.likelihood.params:
            if param not in conditional_params:
                parameter = model.marginal_parameters[param]
                if isinstance(parameter.prior, (int, float)):
                    for result in (
                        idata_params,
                        idata_response,
                        idata_params_new,
                        idata_response_new,
                    ):
                        value = result.constant_data[param]
                        assert value.dims == ()
                        assert np.isfinite(value).all()
                        np.testing.assert_allclose(value, parameter.prior)
                    continue

            in_sample1 = idata_params.posterior[param]
            in_sample2 = idata_response.posterior[param]
            if param in conditional_params:
                out_of_sample1 = idata_params_new.predictions[param]
                out_of_sample2 = idata_response_new.predictions[param]
            else:
                out_of_sample1 = idata_params_new.posterior[param]
                out_of_sample2 = idata_response_new.posterior[param]

            assert np.isfinite(in_sample1).all()
            assert np.isfinite(out_of_sample1).all()

            np.testing.assert_allclose(in_sample1, in_sample2)
            np.testing.assert_allclose(out_of_sample1, out_of_sample2)

            dims = ("chain", "draw")
            in_shape = (chains, draws)
            out_shape = (chains, draws)
            if param in conditional_params:
                dims = dims + ("__obs__",)
                in_shape = in_shape + (n_obs_in,)
                out_shape = out_shape + (n_obs_out,)
                np.testing.assert_allclose(out_of_sample1, in_sample1.isel(__obs__=rows))
            else:
                np.testing.assert_allclose(out_of_sample1, in_sample1)

            assert in_sample1.dims == in_sample2.dims == dims
            assert in_sample1.shape == in_sample2.shape == in_shape
            assert out_of_sample1.dims == out_of_sample2.dims == dims
            assert out_of_sample1.shape == out_of_sample2.shape == out_shape

        predictive = idata_response.posterior_predictive[response]
        predictive_new = idata_response_new.predictions[response]
        log_likelihood = idata_response.log_likelihood[response]
        log_likelihood_new = idata_response_new.log_likelihood[response]

        for ds_in_sample in (predictive, log_likelihood):
            assert np.isfinite(ds_in_sample).all()
            assert ds_in_sample.dims == ("chain", "draw", "__obs__")
            assert ds_in_sample.shape == (chains, draws, n_obs_in)

        for ds_out_of_sample in (predictive_new, log_likelihood_new):
            assert np.isfinite(ds_out_of_sample).all()
            assert ds_out_of_sample.dims == ("chain", "draw", "__obs__")
            assert ds_out_of_sample.shape == (chains, draws, n_obs_out)

        np.testing.assert_allclose(log_likelihood_new, log_likelihood.isel(__obs__=rows))

        # Check the support for the scalar numeric families.
        family = model.family.name
        positive = {
            "gamma",
            "lognormal",
            "wald",
            "exponential",
            "weibull",
            "weibull_ph",
            "loglogistic",
            "hurdle_gamma",
            "hurdle_lognormal",
        }
        counts = {
            "poisson",
            "negativebinomial",
            "binomial",
            "beta_binomial",
            "zero_inflated_poisson",
            "zero_inflated_negativebinomial",
            "zero_inflated_binomial",
            "hurdle_poisson",
            "hurdle_negativebinomial",
        }
        for values, frame in ((predictive, model.data), (predictive_new, new_data)):
            if family in positive | counts:
                assert (values >= 0).all()
            if family in counts:
                np.testing.assert_array_equal(values, np.floor(values))
            if family in {"binomial", "beta_binomial", "zero_inflated_binomial"}:
                assert (values <= frame.n.to_numpy()).all()
            if family in {"beta", "ordered_beta", "zero_one_inflated_beta"}:
                assert ((0 <= values) & (values <= 1)).all()
            if family == "vonmises":
                assert ((-np.pi <= values) & (values <= np.pi)).all()

        assert len(log_prior.data_vars) > 0
        for log_prior_value in log_prior.values():
            assert log_prior_value.dims[:2] == ("chain", "draw")
            assert log_prior_value.shape[:2] == (chains, draws)
            assert np.isfinite(log_prior_value).all()

        return idata_response, idata_response_new


class TestGaussian(FittedModelChecks):
    @pytest.fixture(autouse=True)
    def mock_sampling(self, request):
        if request.node.get_closest_marker("real_sampling") is None:
            request.getfixturevalue("mock_pymc_sample")

    # Common effects and links
    @pytest.mark.parametrize(
        "rhs, coefficients",
        [
            ("0", ()),
            ("1", ("Intercept",)),
            ("0 + continuous", ("continuous",)),
            ("continuous", ("Intercept", "continuous")),
            ("threecats", ("Intercept", "threecats")),
            ("0 + threecats", ("threecats",)),
            ("continuous + threecats", ("Intercept", "continuous", "threecats")),
            ("0 + threecats + continuous", ("threecats", "continuous")),
        ],
    )
    def test_common_effects(self, data_crossed, rhs, coefficients):
        rows = [5, 2, 8]

        model = bmb.Model(f"Y ~ {rhs}", data_crossed, center_predictors=False)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        self.check_fitted_model(model, idata, rows, conditional_params=("mu",))
        self.check_r2(model, idata)

        assert set(idata.posterior) == {*coefficients, "sigma"}

    def test_centered_predictors(self, data_crossed):
        rows = [5, 2, 8]
        model = bmb.Model("Y ~ continuous + threecats", data_crossed, center_predictors=True)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        self.check_fitted_model(model, idata, rows, conditional_params=("mu",))
        self.check_r2(model, idata)

        assert set(idata.posterior) == {
            "Intercept",
            "Intercept_centered",
            "continuous",
            "threecats",
            "sigma",
        }

        predicted = idata.copy()
        result = model.predict(predicted, kind="response", inplace=True, random_seed=321)
        assert result is None
        assert predicted.posterior_predictive["Y"].shape == (2, 100, len(model.data))

    def test_integer_predictor_as_categorical(self, data_crossed):
        rows = [24, 15, 72]
        model = bmb.Model("Y ~ dummy", data_crossed, categorical=["dummy"])
        idata = model.fit(draws=100, chains=2, random_seed=123)
        self.check_fitted_model(model, idata, rows, conditional_params=("mu",))
        self.check_r2(model, idata)

        assert idata.posterior["dummy"].dims == ("chain", "draw", "dummy_dim_reduced")

    @pytest.mark.parametrize(
        "rhs, coefficients",
        [
            (
                "threecats * fourcats",
                ("Intercept", "Intercept_centered", "threecats", "fourcats", "threecats:fourcats"),
            ),
            ("0 + threecats * fourcats", ("threecats", "fourcats", "threecats:fourcats")),
            ("0 + threecats:fourcats", ("threecats:fourcats",)),
            (
                "continuous * dummy",
                ("Intercept", "Intercept_centered", "continuous", "dummy", "continuous:dummy"),
            ),
            (
                "continuous * threecats",
                (
                    "Intercept",
                    "Intercept_centered",
                    "continuous",
                    "threecats",
                    "continuous:threecats",
                ),
            ),
        ],
    )
    def test_interactions(self, data_crossed, rhs, coefficients):
        rows = [24, 15, 72]

        model = bmb.Model(f"Y ~ {rhs}", data_crossed)
        idata = model.fit(draws=100, chains=2, random_seed=123, include_response_params=True)
        self.check_fitted_model(model, idata, rows, conditional_params=("mu",))
        self.check_r2(model, idata)

        assert set(idata.posterior) == {*coefficients, "mu", "sigma"}

        predicted = model.predict(idata, inplace=False)
        np.testing.assert_array_equal(idata.posterior["mu"], predicted.posterior["mu"])

        expected_coords = {
            "threecats * fourcats": {
                "threecats_dim_reduced": ["b", "c"],
                "fourcats_dim_reduced": ["b", "c", "d"],
            },
            "0 + threecats * fourcats": {
                "threecats_dim_reduced": ["b", "c"],
                "fourcats_dim_reduced": ["b", "c", "d"],
            },
            "0 + threecats:fourcats": {
                "threecats_dim": ["a", "b", "c"],
                "fourcats_dim": ["a", "b", "c", "d"],
            },
            "continuous * dummy": {},
            "continuous * threecats": {"threecats_dim_reduced": ["b", "c"]},
        }[rhs]
        interaction = idata.posterior[coefficients[-1]]
        assert interaction.dims == ("chain", "draw", *expected_coords)
        for dim, levels in expected_coords.items():
            assert list(interaction.coords[dim].values) == levels

    @pytest.mark.parametrize("link", ["identity", "log", "logexpm1", "inverse"])
    def test_links(self, data_n100, link):
        data = data_n100.assign(y2=np.tanh(data_n100.y2))
        new_data = data.iloc[[5, 2, 8]]
        model = bmb.Model(
            "y1 ~ y2",
            data,
            link=link,
            center_predictors=False,
            priors={
                "Intercept": bmb.Prior("Uniform", lower=1, upper=2),
                "y2": bmb.Prior("Uniform", lower=-0.1, upper=0.1),
            },
        )
        idata = model.fit(draws=100, chains=2, random_seed=123)
        _, predicted = self.check_fitted_model(model, idata, [5, 2, 8], conditional_params=("mu",))
        self.check_r2(model, idata)

        eta = (
            idata.posterior["Intercept"].to_numpy()[..., None]
            + idata.posterior["y2"].to_numpy()[..., None] * new_data.y2.to_numpy()
        )
        expected = model.family.link["mu"].inverse_link(eta)
        np.testing.assert_allclose(predicted.predictions["mu"], expected)

    def test_custom_link(self, data_n100):
        link = bmb.Link(
            "affine", link=lambda mu: (mu + 1) / 2, inverse_link=lambda eta: 2 * eta - 1
        )
        model = bmb.Model(
            "y1 ~ y2", data_n100, link={"mu": link, "sigma": "log"}, center_predictors=False
        )
        idata = model.fit(draws=100, chains=2, random_seed=123)
        new_data = data_n100.iloc[[5, 2, 8]].assign(y2=[-0.4, 0.2, 0.6])
        self.check_fitted_model(model, idata, [5, 2, 8], conditional_params=("mu",))
        self.check_r2(model, idata)
        predicted = model.predict(idata, data=new_data, inplace=False)

        eta = (
            idata.posterior["Intercept"].to_numpy()[..., None]
            + idata.posterior["y2"].to_numpy()[..., None] * new_data.y2.to_numpy()
        )
        np.testing.assert_allclose(predicted.predictions["mu"], 2 * eta - 1)

    def test_extra_namespace(self, data_crossed):
        def quadratic(x):
            return x**2 + 0.5 * x

        levels = ["c", "b", "a"]
        category = "C(threecats, levels=levels)"
        model = bmb.Model(
            f"Y ~ quadratic(continuous) + {category}",
            data_crossed,
            extra_namespace={"quadratic": quadratic, "levels": levels},
            center_predictors=False,
        )
        idata = model.fit(draws=100, chains=2, random_seed=123)
        new_data = data_crossed.iloc[[5, 2, 8]].assign(
            continuous=[-0.4, 0.2, 0.6], threecats=["c", "a", "b"]
        )
        self.check_fitted_model(model, idata, [5, 45, 85], conditional_params=("mu",))
        self.check_r2(model, idata)
        predicted = model.predict(idata, data=new_data, inplace=False)

        expected = idata.posterior["Intercept"].to_numpy()[..., None] + idata.posterior[
            "quadratic(continuous)"
        ].to_numpy()[..., None] * quadratic(new_data.continuous.to_numpy())
        coefficients = idata.posterior[category].to_numpy()
        for i, level in enumerate(levels[1:]):
            expected += coefficients[..., i, None] * (new_data.threecats.to_numpy() == level)
        np.testing.assert_allclose(predicted.predictions["mu"], expected)

    def test_custom_prior_and_update(self, data_crossed):
        def CustomNormal(name, *args, dims=None, **kwargs):
            return pm.Normal(name, *args, dims=dims, **kwargs)

        model = bmb.Model("Y ~ continuous", data_crossed)
        model.set_priors(
            {"continuous": bmb.Prior("CustomNormal", mu=0, sigma=0.5, dist=CustomNormal)}
        )
        idata = model.fit(draws=100, chains=2, random_seed=123)
        rows = [5, 2, 8]
        self.check_fitted_model(model, idata, rows, conditional_params=("mu",))
        self.check_r2(model, idata)

    # Group-specific effects

    @pytest.mark.parametrize(
        "rhs, noncentered",
        [
            ("0 + (1 | site)", True),
            ("0 + (0 + continuous | site)", True),
            ("continuous + (continuous | site)", True),
            ("continuous + (1 | site) + (0 + continuous | site)", True),
            ("continuous + (1 | site/subj)", True),
            ("continuous * threecats + (continuous:threecats | site)", True),
            ("continuous + (continuous | site)", False),
        ],
        ids=[
            "intercept-only",
            "slope-only",
            "varying-slope",
            "split-intercept",
            "nested",
            "interaction",
            "centered-varying-slope",
        ],
    )
    def test_group_specific_effects(self, data_crossed, rhs, noncentered):
        data = data_crossed.assign(site=data_crossed.site.astype(str))
        rows = [24, 15, 72]
        model = bmb.Model(f"Y ~ {rhs}", data, noncentered=noncentered)
        idata = model.fit(draws=100, chains=2, random_seed=123, omit_offsets=False)
        self.check_fitted_model(model, idata, rows, conditional_params=("mu",))
        self.check_r2(model, idata)

        offsets = {name for name in idata.posterior if name.endswith("_offset")}
        assert bool(offsets) == noncentered

    def test_group_specific_cell_means(self, data_crossed):
        data = data_crossed.assign(site=data_crossed.site.astype(str))
        new_data = data.iloc[[0, 15, 72]]
        predictors = new_data[["threecats", "site"]]

        model = bmb.Model("Y ~ 0 + (0 + threecats | site)", data)
        idata = model.fit(draws=100, chains=2, random_seed=123, omit_offsets=False)
        _, predicted = self.check_fitted_model(
            model, idata, [0, 15, 72], conditional_params=("mu",)
        )
        self.check_r2(model, idata)

        coefficients = idata.posterior["threecats|site"]
        assert set(idata.posterior) == {
            "sigma",
            "threecats|site",
            "threecats|site_sigma",
            "threecats|site_offset",
        }
        assert list(coefficients.coords["threecats_dim"].values) == ["a", "b", "c"]
        for i, row in enumerate(predictors.itertuples(index=False)):
            np.testing.assert_allclose(
                predicted.predictions["mu"].isel(__obs__=i),
                coefficients.sel(threecats_dim=row.threecats, site_dim=row.site),
            )

    @pytest.mark.parametrize("sparse_dot", [False, True], ids=["dense", "sparse"])
    def test_crossed_groups(self, data_crossed, monkeypatch, sparse_dot):
        monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)
        data = data_crossed.assign(site=data_crossed.site.astype(str))
        first = data.iloc[0]
        unseen_data = pd.DataFrame(
            {
                "Y": [first.Y] * 3,
                "continuous": [first.continuous] * 3,
                "subj": [first.subj] * 3,
                "site": [first.site, "new", "new"],
            }
        )
        unseen_predictors = unseen_data.drop(columns="Y")

        model = bmb.Model("Y ~ continuous + (1 | site) + (0 + continuous | subj)", data)
        idata = model.fit(draws=100, chains=2, random_seed=123, omit_offsets=True)
        fixed = model.predict(
            idata, data=unseen_predictors, include_group_specific=False, inplace=False
        )
        predicted = model.predict(idata, data=unseen_predictors, inplace=False, random_seed=321)
        self.check_fitted_model(model, idata, [0, 12, 25], conditional_params=("mu",))
        self.check_r2(model, idata)

        with pytest.raises(ValueError, match="Cannot compute log likelihood for new groups"):
            model.compute_log_likelihood(idata, data=unseen_data, inplace=False)

        mean = predicted.predictions["mu"]
        posterior = idata.posterior
        expected_fixed = posterior["Intercept"] + posterior["continuous"] * first.continuous
        # For known groups, add the site intercept and the subject slope contribution.
        expected_known = (
            expected_fixed
            + posterior["1|site"].sel(site_dim=first.site)
            + posterior["continuous|subj"].sel(subj_dim=first.subj) * first.continuous
        )

        assert set(posterior["1|site"].coords["site_dim"].values) == set(data.site)
        assert set(posterior) == {
            "Intercept",
            "Intercept_centered",
            "continuous",
            "sigma",
            "1|site",
            "1|site_sigma",
            "continuous|subj",
            "continuous|subj_sigma",
        }
        np.testing.assert_allclose(fixed.predictions["mu"].isel(__obs__=0), expected_fixed)
        np.testing.assert_allclose(mean.isel(__obs__=0), expected_known)
        np.testing.assert_allclose(mean.isel(__obs__=1), mean.isel(__obs__=2))

    def test_sum_coded_varying_interaction(self, data_crossed):
        data = data_crossed
        rows = [24, 15, 72]
        formula = "Y ~ S(threecats) * S(fourcats) + " "(S(threecats):S(fourcats) | site:subj)"

        model = bmb.Model(formula, data)
        idata = model.fit(draws=100, chains=2, random_seed=123, include_response_params=True)
        self.check_fitted_model(model, idata, rows, conditional_params=("mu",))
        self.check_r2(model, idata)

        assert set(idata.posterior) == {
            "Intercept",
            "Intercept_centered",
            "S(threecats)",
            "S(fourcats)",
            "S(threecats):S(fourcats)",
            "1|site:subj",
            "1|site:subj_sigma",
            "S(threecats):S(fourcats)|site:subj",
            "S(threecats):S(fourcats)|site:subj_sigma",
            "mu",
            "sigma",
        }

    def test_cell_means_with_varying_categorical_slope(self, data_crossed):
        data = pd.DataFrame(
            {
                "y": data_crossed.Y,
                "floor": data_crossed.threecats,
                "log_u": data_crossed.continuous,
                "county": data_crossed.site.astype(str),
            }
        )
        rows = [24, 15, 72]

        model = bmb.Model("y ~ 0 + floor + log_u + (0 + floor | county)", data)
        idata = model.fit(draws=100, chains=2, random_seed=123, include_response_params=True)
        self.check_fitted_model(model, idata, rows, conditional_params=("mu",))
        self.check_r2(model, idata)

        assert idata.posterior["floor|county"].dims == ("chain", "draw", "county_dim", "floor_dim")

    def test_group_specific_categorical_interaction(self, data_crossed):
        data = data_crossed.assign(site=data_crossed.site.astype(str))
        model = bmb.Model("Y ~ continuous + (threecats:fourcats | site)", data)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        self.check_fitted_model(model, idata, [24, 15, 72], conditional_params=("mu",))
        self.check_r2(model, idata)

        assert set(idata.posterior) == {
            "Intercept",
            "Intercept_centered",
            "continuous",
            "sigma",
            "1|site_sigma",
            "threecats:fourcats|site_sigma",
            "1|site",
            "threecats:fourcats|site",
        }
        interaction = idata.posterior["threecats:fourcats|site"]
        assert interaction.dims == (
            "chain",
            "draw",
            "site_dim",
            "threecats_dim_reduced",
            "fourcats_dim_reduced",
        )
        assert idata.posterior["threecats:fourcats|site_sigma"].dims == (
            "chain",
            "draw",
            "threecats_dim_reduced",
            "fourcats_dim_reduced",
        )
        assert idata.posterior["1|site"].dims == ("chain", "draw", "site_dim")
        assert idata.posterior["1|site_sigma"].dims == ("chain", "draw")
        assert list(interaction.threecats_dim_reduced.values) == ["b", "c"]
        assert list(interaction.fourcats_dim_reduced.values) == ["b", "c", "d"]
        assert set(interaction.site_dim.values) == set(data.site)

    def test_mixed_noncentering(self, data_crossed):
        model = bmb.Model(
            "Y ~ continuous + (continuous | site)",
            data_crossed,
            priors={
                "1|site": bmb.Prior(
                    "Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1), noncentered=True
                ),
                "continuous|site": bmb.Prior(
                    "Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1), noncentered=False
                ),
            },
        )
        idata_keep = model.fit(draws=100, chains=2, random_seed=123, omit_offsets=False)
        self.check_fitted_model(model, idata_keep, [0, 12, 25], conditional_params=("mu",))
        self.check_r2(model, idata_keep)

        assert set(idata_keep.posterior) == {
            "Intercept",
            "Intercept_centered",
            "continuous",
            "sigma",
            "1|site",
            "1|site_sigma",
            "1|site_offset",
            "continuous|site",
            "continuous|site_sigma",
        }

        idata_drop = model.fit(draws=100, chains=2, random_seed=123, omit_offsets=True)
        self.check_fitted_model(model, idata_drop, [0, 12, 25], conditional_params=("mu",))
        self.check_r2(model, idata_drop)

        assert set(idata_drop.posterior) == {
            "Intercept",
            "Intercept_centered",
            "continuous",
            "sigma",
            "1|site",
            "1|site_sigma",
            "continuous|site",
            "continuous|site_sigma",
        }

    def test_normal_group_prior_with_estimated_mean(self, data_crossed):
        prior = bmb.Prior(
            "Normal",
            mu=bmb.Prior("Normal", mu=1, sigma=0.5),
            sigma=bmb.Prior("HalfNormal", sigma=0.5),
        )
        model = bmb.Model(
            "Y ~ continuous + (1 | site)",
            data_crossed,
            priors={"1|site": prior},
            noncentered=False,
        )
        idata = model.fit(draws=100, chains=2, random_seed=123)
        rows = [5, 2, 8]
        self.check_fitted_model(model, idata, rows, conditional_params=("mu",))
        self.check_r2(model, idata)

        assert set(idata.posterior) == {
            "Intercept",
            "Intercept_centered",
            "continuous",
            "sigma",
            "1|site",
            "1|site_mu",
            "1|site_sigma",
        }

        new_group = data_crossed.iloc[rows].assign(site="new_site")
        before = model.predict(idata, data=new_group, random_seed=321, inplace=False)
        shifted = idata.copy(deep=True)
        shifted.posterior["1|site_mu"] += 2
        after = model.predict(shifted, data=new_group, random_seed=321, inplace=False)
        np.testing.assert_allclose(after.predictions["mu"], before.predictions["mu"] + 2)

    def test_student_t_group_prior_with_estimated_mean(self, data_crossed):
        prior = bmb.Prior(
            "StudentT",
            nu=4,
            mu=bmb.Prior("Normal", mu=1, sigma=0.5),
            sigma=bmb.Prior("HalfNormal", sigma=0.5),
        )
        model = bmb.Model(
            "Y ~ continuous + (1 | site)",
            data_crossed,
            priors={"1|site": prior},
            noncentered=False,
        )
        idata = model.fit(draws=100, chains=2, random_seed=123)
        rows = [5, 2, 8]
        self.check_fitted_model(model, idata, rows, conditional_params=("mu",))
        self.check_r2(model, idata)

        assert set(idata.posterior) == {
            "Intercept",
            "Intercept_centered",
            "continuous",
            "sigma",
            "1|site",
            "1|site_mu",
            "1|site_sigma",
        }

        new_group = data_crossed.iloc[rows].assign(site="new_site")
        before = model.predict(idata, data=new_group, random_seed=321, inplace=False)
        shifted = idata.copy(deep=True)
        shifted.posterior["1|site_mu"] += 2
        after = model.predict(shifted, data=new_group, random_seed=321, inplace=False)
        np.testing.assert_allclose(after.predictions["mu"], before.predictions["mu"] + 2)

    # Offsets and transformed predictors

    def test_common_offset(self, data_crossed):
        data = data_crossed
        new_data = data.iloc[[24, 15, 72]].copy()
        formula = "Y ~ continuous + offset(dummy)"
        model = bmb.Model(formula, data)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        _, predicted = self.check_fitted_model(
            model, idata, [24, 15, 72], conditional_params=("mu",)
        )
        self.check_r2(model, idata)
        shifted = model.predict(
            idata, data=new_data.assign(dummy=new_data.dummy + 2), inplace=False
        )

        np.testing.assert_allclose(shifted.predictions["mu"], predicted.predictions["mu"] + 2)
        predictors = new_data.drop(columns="Y")
        params_only = model.predict(idata, data=predictors, inplace=False)
        np.testing.assert_allclose(params_only.predictions["mu"], predicted.predictions["mu"])

    def test_common_offset_with_group_effects(self, data_crossed):
        data = data_crossed
        new_data = data.iloc[[24, 15, 72]].copy()
        formula = "Y ~ continuous + offset(dummy) + (1 | site)"
        model = bmb.Model(formula, data)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        _, predicted = self.check_fitted_model(
            model, idata, [24, 15, 72], conditional_params=("mu",)
        )
        self.check_r2(model, idata)
        shifted = model.predict(
            idata, data=new_data.assign(dummy=new_data.dummy + 2), inplace=False
        )

        np.testing.assert_allclose(shifted.predictions["mu"], predicted.predictions["mu"] + 2)
        predictors = new_data.drop(columns="Y")
        params_only = model.predict(idata, data=predictors, inplace=False)
        np.testing.assert_allclose(params_only.predictions["mu"], predicted.predictions["mu"])

    def test_polynomial_and_piecewise_predictors(self, data_n100):
        rows = [5, 2, 8]
        knot_data = pd.DataFrame({"y2": [0.5, 0.5, 0.5], "y3": [-0.25, 0.25, 0.75]})

        formula = "y1 ~ poly(y2, 2) + y2:y3 + I(abs(y3 - 0.25))"
        model = bmb.Model(formula, data_n100)
        idata = model.fit(draws=100, chains=2, random_seed=123, include_response_params=True)
        at_knot = model.predict(idata, data=knot_data, inplace=False).predictions["mu"]
        self.check_fitted_model(model, idata, rows, conditional_params=("mu",))
        self.check_r2(model, idata)

        second_difference = (
            at_knot.isel(__obs__=0) + at_knot.isel(__obs__=2) - (2 * at_knot.isel(__obs__=1))
        )

        np.testing.assert_allclose(second_difference, idata.posterior["I(abs(y3 - 0.25))"])

    # Splines

    def test_varying_b_spline(self, grouped_smooth_data):
        data = grouped_smooth_data
        rows = [12, 4, 20]

        model = bmb.Model(
            "y ~ group + (0 + bs(x, df=4) | group)",
            data,
        )
        idata = model.fit(draws=100, chains=2, random_seed=123, include_response_params=True)
        self.check_fitted_model(model, idata, rows, conditional_params=("mu",))
        self.check_r2(model, idata)

    @pytest.mark.parametrize(
        "term",
        [
            "cr(x, df=5, by=group, center=True, shared=False)",
            "cr(x, df=5, by=group, center=False, shared=True)",
            "tp(x, df=5, by=group, center=True, shared=True)",
            "tp(x, df=5, by=group, center=False, shared=False)",
            "tp(x, df=5)",
        ],
        ids=["cr-centered", "cr-uncentered", "tp-centered", "tp-uncentered", "tp-common"],
    )
    def test_smooth_configurations(self, grouped_smooth_data, term):
        data = grouped_smooth_data
        rows = [12, 4, 20]
        formula = f"y ~ 0 + {term}"

        model = bmb.Model(formula, data)
        idata = model.fit(draws=100, chains=2, random_seed=123, include_response_params=True)
        self.check_fitted_model(model, idata, rows, conditional_params=("mu",))
        self.check_r2(model, idata)

    def test_smooth_fixed_curvature(self, smooth_data):
        term = "cr(x, df=5)"
        priors = {term: {"linear": bmb.Prior("StudentT", nu=4, mu=0, sigma=1), "curvature": 0}}
        with pytest.warns(UserWarning, match="curvature.*usually modeled"):
            model = bmb.Model(f"y ~ {term}", smooth_data, priors=priors)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        self.check_fitted_model(model, idata, [12, 4, 20], conditional_params=("mu",))
        self.check_r2(model, idata)
        np.testing.assert_array_equal(idata.posterior[term].to_numpy()[..., 1:], 0)

    def test_cyclic_smooth(self, smooth_data):
        data = smooth_data
        model = bmb.Model(
            "y ~ cc(x, period=4, df=5)",
            data,
        )
        idata = model.fit(draws=100, chains=2, random_seed=123)
        _, predicted = self.check_fitted_model(model, idata, [4, 25], conditional_params=("mu",))
        self.check_r2(model, idata)

        new_data = data.iloc[[4, 25]]
        periodic = model.predict(idata, data=new_data.assign(x=new_data.x + 4), inplace=False)
        np.testing.assert_allclose(periodic.predictions["mu"], predicted.predictions["mu"])

    def test_grouped_cyclic_smooth(self, grouped_smooth_data):
        term = "cc(x, period=5, df=5, by=group, shared=True)"
        model = bmb.Model(f"y ~ group + {term}", grouped_smooth_data)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        new_data = grouped_smooth_data.iloc[[12, 4, 20]].copy()
        _, predicted = self.check_fitted_model(
            model, idata, [12, 4, 20], conditional_params=("mu",)
        )
        self.check_r2(model, idata)
        periodic = model.predict(idata, data=new_data.assign(x=new_data.x + 5), inplace=False)
        np.testing.assert_allclose(periodic.predictions["mu"], predicted.predictions["mu"])

    # HSGPs

    def test_hsgp_prediction(self, data_1d_single_group):
        data = data_1d_single_group
        rows = [len(data) - 1, 0, len(data) // 2]

        term = "hsgp(x, m=5, c=1.5)"
        model = bmb.Model(f"y ~ 0 + {term}", data)
        idata = model.fit(draws=100, chains=2, random_seed=123, include_response_params=True)
        fitted, _ = self.check_fitted_model(model, idata, rows, conditional_params=("mu",))
        self.check_r2(model, idata)
        assert idata.posterior[term].dims == ("chain", "draw", "__obs__")
        np.testing.assert_allclose(fitted.posterior["mu"], idata.posterior[term])

        new_data = pd.DataFrame({"x": np.linspace(0, 5, 10)})
        predicted = model.predict(
            idata, data=new_data, kind="response", inplace=False, random_seed=321
        )
        assert set(predicted.predictions) == {"mu", "y"}
        for value in predicted.predictions.values():
            assert value.dims == ("chain", "draw", "__obs__")
            assert value.shape == (2, 100, 10)
            assert np.isfinite(value).all()

    @pytest.mark.parametrize(
        "term",
        [
            "hsgp(x, y, m=3, c=1.5)",
            "hsgp(x, by=group, m=3, c=1.5, share_cov=True)",
            "hsgp(x, by=group, m=3, c=1.5, share_cov=False)",
        ],
        ids=["two-dimensional", "grouped-shared", "grouped-separate"],
    )
    def test_hsgp_configurations(self, data_2d_multiple_groups, term):
        data = data_2d_multiple_groups
        rows = [len(data) - 1, 0, len(data) // 2]
        model = bmb.Model(f"outcome ~ 0 + {term}", data)
        idata = model.fit(draws=100, chains=2, random_seed=123, include_response_params=True)
        self.check_fitted_model(model, idata, rows, conditional_params=("mu",))
        self.check_r2(model, idata)

    def test_two_grouped_hsgp_terms(self, data_2d_multiple_groups):
        data = data_2d_multiple_groups
        rows = [len(data) - 1, 0, len(data) // 2]
        formula = (
            "outcome ~ x + hsgp(x, y, by=group, m=3, c=1.5, share_cov=False, iso=False)"
            " + hsgp(x, y, by=group, m=2, c=1.5)"
        )

        model = bmb.Model(formula, data)
        idata = model.fit(draws=100, chains=2, random_seed=123, include_response_params=True)
        self.check_fitted_model(model, idata, rows, conditional_params=("mu",))
        self.check_r2(model, idata)

    def test_hsgp_centered_fixed_covariance(self, data_1d_single_group):
        data = data_1d_single_group
        data = data.assign(x=(data.x - data.x.mean()) / data.x.std())
        term = "hsgp(x, m=5, L=3, cov='Matern32', centered=True, scale=False)"
        model = bmb.Model(f"y ~ {term}", data, priors={term: {"sigma": 1.5, "ell": 2.0}})
        idata = model.fit(draws=100, chains=2, random_seed=123)
        new_data = data.iloc[[12, 4, 20]].assign(x=[-0.4, 0.2, 0.6])
        self.check_fitted_model(model, idata, [12, 4, 20], conditional_params=("mu",))
        self.check_r2(model, idata)
        predicted = model.predict(
            idata, data=new_data, kind="response", inplace=False, random_seed=321
        )
        assert np.isfinite(predicted.predictions["mu"]).all()
        assert np.isfinite(predicted.predictions["y"]).all()

        assert set(idata.posterior) == {"Intercept", "sigma", term, f"{term}_weights"}
        assert idata.posterior[f"{term}_weights"].shape[-1] == 5

    def test_hsgp_drop_first_custom_covariance(self, data_1d_single_group):
        data = data_1d_single_group
        data = data.assign(x=(data.x - data.x.mean()) / data.x.std())
        term = "hsgp(x, m=5, c=1.5, cov='Matern52', drop_first=True, scale=True)"
        covariance = {
            "sigma": bmb.Prior("Exponential", lam=1),
            "ell": bmb.Prior("Exponential", lam=1),
        }
        model = bmb.Model(f"y ~ {term}", data, priors={term: covariance})
        idata = model.fit(draws=100, chains=2, random_seed=123)
        new_data = data.iloc[[12, 4, 20]].assign(x=[-0.4, 0.2, 0.6])
        self.check_fitted_model(model, idata, [12, 4, 20], conditional_params=("mu",))
        self.check_r2(model, idata)
        predicted = model.predict(
            idata, data=new_data, kind="response", inplace=False, random_seed=321
        )
        assert np.isfinite(predicted.predictions["mu"]).all()
        assert np.isfinite(predicted.predictions["y"]).all()

        assert idata.posterior[f"{term}_weights_raw"].shape[-1] == 4
        assert set(idata.posterior) == {
            "Intercept",
            "sigma",
            term,
            f"{term}_weights",
            f"{term}_weights_raw",
            f"{term}_sigma",
            f"{term}_ell",
        }

    # Distributional formulas

    @pytest.mark.parametrize("sigma", [0.5, 2.0])
    def test_fixed_scale(self, data_n100, sigma):
        model = bmb.Model("y1 ~ y2", data_n100, priors={"sigma": sigma})
        idata = model.fit(draws=100, chains=2, random_seed=123)
        self.check_fitted_model(model, idata, [5, 2, 8], conditional_params=("mu",))
        self.check_r2(model, idata)
        assert set(idata.posterior) == {"Intercept", "Intercept_centered", "y2"}

    def test_distributional_scale(self, data_n100):
        data = data_n100
        formula = bmb.Formula("y1 ~ y2", "sigma ~ 1")

        model = bmb.Model(formula, data)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        _, predicted = self.check_fitted_model(
            model, idata, [5, 2, 8], conditional_params=("mu", "sigma")
        )
        self.check_r2(model, idata)

        scale = predicted.predictions["sigma"]
        expected = np.exp(idata.posterior["sigma_Intercept"].to_numpy())[..., None]
        np.testing.assert_allclose(scale, np.broadcast_to(expected, scale.shape))

    def test_distributional_splines(self, smooth_data):
        data = smooth_data
        rows = [12, 4, 20]

        formula = bmb.Formula("y ~ bs(x, df=5)", "sigma ~ cr(x, df=4)")
        model = bmb.Model(formula, data, link={"mu": "identity", "sigma": "logexpm1"})
        idata = model.fit(draws=100, chains=2, random_seed=123, include_response_params=True)
        fitted, _ = self.check_fitted_model(model, idata, rows, conditional_params=("mu", "sigma"))
        self.check_r2(model, idata)

        parameters = ("mu", "sigma")
        for parameter in parameters:
            np.testing.assert_allclose(fitted.posterior[parameter], idata.posterior[parameter])

    def test_distributional_group_effects_with_missing_data(self, data_random_n100):
        data = data_random_n100.copy()
        data.loc[1, "continuous2"] = np.nan
        data.loc[3, "continuous3"] = np.nan
        retained = data.drop(index=[1, 3])
        rows = [5, 0, 1]

        formula = bmb.Formula(
            "continuous1 ~ continuous2 + (1 | binary_cat)",
            "sigma ~ continuous3 + (1 | binary_cat)",
        )
        model = bmb.Model(formula, data, dropna=True, noncentered={"sigma": False})
        idata = model.fit(
            draws=100, chains=2, random_seed=123, omit_offsets=False, include_response_params=True
        )
        self.check_fitted_model(model, idata, rows, conditional_params=("mu", "sigma"))
        self.check_r2(model, idata)

        posterior = idata.posterior
        assert set(posterior) == {
            "Intercept",
            "Intercept_centered",
            "continuous2",
            "1|binary_cat",
            "1|binary_cat_sigma",
            "1|binary_cat_offset",
            "sigma_Intercept",
            "sigma_Intercept_centered",
            "sigma_continuous3",
            "sigma_1|binary_cat",
            "sigma_1|binary_cat_sigma",
            "mu",
            "sigma",
        }
        np.testing.assert_array_equal(idata.observed_data["continuous1"], retained["continuous1"])

    # Nonlinear formulas

    def test_nonlinear_coefficient_dependency(self, data_n100):
        data = data_n100.assign(x=np.tanh(data_n100.y2))
        formula = bmb.Formula("y1 ~ a + b * x", "a ~ 1 + b", nlpars=("a", "b"))
        model = bmb.Model(formula, data, center_predictors=False)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        new_data = data.iloc[[5, 2, 8]].assign(x=[-0.4, 0.2, 0.6])
        self.check_fitted_model(model, idata, [5, 2, 8], conditional_params=("mu",))
        self.check_r2(model, idata)
        predicted = model.predict(idata, data=new_data, inplace=False)

        b = idata.posterior["b"].to_numpy()[..., None]
        expected = 1 + b + b * new_data.x.to_numpy()
        np.testing.assert_allclose(predicted.predictions["mu"], expected)

    def test_additive_parent_with_nonlinear_scale(self, data_n100):
        data = data_n100.assign(x=np.tanh(data_n100.y2))
        formula = bmb.Formula("y1 ~ x", "sigma ~ 0.5 * log(1 + mu ** 2 + a ** 2)", nlpars=("a",))
        model = bmb.Model(formula, data, center_predictors=False)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        new_data = data.iloc[[5, 2, 8]].assign(x=[-0.4, 0.2, 0.6])
        self.check_fitted_model(model, idata, [5, 2, 8], conditional_params=("mu", "sigma"))
        self.check_r2(model, idata)
        predicted = model.predict(idata, data=new_data, inplace=False)

        expected_mu = (
            idata.posterior["Intercept"].to_numpy()[..., None]
            + idata.posterior["x"].to_numpy()[..., None] * new_data.x.to_numpy()
        )
        a = idata.posterior["a"].to_numpy()[..., None]
        np.testing.assert_allclose(predicted.predictions["mu"], expected_mu)
        np.testing.assert_allclose(
            predicted.predictions["sigma"], np.sqrt(1 + expected_mu**2 + a**2)
        )

    def test_parent_depends_on_marginal_scale(self, data_n100):
        data = data_n100.assign(x=np.tanh(data_n100.y2))
        model = bmb.Model("y1 ~ sigma * x", data, center_predictors=False)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        new_data = data.iloc[[5, 2, 8]].assign(x=[-0.4, 0.2, 0.6])
        self.check_fitted_model(model, idata, [5, 2, 8], conditional_params=("mu",))
        self.check_r2(model, idata)
        predicted = model.predict(idata, data=new_data, inplace=False)

        expected = idata.posterior["sigma"].to_numpy()[..., None] * new_data.x.to_numpy()
        np.testing.assert_allclose(predicted.predictions["mu"], expected)

    def test_scale_depends_on_parent(self, data_n100):
        data = data_n100.assign(x=np.tanh(data_n100.y2))
        formula = bmb.Formula("y1 ~ x", "sigma ~ mu * x")
        model = bmb.Model(formula, data, center_predictors=False)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        new_data = data.iloc[[5, 2, 8]].assign(x=[-0.4, 0.2, 0.6])
        self.check_fitted_model(model, idata, [5, 2, 8], conditional_params=("mu", "sigma"))
        self.check_r2(model, idata)
        predicted = model.predict(idata, data=new_data, inplace=False)

        x = new_data.x.to_numpy()
        expected_mu = (
            idata.posterior["Intercept"].to_numpy()[..., None]
            + idata.posterior["x"].to_numpy()[..., None] * x
        )
        np.testing.assert_allclose(predicted.predictions["mu"], expected_mu)
        np.testing.assert_allclose(predicted.predictions["sigma"], np.exp(expected_mu * x))

    def test_nonlinear_common_group_effects_and_offset(self, data_crossed):
        data = data_crossed.assign(
            x=np.tanh(data_crossed.continuous),
            z=0.2 * data_crossed.dummy,
            site=data_crossed.site.astype(str),
        )
        formula = bmb.Formula("Y ~ nl(b * x + x) + z + offset(z) + (1 | site)", nlpars=("b",))
        model = bmb.Model(formula, data, center_predictors=False)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        new_data = data.iloc[[5, 2, 8]].assign(x=[-0.4, 0.2, 0.6], z=[0.1, 0.0, 0.2])
        self.check_fitted_model(model, idata, [5, 2, 8], conditional_params=("mu",))
        self.check_r2(model, idata)
        predicted = model.predict(idata, data=new_data, inplace=False)

        posterior = idata.posterior
        x = new_data.x.to_numpy()
        z = new_data.z.to_numpy()
        b = posterior["b"].to_numpy()[..., None]
        groups = posterior["1|site"].sel(site_dim=new_data.site.to_numpy()).to_numpy()
        expected = (
            posterior["Intercept"].to_numpy()[..., None]
            + posterior["z"].to_numpy()[..., None] * z
            + b * x
            + x
            + z
            + groups
        )
        np.testing.assert_allclose(predicted.predictions["mu"], expected)

    def test_mixed_coefficient_and_scale_predictors(self, data_crossed):
        data = data_crossed.assign(x=np.tanh(data_crossed.continuous), z=0.2 * data_crossed.dummy)
        formula = bmb.Formula(
            "Y ~ a * x",
            "sigma ~ 0 + nl(exp(b)) + z",
            "a ~ nl(b * x) + z",
            nlpars=("a", "b"),
        )
        model = bmb.Model(
            formula,
            data,
            priors={"b": bmb.Prior("Normal", mu=0, sigma=0.2)},
            center_predictors=False,
        )
        idata = model.fit(draws=100, chains=2, random_seed=123)
        new_data = data.iloc[[5, 2, 8]].assign(x=[-0.4, 0.2, 0.6], z=[0.1, 0.0, 0.2])
        self.check_fitted_model(model, idata, [5, 2, 8], conditional_params=("mu", "sigma"))
        self.check_r2(model, idata)
        predicted = model.predict(idata, data=new_data, inplace=False)

        posterior = idata.posterior
        x = new_data.x.to_numpy()
        z = new_data.z.to_numpy()
        b = posterior["b"].to_numpy()[..., None]
        a = (
            posterior["a_Intercept"].to_numpy()[..., None]
            + posterior["a_z"].to_numpy()[..., None] * z
            + b * x
        )
        expected_sigma = np.exp(np.exp(b) + posterior["sigma_z"].to_numpy()[..., None] * z)
        np.testing.assert_allclose(predicted.predictions["mu"], a * x)
        np.testing.assert_allclose(predicted.predictions["sigma"], expected_sigma)

    def test_data_only_nonlinear_predictor(self, data_crossed):
        data = data_crossed.assign(x=np.tanh(data_crossed.continuous))
        model = bmb.Model("Y ~ 0 + nl(exp(x) + 1)", data)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        new_data = data.iloc[[5, 2, 8]].assign(x=[-0.4, 0.2, 0.6])
        self.check_fitted_model(model, idata, [5, 2, 8], conditional_params=("mu",))
        self.check_r2(model, idata)
        predicted = model.predict(idata, data=new_data, inplace=False)

        expected = np.broadcast_to(
            np.exp(new_data.x.to_numpy()) + 1, predicted.predictions["mu"].shape
        )
        np.testing.assert_allclose(predicted.predictions["mu"], expected)

    def test_null_nonlinear_predictor_preserves_scale_link(self, data_crossed):
        data = data_crossed.assign(x=np.tanh(data_crossed.continuous), z=0.2 * data_crossed.dummy)
        formula = bmb.Formula("Y ~ x", "sigma ~ z + nl(0)")
        model = bmb.Model(formula, data, center_predictors=False)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        new_data = data.iloc[[5, 2, 8]].assign(x=[-0.4, 0.2, 0.6], z=[0.1, 0.0, 0.2])
        self.check_fitted_model(model, idata, [5, 2, 8], conditional_params=("mu", "sigma"))
        self.check_r2(model, idata)
        predicted = model.predict(idata, data=new_data, inplace=False)

        posterior = idata.posterior
        expected_mu = (
            posterior["Intercept"].to_numpy()[..., None]
            + posterior["x"].to_numpy()[..., None] * new_data.x.to_numpy()
        )
        expected_sigma = np.exp(
            posterior["sigma_Intercept"].to_numpy()[..., None]
            + posterior["sigma_z"].to_numpy()[..., None] * new_data.z.to_numpy()
        )
        np.testing.assert_allclose(predicted.predictions["mu"], expected_mu)
        np.testing.assert_allclose(predicted.predictions["sigma"], expected_sigma)

    def test_nonlinear_parameters(self):
        data = pd.DataFrame(
            {
                "distance": [0.0, 0.5, 1.0, 1.5],
                "attempts": [20, 40, 80, 160],
                "success_rate": [0.42, 0.38, 0.33, 0.29],
            }
        )
        rows = [2, 0]

        formula = bmb.Formula(
            "success_rate ~ p_angle * p_distance",
            "sigma ~ 0.5 * log(1 + mu ** 2 / attempts + sigma_y ** 2)",
            "p_distance ~ 1 + distance",
            nlpars=("p_angle", "p_distance", "sigma_y"),
        )
        model = bmb.Model(formula, data, center_predictors=False)
        idata = model.fit(draws=100, chains=2, random_seed=123, include_response_params=True)
        self.check_fitted_model(model, idata, rows, conditional_params=("mu", "sigma"))
        self.check_r2(model, idata)

        assert set(idata.posterior) == {
            "mu",
            "sigma",
            "p_angle",
            "p_distance_Intercept",
            "p_distance_distance",
            "sigma_y",
        }

    def test_shared_nonlinear_coefficient(self, data_n100):
        data = data_n100.assign(x=np.tanh(data_n100.y2), z=np.tanh(data_n100.y3))
        rows = [4, 12, 28]
        formula = bmb.Formula("y1 ~ z + nl(a * x)", "sigma ~ nl(a + z)", nlpars=("a",))
        model = bmb.Model(formula, data, priors={"a": bmb.Prior("Normal", mu=0, sigma=0.4)})
        idata = model.fit(draws=100, chains=2, random_seed=123, include_response_params=True)
        self.check_fitted_model(model, idata, rows, conditional_params=("mu", "sigma"))
        self.check_r2(model, idata)
        assert set(idata.posterior) == {
            "Intercept",
            "Intercept_centered",
            "z",
            "a",
            "sigma_Intercept",
            "mu",
            "sigma",
        }

    def test_nonlinear_varying_coefficient(self, data_crossed):
        data = data_crossed
        rows = [24, 15, 72]
        formula = bmb.Formula(
            "Y ~ a * continuous",
            "a ~ 1 + offset(dummy) + (1 | site)",
            nlpars=("a",),
        )
        model = bmb.Model(formula, data)
        idata = model.fit(draws=100, chains=2, random_seed=123, include_response_params=True)
        self.check_fitted_model(model, idata, rows, conditional_params=("mu",))
        self.check_r2(model, idata)
        assert set(idata.posterior) == {"mu", "sigma", "a_Intercept", "a_1|site", "a_1|site_sigma"}

    # Missing data and response transformations

    @pytest.mark.parametrize("missing", ["Y", "continuous"], ids=["response", "predictor"])
    def test_missing_data(self, data_crossed, missing):
        data = data_crossed.copy()
        data.loc[1, missing] = np.nan
        retained = data.drop(index=1)
        model = bmb.Model("Y ~ continuous", data, dropna=True)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        self.check_fitted_model(model, idata, [5, 2, 8], conditional_params=("mu",))
        self.check_r2(model, idata)
        np.testing.assert_array_equal(idata.observed_data["Y"], retained.Y)

    def test_weighted_offset_with_missing_weights(self, data_n100):
        data = data_n100.assign(
            y=data_n100.y1,
            weight=np.linspace(0.5, 1.5, len(data_n100)),
        )
        data.loc[1, "weight"] = np.nan
        retained = data.drop(index=1)
        rows = [5, 2, 8]
        new_data = retained.iloc[rows]

        model = bmb.Model("weighted(y, weight) ~ y2 + offset(y3)", data, dropna=True)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        reweighted = model.compute_log_likelihood(
            idata, data=new_data.assign(weight=2 * new_data.weight), inplace=False
        )
        fitted, _ = self.check_fitted_model(model, idata, rows, conditional_params=("mu",))
        self.check_r2(model, idata)

        np.testing.assert_array_equal(idata.observed_data["y"], retained.y)
        log_likelihood = fitted.log_likelihood["y"].isel(__obs__=rows)
        np.testing.assert_allclose(reweighted.log_likelihood["y"], 2 * log_likelihood)

    def test_censored_prediction(self):
        data = pd.DataFrame(
            {
                "x": [-1.0, 0.0, 1.0],
                "y": [-0.5, 0.0, 0.5],
                "status": ["left", "none", "right"],
            }
        )
        new_data = data.assign(x=[-0.9, 0.1, 0.9], y=[-0.75, 0.0, 0.75])

        model = bmb.Model("censored(y, status) ~ x", data)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        fitted_conditional = model.predict(
            idata, kind="response_conditional", inplace=False, random_seed=321
        )
        new_conditional = model.predict(
            idata, data=new_data, kind="response_conditional", inplace=False, random_seed=321
        )
        fitted, _ = self.check_fitted_model(model, idata, [2, 0], conditional_params=("mu",))
        self.check_r2_unsupported(model, idata)
        predicted = model.predict(
            idata, data=new_data, kind="response", inplace=False, random_seed=321
        )
        model.compute_log_likelihood(predicted, data=new_data)
        assert np.isfinite(predicted.log_likelihood["y"]).all()

        prediction_cases = (
            (
                fitted.posterior_predictive["y"],
                fitted_conditional.posterior_predictive["y"],
                data.y,
            ),
            (predicted.predictions["y"], new_conditional.predictions["y"], new_data.y),
        )
        for ordinary, conditional, limits in prediction_cases:
            assert conditional.shape == ordinary.shape
            assert (conditional.isel(__obs__=0) <= limits.iloc[0]).all()
            assert (conditional.isel(__obs__=2) >= limits.iloc[2]).all()
            assert (ordinary.isel(__obs__=0) > limits.iloc[0]).any()
            assert (ordinary.isel(__obs__=2) < limits.iloc[2]).any()

    @pytest.mark.parametrize("bounds", ["lb=lower", "ub=upper", "lower, upper"])
    def test_truncated_prediction(self, bounds):
        data = pd.DataFrame(
            {
                "x": [-1.0, 0.0, 1.0],
                "y": [-0.5, 0.0, 0.5],
                "lower": [-1.0, -1.5, -2.0],
                "upper": [1.0, 1.5, 2.0],
            }
        )
        new_data = data.iloc[[2, 0]].assign(lower=-0.75, upper=0.75)

        model = bmb.Model(f"truncated(y, {bounds}) ~ x", data)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        fitted_conditional = model.predict(
            idata, kind="response_conditional", inplace=False, random_seed=321
        )
        new_conditional = model.predict(
            idata, data=new_data, kind="response_conditional", inplace=False, random_seed=321
        )
        fitted, _ = self.check_fitted_model(model, idata, [2, 0], conditional_params=("mu",))
        self.check_r2_unsupported(model, idata)
        predicted = model.predict(
            idata, data=new_data, kind="response", inplace=False, random_seed=321
        )
        model.compute_log_likelihood(predicted, data=new_data)
        assert np.isfinite(predicted.log_likelihood["y"]).all()

        prediction_cases = (
            (fitted.posterior_predictive["y"], fitted_conditional.posterior_predictive["y"], data),
            (predicted.predictions["y"], new_conditional.predictions["y"], new_data),
        )
        for ordinary, conditional, frame in prediction_cases:
            lower = frame.lower.to_numpy() if "lower" in bounds else -np.inf
            upper = frame.upper.to_numpy() if "upper" in bounds else np.inf
            assert conditional.shape == ordinary.shape
            assert ((conditional >= lower) & (conditional <= upper)).all()
            assert ((ordinary < lower) | (ordinary > upper)).any()

    @pytest.mark.parametrize(
        "bounds, lower, upper",
        [
            ("lb=-0.75", -0.75, np.inf),
            ("ub=0.75", -np.inf, 0.75),
            ("-0.75, 0.75", -0.75, 0.75),
        ],
        ids=["lower", "upper", "two-sided"],
    )
    def test_constrained_prediction(self, bounds, lower, upper):
        data = pd.DataFrame({"x": [-1.0, 0.0, 1.0], "y": [-0.5, 0.0, 0.5]})
        new_data = pd.DataFrame({"x": [0.25, -0.25], "y": [0.1, -0.1]})

        model = bmb.Model(f"constrained(y, {bounds}) ~ x", data)
        idata = model.fit(draws=100, chains=2, random_seed=123)
        fitted, _ = self.check_fitted_model(model, idata, [2, 0], conditional_params=("mu",))
        self.check_r2_unsupported(model, idata)
        predicted = model.predict(
            idata, data=new_data, kind="response", inplace=False, random_seed=321
        )
        model.compute_log_likelihood(predicted, data=new_data)
        assert np.isfinite(predicted.log_likelihood["y"]).all()

        repeated = model.predict(
            idata, data=new_data, kind="response", inplace=False, random_seed=321
        )
        np.testing.assert_array_equal(predicted.predictions["y"], repeated.predictions["y"])

        response_draws = (fitted.posterior_predictive["y"], predicted.predictions["y"])
        for draws in response_draws:
            assert ((draws >= lower) & (draws <= upper)).all()

    # Real sampling
    @pytest.mark.real_sampling
    def test_potential_changes_slope_posterior(self):
        rng = np.random.default_rng(123)
        data = pd.DataFrame({"x": np.linspace(-0.01, 0.01, 24), "y": rng.normal(0, 0.2, 24)})
        # The data barely inform the slope, so the potential should move it towards 2.
        model = bmb.Model(
            "y ~ x",
            data,
            priors={
                "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
                "x": bmb.Prior("Normal", mu=0, sigma=1),
                "sigma": 0.2,
            },
            potentials=[("x", lambda slope: -0.5 * ((slope - 2) / 0.1) ** 2)],
            center_predictors=False,
        )
        idata = model.fit(draws=500, tune=500, chains=2, cores=1, random_seed=123)
        self.check_fitted_model(model, idata, [5, 2, 8], conditional_params=("mu",))
        self.check_r2(model, idata)

        assert idata.posterior["x"].mean().item() == pytest.approx(2, abs=0.05)
        assert idata.posterior["x"].std().item() < 0.15

    @pytest.mark.real_sampling
    def test_recovers_nonlinear_coefficient(self):
        rng = np.random.default_rng(123)
        x = np.linspace(-1, 1, 100)
        data = pd.DataFrame({"x": x, "y": 0.4 + 0.8 * x + rng.normal(0, 0.2, len(x))})
        model = bmb.Model(
            bmb.Formula("y ~ a + b * x", nlpars=("a", "b")),
            data,
            priors={
                "a": bmb.Prior("Normal", mu=0, sigma=1),
                "b": bmb.Prior("Normal", mu=0, sigma=1),
            },
        )
        idata = model.fit(draws=500, tune=500, chains=2, random_seed=123)
        self.check_fitted_model(model, idata, [5, 20, 75], conditional_params=("mu",))
        self.check_r2(model, idata)
        assert idata.posterior["a"].mean().item() == pytest.approx(0.4, abs=0.1)
        assert idata.posterior["b"].mean().item() == pytest.approx(0.8, abs=0.1)


# Family, parent links, data, response, and auxiliary priors.
FAMILY_CASES = [
    ("t", ["identity", "log", "logexpm1", "inverse"], "real", "y", {"nu": 5.0, "sigma": 0.5}),
    ("laplace", ["identity", "log", "logexpm1", "inverse"], "real", "y", {"b": 0.5}),
    (
        "asymmetriclaplace",
        ["identity", "log", "logexpm1", "inverse"],
        "real",
        "y",
        {"b": 2.0, "kappa": 1.5},
    ),
    (
        "exgaussian",
        ["identity", "log", "logexpm1", "inverse"],
        "real",
        "y",
        {"sigma": 0.5, "nu": 0.5},
    ),
    ("exponential", ["identity", "log", "logexpm1", "inverse"], "real", "y", {}),
    ("gamma", ["identity", "log", "logexpm1", "inverse"], "real", "y", {"alpha": 3.0}),
    ("lognormal", ["identity", "log", "logexpm1", "inverse"], "real", "y", {"sigma": 0.5}),
    ("loglogistic", ["identity", "log", "logexpm1", "inverse"], "real", "y", {"alpha": 0.25}),
    (
        "wald",
        ["identity", "log", "logexpm1", "inverse", "inverse_squared"],
        "real",
        "y",
        {"lam": 2.0},
    ),
    ("weibull", ["identity", "log", "logexpm1", "inverse"], "real", "y", {"alpha": 2.0}),
    ("weibull_ph", ["identity", "log", "logexpm1", "inverse"], "real", "y", {"alpha": 2.0}),
    (
        "hurdle_gamma",
        ["identity", "log", "logexpm1", "inverse"],
        "hurdle",
        "y",
        {"alpha": 3.0, "psi": 0.6},
    ),
    (
        "hurdle_lognormal",
        ["identity", "log", "logexpm1", "inverse"],
        "hurdle",
        "y",
        {"sigma": 0.5, "psi": 0.6},
    ),
    ("hurdle_poisson", ["identity", "log", "logexpm1"], "count", "y", {"psi": 0.6}),
    (
        "hurdle_negativebinomial",
        ["identity", "log", "logexpm1", "cloglog"],
        "count",
        "y",
        {"alpha": 3.0, "psi": 0.6},
    ),
    ("poisson", ["identity", "log", "logexpm1"], "count", "y", {}),
    ("negativebinomial", ["identity", "log", "logexpm1", "cloglog"], "count", "y", {"alpha": 3.0}),
    ("zero_inflated_poisson", ["identity", "log", "logexpm1"], "count", "y", {"psi": 0.6}),
    (
        "zero_inflated_negativebinomial",
        ["identity", "log", "logexpm1", "cloglog"],
        "count",
        "y",
        {"alpha": 3.0, "psi": 0.6},
    ),
    ("beta", ["logit", "probit", "cloglog"], "proportion", "y", {"kappa": 5.0}),
    ("ordered_beta", ["logit"], "bounded", "y", {"kappa": 5.0, "cut0": -1.0, "logdelta": 0.3}),
    (
        "zero_one_inflated_beta",
        ["logit", "probit", "cloglog"],
        "bounded",
        "y",
        {"kappa": 5.0, "zoi": 0.4, "coi": 0.5},
    ),
    ("binomial", ["identity", "logit", "probit", "cloglog"], "count", "p(y, n)", {}),
    ("beta_binomial", ["logit", "probit", "cloglog"], "count", "p(y, n)", {"kappa": 5.0}),
    (
        "zero_inflated_binomial",
        ["identity", "logit", "probit", "cloglog"],
        "count",
        "p(y, n)",
        {"psi": 0.6},
    ),
    ("vonmises", ["identity"], "circular", "y", {"kappa": 2.0}),
]


@pytest.mark.usefixtures("mock_pymc_sample")
class TestOtherFamilies(FittedModelChecks):
    @pytest.fixture(
        params=[
            pytest.param(
                (family, link, data_kind, response, auxiliary_priors), id=f"{family}-{link}"
            )
            for family, links, data_kind, response, auxiliary_priors in FAMILY_CASES
            for link in links
        ]
    )
    def family_case(self, request):
        family, link, data_kind, response, auxiliary_priors = request.param
        x = np.linspace(-0.5, 0.5, 24)
        responses = {
            "real": 1 + 0.2 * x,
            "count": np.tile([0, 1, 2, 3], 6),
            "proportion": 0.5 + 0.2 * x,
            "bounded": np.tile([0, 0.3, 0.7, 1], 6),
            "hurdle": np.where(np.arange(24) % 4 == 0, 0, 1 + 0.2 * x),
            "circular": np.linspace(-np.pi + 0.1, np.pi - 0.1, 24),
        }
        data = pd.DataFrame(
            {
                "x": x,
                "category": pd.Categorical(["a", "b", "c"] * 8),
                "group": ["g1", "g2", "g3", "g4"] * 6,
                "y": responses[data_kind],
                "n": 5,
            }
        )
        priors = {
            "Intercept": bmb.Prior("Uniform", lower=0.4, upper=0.6),
            "common": bmb.Prior("Uniform", lower=-0.1, upper=0.1),
            "group_specific": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=0.02)),
            **auxiliary_priors,
        }
        return data, family, link, response, priors

    def test_common_and_group_specific_effects(self, family_case):
        data, family, link, response, priors = family_case
        model = bmb.Model(
            f"{response} ~ x + category + (1 + x | group)",
            data,
            family=family,
            link=link,
            priors=priors,
            center_predictors=False,
        )
        idata = model.fit(draws=50, chains=2, random_seed=123)
        rows = [5, 2, 8]
        parent = model.family.likelihood.parent
        self.check_fitted_model(model, idata, rows, conditional_params=(parent,))
        self.check_r2(model, idata)

        assert set(idata.posterior) == {
            "Intercept",
            "x",
            "category",
            "1|group",
            "1|group_sigma",
            "x|group",
            "x|group_sigma",
        }
        assert idata.posterior["x"].dims == ("chain", "draw")
        assert idata.posterior["category"].dims == ("chain", "draw", "category_dim_reduced")
        assert list(idata.posterior.category_dim_reduced.values) == ["b", "c"]
        assert idata.posterior["1|group"].dims == ("chain", "draw", "group_dim")
        assert idata.posterior["x|group"].dims == ("chain", "draw", "group_dim")

    @pytest.mark.parametrize("link", ["identity", "log", "logexpm1", "inverse"])
    def test_custom_logistic(self, link):
        x = np.linspace(-0.5, 0.5, 24)
        data = pd.DataFrame(
            {
                "x": x,
                "category": pd.Categorical(["a", "b", "c"] * 8),
                "group": ["g1", "g2", "g3", "g4"] * 6,
                "y": 1 + 0.2 * x,
            }
        )
        likelihood = bmb.Likelihood("Logistic", params=["mu", "s"], parent="mu", dist=pm.Logistic)
        family = bmb.Family("logistic", likelihood, link)
        model = bmb.Model(
            "y ~ x + category + (1 + x | group)",
            data,
            family=family,
            center_predictors=False,
            priors={
                "Intercept": bmb.Prior("Uniform", lower=0.4, upper=0.6),
                "common": bmb.Prior("Uniform", lower=-0.1, upper=0.1),
                "group_specific": bmb.Prior(
                    "Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=0.02)
                ),
                "s": 0.5,
            },
        )
        idata = model.fit(draws=50, chains=2, random_seed=123)
        rows = [5, 2, 8]
        self.check_fitted_model(model, idata, rows, conditional_params=("mu",))
        self.check_r2_unsupported(model, idata)

        assert set(idata.posterior) == {
            "Intercept",
            "x",
            "category",
            "1|group",
            "1|group_sigma",
            "x|group",
            "x|group_sigma",
        }
        assert idata.posterior["x"].dims == ("chain", "draw")
        assert idata.posterior["category"].dims == ("chain", "draw", "category_dim_reduced")
        assert idata.posterior["1|group"].dims == ("chain", "draw", "group_dim")
        assert idata.posterior["x|group"].dims == ("chain", "draw", "group_dim")

    @pytest.mark.parametrize("family", ["zero_inflated_poisson", "hurdle_gamma"])
    def test_modeled_psi(self, family):
        data = pd.DataFrame({"y": [0, 1, 2, 3] * 6, "x": np.linspace(-0.5, 0.5, 24)})
        model = bmb.Model(bmb.Formula("y ~ x", "psi ~ x"), data, family=family)
        idata = model.fit(draws=50, chains=2, random_seed=123)
        fitted, predicted = self.check_fitted_model(
            model, idata, [5, 2, 8], conditional_params=("mu", "psi")
        )
        self.check_r2(model, idata)
        assert set(idata.posterior) == {
            "Intercept",
            "Intercept_centered",
            "x",
            "psi_Intercept",
            "psi_Intercept_centered",
            "psi_x",
            *model.marginal_parameters,
        }
        assert ((0 < fitted.posterior["psi"]) & (fitted.posterior["psi"] < 1)).all()
        assert ((0 < predicted.predictions["psi"]) & (predicted.predictions["psi"] < 1)).all()

    @pytest.mark.parametrize(
        "family, link, auxiliary_params",
        [
            ("negativebinomial", "log", ("alpha",)),
            ("laplace", "identity", ("b",)),
            ("gamma", "log", ("alpha",)),
            ("beta", "logit", ("kappa",)),
            ("t", "identity", ("nu", "sigma")),
            ("exgaussian", "identity", ("sigma", "nu")),
            ("lognormal", "log", ("sigma",)),
            ("wald", "log", ("lam",)),
            ("beta_binomial", "logit", ("kappa",)),
        ],
    )
    def test_estimated_auxiliary_parameters(self, family, link, auxiliary_params):
        family_case = next(case for case in FAMILY_CASES if case[0] == family)
        _, _, data_kind, response, _ = family_case
        x = np.linspace(-0.5, 0.5, 24)
        responses = {
            "real": 1 + 0.2 * x,
            "count": np.tile([0, 1, 2, 3], 6),
            "proportion": 0.5 + 0.2 * x,
        }
        data = pd.DataFrame({"y": responses[data_kind], "x": x, "n": 5})
        model = bmb.Model(f"{response} ~ x", data, family=family, link=link)
        idata = model.fit(draws=50, chains=2, random_seed=123)
        self.check_fitted_model(
            model, idata, [5, 2, 8], conditional_params=(model.family.likelihood.parent,)
        )
        self.check_r2(model, idata)
        assert set(idata.posterior) == {"Intercept", "Intercept_centered", "x", *auxiliary_params}
        for param in auxiliary_params:
            assert (idata.posterior[param] > 0).all()

import numpy as np

import pytest
import bambi as bmb
from bambi.terms.smooth import SmoothTerm

RANDOM_SEED = sum(map(ord, "Test smooths"))


@pytest.mark.parametrize("basis", ["cr", "cc", "tp"])
@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("auto_scale", [False, True])
def test_reset_smooth_priors(smooth_data, basis, center, auto_scale):
    period = ", period=5" if basis == "cc" else ""
    name = f"{basis}(x{period}, df=6, center={center})"
    formula = f"y ~ {name}" if center else f"y ~ 0 + {name}"
    expected = bmb.Model(formula, smooth_data, auto_scale=auto_scale)
    term = expected.parameters["mu"].terms[name]
    assert isinstance(term, SmoothTerm)
    expected_priors = term.prior
    custom_priors = {
        key: bmb.Prior(
            "Normal",
            mu=123,
            sigma=bmb.Prior("HalfNormal", sigma=7) if key == "curvature" else 7,
        )
        for key in expected_priors
    }
    model = bmb.Model(formula, smooth_data, auto_scale=auto_scale, priors={name: custom_priors})

    model.set_priors({name: None})

    assert model.parameters["mu"].terms[name].prior == expected_priors
    model.build()


def assert_scaled_default_priors(model, term, response):
    response_std = response.std(ddof=0)
    linear_index = term.null_space_dimension - 1
    linear = term.prior["linear"]
    curvature = term.prior["curvature"]

    if term.by_levels is None:
        expected_linear_sigma = 2.5 * response_std / term.data[:, linear_index].std(ddof=0)
    else:
        expected_linear_sigma = [
            2.5
            * response_std
            / term.data[
                term.transform.by_indexes == i, i * term.basis_dimension + linear_index
            ].std(ddof=0)
            for i in range(len(term.by_levels))
        ]

    assert linear.args["mu"] == 0
    np.testing.assert_allclose(linear.args["sigma"], expected_linear_sigma)
    assert curvature.args["mu"] == 0
    assert curvature.args["sigma"].name == "HalfNormal"
    assert curvature.args["sigma"].args["sigma"] == response_std

    constant = term.prior.get("constant")
    if constant is not None:
        common_terms = tuple(model.parameters["mu"].common_terms.values())
        if common_terms:
            sigma = np.hstack([common_term.prior.args["sigma"] for common_term in common_terms])
            mean = np.hstack([common_term.data.mean(axis=0) for common_term in common_terms])
            expected_constant_sigma = np.sqrt((2.5 * response_std) ** 2 + np.dot(sigma**2, mean**2))
        else:
            expected_constant_sigma = 2.5 * response_std

        assert constant.args["mu"] == response.mean()
        assert constant.args["sigma"] == expected_constant_sigma


def test_grouped_cyclic_smooth_model_builds(grouped_smooth_data):
    name = "cc(x, period=5, df=6, by=group, shared=True)"
    model = bmb.Model(f"y ~ group + {name}", grouped_smooth_data)

    assert isinstance(model.parameters["mu"].terms[name], SmoothTerm)
    model.build()


class TestCr:
    @staticmethod
    def name(center):
        return f"cr(x, df=6, center={center})"

    @staticmethod
    def formula(name, center):
        return f"y ~ {name}" if center else f"y ~ 0 + {name}"

    @pytest.mark.parametrize("center", [False, True])
    def test_default_priors(self, smooth_data, center):
        name = self.name(center)
        model = bmb.Model(self.formula(name, center), smooth_data)
        term = model.parameters["mu"].terms[name]

        assert isinstance(term, SmoothTerm)
        model.build()
        assert_scaled_default_priors(model, term, smooth_data.y)

    @pytest.mark.parametrize("center", [False, True])
    @pytest.mark.parametrize("distribution", ["Normal", "StudentT"])
    def test_custom_priors(self, smooth_data, center, distribution):
        name = self.name(center)
        kwargs = {"nu": 4} if distribution == "StudentT" else {}
        priors = {
            "linear": bmb.Prior(distribution, mu=2, sigma=4, **kwargs),
            "curvature": bmb.Prior(
                distribution,
                mu=0,
                sigma=bmb.Prior("HalfNormal", sigma=3),
                **kwargs,
            ),
        }
        if not center:
            priors["constant"] = bmb.Prior(distribution, mu=1, sigma=3, **kwargs)

        model = bmb.Model(self.formula(name, center), smooth_data, priors={name: priors})
        term = model.parameters["mu"].terms[name]

        assert isinstance(term, SmoothTerm)
        model.build()

    def test_incompatible_arr_rejected(self, smooth_data):
        name = self.name(center=True)
        priors = {
            "linear": bmb.Prior("Normal", mu=0, sigma=1),
            "curvature": bmb.Prior("Normal", mu=[0, 1], sigma=1),
        }
        model = bmb.Model(self.formula(name, center=True), smooth_data, priors={name: priors})

        with pytest.raises(ValueError):
            model.build()

    def test_alias(self, smooth_data):
        name = self.name(center=True)
        model = bmb.Model(self.formula(name, center=True), smooth_data)
        model.set_alias({name: "curve"})
        model.build()

        assert model.backend.model.named_vars_to_dims["curve"] == ("curve_dim",)

    def test_group_specific_smooth_rejected(self, grouped_smooth_data):
        with pytest.raises(NotImplementedError, match="Group-specific smooths"):
            bmb.Model("y ~ (cr(x, df=6) | group)", grouped_smooth_data)


class TestCrTpBy:
    @pytest.fixture(autouse=True, params=["cr", "tp"])
    def set_basis(self, request):
        self.basis = request.param

    def name(self, center, shared):
        return f"{self.basis}(x, df=6, by=group, center={center}, shared={shared})"

    @staticmethod
    def formula(name, center):
        return f"y ~ group + {name}" if center else f"y ~ 0 + group + {name}"

    @pytest.mark.parametrize("center", [False, True])
    @pytest.mark.parametrize("shared", [False, True])
    def test_default_priors(self, grouped_smooth_data, center, shared):
        name = self.name(center, shared)
        model = bmb.Model(self.formula(name, center), grouped_smooth_data)
        term = model.parameters["mu"].terms[name]

        assert isinstance(term, SmoothTerm)
        model.build()
        assert_scaled_default_priors(model, term, grouped_smooth_data.y)
        scale = model.backend.model[f"{name}_sigma"]
        assert scale.type.shape == (() if shared else (3,))

    @pytest.mark.parametrize("center", [False, True])
    @pytest.mark.parametrize("shared", [False, True])
    @pytest.mark.parametrize("distribution", ["Normal", "StudentT"])
    def test_custom_priors(self, grouped_smooth_data, center, shared, distribution):
        name = self.name(center, shared)
        kwargs = {"nu": 4} if distribution == "StudentT" else {}
        curvature_size = 5 if center else 4
        priors = {
            "linear": bmb.Prior(distribution, mu=[2, 3, 4], sigma=4, **kwargs),
            "curvature": bmb.Prior(
                distribution,
                mu=np.arange(curvature_size)[None, :],
                sigma=bmb.Prior("HalfNormal", sigma=3),
                **kwargs,
            ),
        }
        if not center:
            priors["constant"] = bmb.Prior(distribution, mu=[1], sigma=3, **kwargs)

        model = bmb.Model(self.formula(name, center), grouped_smooth_data, priors={name: priors})
        term = model.parameters["mu"].terms[name]

        assert isinstance(term, SmoothTerm)
        model.build()

    @pytest.mark.parametrize("ordered", [False, True])
    def test_coord_matches_order(self, grouped_smooth_data, ordered):
        data = grouped_smooth_data.copy()
        data["group"] = data.group.cat.set_categories(["b", "c", "a"], ordered=ordered)
        name = f"{self.basis}(x, df=6, by=group)"
        model = bmb.Model(f"y ~ 0 + group + {name}", data)
        model.build()

        expected = ("b", "c", "a") if ordered else ("a", "b", "c")
        assert model.backend.model.coords["group_dim"] == expected

    @pytest.mark.parametrize("shared", [False, True])
    @pytest.mark.parametrize("distribution", ["Normal", "StudentT"])
    def test_hyperpriors(self, grouped_smooth_data, shared, distribution):
        name = self.name(center=True, shared=shared)
        curvature = bmb.Prior(
            distribution,
            mu=0,
            sigma=bmb.Prior("HalfNormal", sigma=bmb.Prior("HalfNormal", sigma=1)),
        )
        if distribution == "StudentT":
            curvature.update(nu=4)
        priors = {
            "linear": bmb.Prior("Normal", mu=0, sigma=1),
            "curvature": curvature,
        }
        model = bmb.Model(
            self.formula(name, center=True), grouped_smooth_data, priors={name: priors}
        )
        model.set_alias({name: "curve"})
        model.build()

        scale_name = "curve_sigma" if distribution == "Normal" else "curve_curvature_sigma"
        expected_shape = () if shared else (3,)
        assert model.backend.model[scale_name].type.shape == expected_shape

    def test_alias(self, grouped_smooth_data):
        name = self.name(center=True, shared=False)
        model = bmb.Model(self.formula(name, center=True), grouped_smooth_data)
        model.set_alias({name: "curve"})
        model.build()

        assert model.backend.model.named_vars_to_dims["curve"] == ("group_dim", "curve_dim")

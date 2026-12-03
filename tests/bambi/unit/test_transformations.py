import re
from bambi.transformations import HSGP
import numpy as np
from bambi.transformations import counts
import pytest
import pandas as pd
from formulae.transforms import CyclicCubicSpline, NaturalCubicSpline, ThinPlateRegressionSpline
from bambi.transformations import CCSpline, CRSpline, TPSpline
import pymc as pm
from bambi.backend.pymc.utils import make_weighted_distribution
from bambi.transformations import CompetingRisks, censored, constrained, counts, truncated, weighted

RANDOM_SEED = sum(map(ord, "Test smooths"))


class TestCr:
    @staticmethod
    def name(center):
        return f"cr(x, df=6, center={center})"

    @staticmethod
    def formula(name, center):
        return f"y ~ {name}" if center else f"y ~ 0 + {name}"

    def test_explicit_knots(self, smooth_data):
        spline = CRSpline()
        spline(smooth_data.x, knots=[1, 2, 3, 4], lower_bound=0, upper_bound=5)

        np.testing.assert_array_equal(spline._knots, [0, 1, 2, 3, 4, 5])

    @pytest.mark.parametrize("center", [False, True])
    def test_random_basis(self, smooth_data, center):
        original, adapted = NaturalCubicSpline(), CRSpline()
        original(smooth_data.x, df=6, center=center)

        np.testing.assert_allclose(
            adapted(smooth_data.x, df=6, center=center),
            original.to_random(),
        )

    def test_grouped_explicit_knots(self, grouped_smooth_data):
        spline = CRSpline()
        spline(
            grouped_smooth_data.x,
            by=grouped_smooth_data.group,
            knots=[0.2, 0.4, 0.6, 0.8],
            lower_bound=-2,
            upper_bound=3,
        )

        for group_spline in spline.group_splines:
            np.testing.assert_array_equal(group_spline._knots, [-2, 0.2, 0.4, 0.6, 0.8, 3])


class TestCc:
    @staticmethod
    def name(center):
        return f"cc(x, period=5, df=6, center={center})"

    @pytest.mark.parametrize("center", [False, True])
    def test_random_basis(self, smooth_data, center):
        original, adapted = CyclicCubicSpline(), CCSpline()
        original(smooth_data.x, period=5, df=6, center=center)

        np.testing.assert_allclose(
            adapted(smooth_data.x, period=5, df=6, center=center),
            original.to_random(),
        )


class TestTp:
    @staticmethod
    def name(center):
        return f"tp(x, df=6, center={center})"

    @pytest.mark.parametrize("center", [False, True])
    def test_random_basis(self, smooth_data, center):
        original, adapted = ThinPlateRegressionSpline(), TPSpline()
        original(smooth_data.x, df=6, center=center)

        np.testing.assert_allclose(
            adapted(smooth_data.x, df=6, center=center),
            original.to_random(),
        )

    @pytest.mark.parametrize("center", [False, True])
    def test_by_requires_enough_unique_values_per_group(self, center):
        x = np.concatenate([np.linspace(0, 1, 20), np.arange(5)])
        by = pd.Series(["a"] * 20 + ["b"] * 5)
        with pytest.raises(ValueError, match="requires at least.*unique values"):
            TPSpline()(x, df=6, center=center, by=by)


@pytest.mark.parametrize(
    "transform, kwargs",
    [(CRSpline, {}), (CCSpline, {"period": 5}), (TPSpline, {"max_knots": 12, "seed": 67})],
)
@pytest.mark.parametrize("center", [False, True])
def test_grouped_basis_matches_independent_splines(grouped_smooth_data, transform, kwargs, center):
    data = grouped_smooth_data
    spline = transform()
    basis = spline(data.x, df=6, center=center, by=data.group, **kwargs)
    assert basis.shape == (len(data), 18)
    np.testing.assert_array_equal(spline.by_levels, ["c", "a", "b"])
    for i, level in enumerate(spline.by_levels):
        rows = np.asarray(data.group == level)
        independent = transform()
        expected = independent(data.x[rows], df=6, center=center, **kwargs)
        np.testing.assert_allclose(basis[rows, i * 6 : (i + 1) * 6], expected)
        np.testing.assert_array_equal(basis[~rows, i * 6 : (i + 1) * 6], 0)
        if center:
            np.testing.assert_allclose(expected.sum(axis=0), 0, atol=1e-10)
        # New data can contain only one of the training groups and extrapolate.
        new_x = np.array([-3.0, 4.0])
        new_by = pd.Series([level, level])
        new_basis = spline(new_x, by=new_by, **kwargs)
        np.testing.assert_allclose(new_basis[:, i * 6 : (i + 1) * 6], independent(new_x, **kwargs))
        np.testing.assert_array_equal(new_basis[:, : i * 6], 0)
        np.testing.assert_array_equal(new_basis[:, (i + 1) * 6 :], 0)


@pytest.mark.parametrize(
    "transform, kwargs", [(CRSpline, {}), (CCSpline, {"period": 5}), (TPSpline, {})]
)
def test_grouped_smooth_invalid_levels(grouped_smooth_data, transform, kwargs):
    data = grouped_smooth_data
    with pytest.raises(ValueError, match="must be categorical"):
        transform()(data.x, df=6, by=pd.Series(np.zeros(len(data))), **kwargs)
    missing = data.group.copy()
    missing.iloc[0] = None

    with pytest.raises(ValueError, match="cannot contain missing"):
        transform()(data.x, df=6, by=missing, **kwargs)
    spline = transform()
    spline(data.x, df=6, by=data.group, **kwargs)

    with pytest.raises(ValueError, match="Supply 'by'"):
        spline.eval([0.5])

    with pytest.raises(ValueError, match="Unknown level"):
        spline.eval([0.5], pd.Series(["unknown"]))


def test_censored():
    df = pd.DataFrame(
        {
            "x": [1, 2, 3, 4, 5],
            "status": ["none", "right", "none", "left", "none"],
        }
    )

    df_bad = pd.DataFrame({"x": [1, 2], "status": ["foo", "bar"]})

    x = censored(df["x"], df["status"])
    assert x.shape == (5, 2)
    assert (x[:, -1] == np.array([0, 1, 0, -1, 0])).all()

    # Statuses are not the expected
    with pytest.raises(AssertionError, match="Statuses must be in"):
        censored(df_bad["x"], df_bad["status"])

    # Bad number of arguments
    with pytest.raises(TypeError, match="missing 1 required positional argument"):
        censored(df["x"])

    with pytest.raises(TypeError, match="takes 2 positional arguments but 3 were given"):
        censored(df["x"], df["x"], df["status"])

    # Bad length
    with pytest.raises(AssertionError):
        censored(df["x"], df_bad["status"])

    # Interval censoring is not supported
    with pytest.raises(AssertionError, match="Statuses must be in"):
        censored(df["x"], ["none", "right", "interval", "left", "none"])


def test_competing_risks():
    transform = CompetingRisks()
    result = transform(
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.array(["right", "event", "event", "right"]),
        np.array(["none", "cause_b", "cause_a", "none"]),
    )

    assert result.shape == (4, 3)
    assert np.array_equal(result[:, 1], [1, 0, 0, 1])
    assert np.array_equal(result[:, 2], [0, 2, 1, 0])
    # The stateful transform preserves training codes when a cause is absent in new data.
    result = transform(np.array([6.0]), np.array(["event"]), np.array(["cause_b"]))
    assert np.array_equal(result[:, 2], [2])

    with pytest.raises(ValueError, match="Unknown competing-risks cause"):
        transform(np.array([7.0]), np.array(["event"]), np.array(["cause_c"]))

    with pytest.raises(ValueError, match="Left censoring is not supported"):
        CompetingRisks()(np.array([1.0]), np.array(["left"]), np.array(["cause_a"]))

    with pytest.raises(ValueError, match="must contain only"):
        CompetingRisks()(np.array([1.0]), np.array(["interval"]), np.array(["none"]))

    with pytest.raises(ValueError, match="must not be 'none' when status is 'event'"):
        CompetingRisks()(np.array([1.0]), np.array(["event"]), np.array(["none"]))

    with pytest.raises(ValueError, match="must be 'none' when status is 'right'"):
        CompetingRisks()(np.array([1.0]), np.array(["right"]), np.array(["cause_a"]))

    with pytest.raises(ValueError, match="cannot contain missing values"):
        CompetingRisks()(np.array([1.0]), np.array(["right"]), np.array([np.nan]))

    with pytest.raises(ValueError, match="requires at least one observed cause"):
        CompetingRisks()(np.array([1.0]), np.array(["right"]), np.array(["none"]))


def test_counts():
    y1 = np.array([1, 2, 3])
    y2 = np.array([3, 4, 3])
    totals = np.array([4, 6, 6])

    result = counts(y1, y2)
    assert np.array_equal(result, np.column_stack([y1, y2]))

    assert np.array_equal(counts(y1, y2, n=totals), result)
    assert np.array_equal(
        counts(np.array([1, 2]), np.array([3, 2]), n=4), np.array([[1, 3], [2, 2]])
    )

    with pytest.raises(ValueError, match="must sum to 'n'"):
        counts(y1, y2, n=5)

    with pytest.raises(ValueError, match="length of 'n'"):
        counts(y1, y2, n=np.array([4, 6]))


def test_truncated():
    x = np.array([-3, -2, -1, 0, 0, 0, 1, 1, 2, 3])
    lower = -5
    upper = 4.5
    lower_arr = np.array([-5] * 6 + [-4] * 4)
    upper_arr = np.array([5] * 6 + [5.35] * 4)

    # Arguments and expected outcomes
    iterable = {
        "lower": (lower, None, lower, lower_arr, None, lower_arr),
        "upper": (None, upper, upper, None, upper_arr, upper_arr),
        "elower": (lower, -np.inf, lower, lower_arr, -np.inf, lower_arr),
        "eupper": (np.inf, upper, upper, np.inf, upper_arr, upper_arr),
    }

    for l, u, el, eu in zip(*iterable.values()):
        result = truncated(x, lb=l, ub=u)
        assert result.shape == (10, 3)
        assert (result[:, 0] == x).all()
        assert (result[:, 1] == el).all()
        assert (result[:, 2] == eu).all()

    with pytest.raises(ValueError, match="'lb' and 'ub' cannot both be None"):
        truncated(x)

    with pytest.raises(ValueError, match="'truncated' only works with 1-dimensional arrays"):
        truncated(np.column_stack([x, x]))

    with pytest.raises(AssertionError, match="The length of 'lb' must be equal to the one of 'x'"):
        truncated(x, np.array([-5, -6]))

    with pytest.raises(AssertionError, match="The length of 'ub' must be equal to the one of 'x'"):
        truncated(x, ub=np.array([5, 6]))

    with pytest.raises(ValueError, match="'lb' must be 0 or 1 dimensional."):
        truncated(x, np.column_stack([lower_arr, lower_arr]))

    with pytest.raises(ValueError, match="'ub' must be 0 or 1 dimensional."):
        truncated(x, ub=np.column_stack([upper_arr, upper_arr]))


def test_constrained():
    x = np.array([-3, -2, -1, 0, 0, 0, 1, 1, 2, 3])
    lower = -5
    upper = 4.5

    # Arguments and expected outcomes
    iterable = {
        "lower": (lower, None, lower),
        "upper": (None, upper, upper),
        "elower": (lower, -np.inf, lower),
        "eupper": (np.inf, upper, upper),
    }

    for l, u, el, eu in zip(*iterable.values()):
        result = constrained(x, lb=l, ub=u)
        assert result.shape == (10, 3)
        assert (result[:, 0] == x).all()
        assert (result[:, 1] == el).all()
        assert (result[:, 2] == eu).all()

    with pytest.raises(ValueError, match="'lb' must be None or scalar."):
        constrained(x, np.array([lower, lower]))

    with pytest.raises(ValueError, match="'ub' must be None or scalar."):
        constrained(x, ub=np.array([upper, upper]))


def test_weighted():
    rng = np.random.default_rng(1234)
    weights = 1 + rng.poisson(lam=3, size=100)
    weights_wrong = rng.normal(size=100)
    y = rng.exponential(scale=3, size=100)

    out = weighted(y, weights)
    assert out.shape == (100, 2)
    assert (out[:, 0] == y).all()
    assert (out[:, 1] == weights).all()

    with pytest.raises(ValueError, match="Weights must be positive"):
        weighted(y, weights_wrong)

    # Draw function works and matches the non-weighted version
    WeightedNormal = make_weighted_distribution(pm.Normal)
    draws1 = pm.draw(WeightedNormal.dist(mu=0, sigma=1), draws=10, random_seed=1234)
    draws2 = pm.draw(pm.Normal.dist(mu=0, sigma=1), draws=10, random_seed=1234)
    assert np.allclose(draws1, draws2)

    WeightedExponential = make_weighted_distribution(pm.Exponential)
    draws1 = pm.draw(WeightedExponential.dist(lam=2.0), draws=10, random_seed=11)
    draws2 = pm.draw(pm.Exponential.dist(lam=2.0), draws=10, random_seed=11)
    assert np.allclose(draws1, draws2)

    # Logp works and is propertly weighted
    weights = np.array([0.5, 1.0, 3.2, 4.5, 1.0])
    values = np.array([-2, -1, 0, 1.0, 2.0])
    logp1 = pm.logp(WeightedNormal.dist(mu=0.5, sigma=0.3, weights=weights), value=values).eval()
    logp2 = pm.logp(pm.Normal.dist(mu=0.5, sigma=0.3), value=values).eval()
    assert np.allclose(logp1 / logp2, weights)

    weights = np.array([1, 2.5, 2.5])
    values = np.array([1, 1, 4.0])
    logp1 = pm.logp(WeightedExponential.dist(lam=2, weights=weights), value=values).eval()
    logp2 = pm.logp(pm.Exponential.dist(2), value=values).eval()

    assert np.allclose(logp1 / logp2, weights)


def test_hsgp_required_params(hsgp_data):
    with pytest.raises(TypeError, match="missing 1 required keyword-only argument: 'm'"):
        HSGP()(hsgp_data["x"], c=1.5)
    with pytest.raises(ValueError, match="Provide one of 'c' or 'L'"):
        HSGP()(hsgp_data["x"], m=10)


def test_hsgp_conflicting_params(hsgp_data):
    with pytest.raises(ValueError, match="Provide one of 'c' or 'L'"):
        HSGP()(hsgp_data["x"], m=10, c=1.5, L=10)


def test_hsgp_m_bad_shape(hsgp_data):
    match = "'m' must be scalar or a sequence with length equal to the number of variables"
    with pytest.raises(ValueError, match=match):
        m = [12, 5]
        HSGP()(hsgp_data["x2"], c=2, m=m)
    with pytest.raises(ValueError, match=match):
        m = [[12, 5], [10, 6], [11, 7]]
        HSGP()(hsgp_data["x2"], c=2, m=m, by=hsgp_data["fac"])
    with pytest.raises(ValueError, match=match):
        m = [10, 10, 10]
        HSGP()(hsgp_data["x"], hsgp_data["y"], c=2, m=m)
    with pytest.raises(ValueError, match=match):
        m = [[10, 10], [10, 10], [10, 10]]
        HSGP()(hsgp_data["x"], hsgp_data["y"], c=2, m=m, by=hsgp_data["group"])


def test_hsgp_c_bad_shape(hsgp_data):
    match = re.escape("1D sequences must be of shape (variables_n, )")
    with pytest.raises(ValueError, match=match):
        c = [2, 1.5, 1.4]
        HSGP()(hsgp_data["x2"], by=hsgp_data["fac"], c=c, m=10)
    match = re.escape("2D sequences must be of shape (groups_n, variables_n)")
    with pytest.raises(ValueError, match=match):
        c = [[2], [1.5]]
        HSGP()(hsgp_data["x2"], by=hsgp_data["fac"], c=c, m=10)
    match = re.escape("1D sequences must be of shape (variables_n, )")
    with pytest.raises(ValueError, match=match):
        c = [2]
        HSGP()(hsgp_data["x"], hsgp_data["y"], c=c, m=10)
    match = re.escape("2D sequences must be of shape (groups_n, variables_n)")
    with pytest.raises(ValueError, match=match):
        c = [[2, 1.5], [1.8, 1.6]]
        HSGP()(hsgp_data["x"], hsgp_data["y"], by=hsgp_data["group"], c=c, m=10)


def test_hsgp_L_bad_shape(hsgp_data):
    match = re.escape("1D sequences must be of shape (variables_n, )")
    with pytest.raises(ValueError, match=match):
        L = [10, 12, 15]
        HSGP()(hsgp_data["x2"], by=hsgp_data["fac"], L=L, m=10)
    match = re.escape("2D sequences must be of shape (groups_n, variables_n)")
    with pytest.raises(ValueError, match=match):
        L = [[10], [12]]
        HSGP()(hsgp_data["x2"], by=hsgp_data["fac"], L=L, m=10)
    match = re.escape("1D sequences must be of shape (variables_n, )")
    with pytest.raises(ValueError, match=match):
        L = [10]
        HSGP()(hsgp_data["x"], hsgp_data["y"], L=L, m=10)
    match = re.escape("2D sequences must be of shape (groups_n, variables_n)")
    with pytest.raises(ValueError, match=match):
        L = [[10, 12], [15, 20]]
        HSGP()(hsgp_data["x"], hsgp_data["y"], by=hsgp_data["group"], L=L, m=10)

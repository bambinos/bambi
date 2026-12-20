"""Unit tests for response and smooth transformations."""

import re

import numpy as np
import pandas as pd
import pytest
from formulae.transforms import CyclicCubicSpline, NaturalCubicSpline, ThinPlateRegressionSpline

from bambi.transformations import (
    CCSpline,
    CRSpline,
    TPSpline,
    CompetingRisks,
    HSGP,
    censored,
    constrained,
    counts,
    truncated,
    weighted,
)

# Spline transformations


def test_cubic_spline_explicit_knots(smooth_data):
    """Test natural cubic splines include the supplied knots and boundary knots."""
    spline = CRSpline()

    spline(smooth_data.x, knots=[1, 2, 3, 4], lower_bound=0, upper_bound=5)

    np.testing.assert_array_equal(spline._knots, [0, 1, 2, 3, 4, 5])


@pytest.mark.parametrize("center", [False, True])
def test_cubic_spline_random_basis(smooth_data, center):
    """Test the cubic spline basis agrees with the reference random basis."""
    reference = NaturalCubicSpline()
    reference(smooth_data.x, df=6, center=center)
    spline = CRSpline()

    basis = spline(smooth_data.x, df=6, center=center)

    np.testing.assert_allclose(basis, reference.to_random())


def test_grouped_cubic_spline_explicit_knots(grouped_smooth_data):
    """Test explicit knots and boundaries are applied to every group spline."""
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


@pytest.mark.parametrize("center", [False, True])
def test_cyclic_spline_random_basis(smooth_data, center):
    """Test the cyclic cubic spline basis agrees with the reference random basis."""
    reference = CyclicCubicSpline()
    reference(smooth_data.x, period=5, df=6, center=center)
    spline = CCSpline()

    basis = spline(smooth_data.x, period=5, df=6, center=center)

    np.testing.assert_allclose(basis, reference.to_random())


@pytest.mark.parametrize("center", [False, True])
def test_thin_plate_spline_random_basis(smooth_data, center):
    """Test the thin-plate spline basis agrees with the reference random basis."""
    reference = ThinPlateRegressionSpline()
    reference(smooth_data.x, df=6, center=center)
    spline = TPSpline()

    basis = spline(smooth_data.x, df=6, center=center)

    np.testing.assert_allclose(basis, reference.to_random())


@pytest.mark.parametrize("center", [False, True])
def test_thin_plate_spline_requires_enough_unique_values_per_group(center):
    """Test each group has enough distinct predictor values for a thin-plate basis."""
    x = np.concatenate([np.linspace(0, 1, 20), np.arange(5)])
    groups = pd.Series(["a"] * 20 + ["b"] * 5)

    with pytest.raises(ValueError, match="requires at least.*unique values"):
        TPSpline()(x, df=6, center=center, by=groups)


@pytest.mark.parametrize(
    ("transform", "kwargs"),
    [
        (CRSpline, {}),
        (CCSpline, {"period": 5}),
        (TPSpline, {"max_knots": 12, "seed": 67}),
    ],
    ids=["cubic", "cyclic", "thin-plate"],
)
@pytest.mark.parametrize("center", [False, True])
def test_grouped_spline_basis_matches_independent_splines(
    grouped_smooth_data, transform, kwargs, center
):
    """Test each group occupies its own block of the grouped spline basis."""
    data = grouped_smooth_data
    spline = transform()

    basis = spline(data.x, df=6, center=center, by=data.group, **kwargs)

    assert basis.shape == (len(data), 18)
    np.testing.assert_array_equal(spline.by_levels, ["c", "a", "b"])

    for index, level in enumerate(spline.by_levels):
        rows = np.asarray(data.group == level)
        independent = transform()
        expected = independent(data.x[rows], df=6, center=center, **kwargs)
        columns = slice(index * 6, (index + 1) * 6)

        # Group-specific columns equal the standalone basis; all other rows are zero.
        np.testing.assert_allclose(basis[rows, columns], expected)
        np.testing.assert_array_equal(basis[~rows, columns], 0)


@pytest.mark.parametrize(
    ("transform", "kwargs"),
    [
        (CRSpline, {}),
        (CCSpline, {"period": 5}),
        (TPSpline, {"max_knots": 12, "seed": 67}),
    ],
    ids=["cubic", "cyclic", "thin-plate"],
)
@pytest.mark.parametrize("center", [False, True])
def test_grouped_spline_new_data_uses_training_bases(
    grouped_smooth_data, transform, kwargs, center
):
    """Test new group-specific bases reuse the training basis when extrapolating."""
    data = grouped_smooth_data
    spline = transform()
    spline(data.x, df=6, center=center, by=data.group, **kwargs)
    new_x = np.array([-3.0, 4.0])

    for index, level in enumerate(spline.by_levels):
        rows = np.asarray(data.group == level)
        independent = transform()
        independent(data.x[rows], df=6, center=center, **kwargs)
        columns = slice(index * 6, (index + 1) * 6)

        basis = spline(new_x, by=pd.Series([level, level]), **kwargs)

        # Only the columns belonging to the requested group contribute.
        np.testing.assert_allclose(basis[:, columns], independent(new_x, **kwargs))
        np.testing.assert_array_equal(basis[:, : columns.start], 0)
        np.testing.assert_array_equal(basis[:, columns.stop :], 0)


@pytest.mark.parametrize(
    "transform", [CRSpline, CCSpline, TPSpline], ids=["cubic", "cyclic", "thin-plate"]
)
def test_grouped_spline_centered_basis_has_zero_column_sums(grouped_smooth_data, transform):
    """Test centered group-specific spline bases have zero column sums."""
    data = grouped_smooth_data
    kwargs = {"period": 5} if transform is CCSpline else {}
    spline = transform()

    basis = spline(data.x, df=6, center=True, by=data.group, **kwargs)

    for index, level in enumerate(spline.by_levels):
        rows = np.asarray(data.group == level)
        columns = slice(index * 6, (index + 1) * 6)
        np.testing.assert_allclose(basis[rows, columns].sum(axis=0), 0, atol=1e-10)


@pytest.mark.parametrize(
    ("transform", "kwargs"),
    [(CRSpline, {}), (CCSpline, {"period": 5}), (TPSpline, {})],
    ids=["cubic", "cyclic", "thin-plate"],
)
def test_grouped_spline_rejects_invalid_training_levels(grouped_smooth_data, transform, kwargs):
    """Test grouped splines reject noncategorical and missing group labels."""
    data = grouped_smooth_data
    missing = data.group.copy()
    missing.iloc[0] = None

    with pytest.raises(ValueError, match="must be categorical"):
        transform()(data.x, df=6, by=pd.Series(np.zeros(len(data))), **kwargs)

    with pytest.raises(ValueError, match="cannot contain missing"):
        transform()(data.x, df=6, by=missing, **kwargs)


@pytest.mark.parametrize(
    ("transform", "kwargs"),
    [(CRSpline, {}), (CCSpline, {"period": 5}), (TPSpline, {})],
    ids=["cubic", "cyclic", "thin-plate"],
)
def test_grouped_spline_rejects_invalid_prediction_levels(grouped_smooth_data, transform, kwargs):
    """Test grouped splines require known group labels when evaluating new data."""
    data = grouped_smooth_data
    spline = transform()
    spline(data.x, df=6, by=data.group, **kwargs)

    with pytest.raises(ValueError, match="Supply 'by'"):
        spline.eval([0.5])

    with pytest.raises(ValueError, match="Unknown level"):
        spline.eval([0.5], pd.Series(["unknown"]))


# Response transformations


def test_censored_encodes_statuses():
    """Test censoring statuses are encoded alongside observed response values."""
    values = np.array([1, 2, 3, 4, 5])
    statuses = ["none", "right", "none", "left", "none"]

    result = censored(values, statuses)

    np.testing.assert_array_equal(
        result,
        np.column_stack([values, [0, 1, 0, -1, 0]]),
    )


@pytest.mark.parametrize(
    "statuses",
    [
        ["foo", "bar"],
        ["none", "interval"],
    ],
    ids=["unknown", "interval"],
)
def test_censored_rejects_unsupported_statuses(statuses):
    """Test censored responses reject unknown and interval-censoring statuses."""
    values = np.arange(len(statuses))

    with pytest.raises(AssertionError, match="Statuses must be in"):
        censored(values, statuses)


def test_censored_rejects_mismatched_lengths():
    """Test censored responses reject status arrays of the wrong length."""
    with pytest.raises(AssertionError):
        censored([1, 2, 3, 4, 5], ["none", "right"])


def test_censored_requires_exactly_two_arguments():
    """Test censored responses require exactly one value and one status argument."""
    values = np.arange(3)
    statuses = ["none", "right", "left"]

    with pytest.raises(TypeError, match="missing 1 required positional argument"):
        censored(values)

    with pytest.raises(TypeError, match="takes 2 positional arguments but 3 were given"):
        censored(values, values, statuses)


def test_competing_risks_encodes_status_and_cause():
    """Test competing-risk status and cause labels map to stable integer codes."""
    transform = CompetingRisks()
    times = np.array([1.0, 2.0, 3.0, 4.0])
    statuses = np.array(["right", "event", "event", "right"])
    causes = np.array(["none", "cause_b", "cause_a", "none"])

    result = transform(times, statuses, causes)

    assert result.shape == (4, 3)
    np.testing.assert_array_equal(result[:, 0], times)
    np.testing.assert_array_equal(result[:, 1], [1, 0, 0, 1])
    np.testing.assert_array_equal(result[:, 2], [0, 2, 1, 0])


def test_competing_risks_reuses_training_cause_codes():
    """Test cause codes remain stable when new observations omit a known cause."""
    transform = CompetingRisks()
    transform(
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.array(["right", "event", "event", "right"]),
        np.array(["none", "cause_b", "cause_a", "none"]),
    )

    result = transform(np.array([6.0]), np.array(["event"]), np.array(["cause_b"]))

    np.testing.assert_array_equal(result[:, 2], [2])


def test_competing_risks_rejects_unseen_causes():
    """Test competing risks reject causes not observed during training."""
    transform = CompetingRisks()
    transform([1.0, 2.0], ["event", "event"], ["cause_a", "cause_b"])

    with pytest.raises(ValueError, match="Unknown competing-risks cause"):
        transform([3.0], ["event"], ["cause_c"])


@pytest.mark.parametrize(
    ("status", "cause", "message"),
    [
        ("left", "cause_a", "Left censoring is not supported"),
        ("interval", "none", "must contain only"),
        ("event", "none", "must not be 'none' when status is 'event'"),
        ("right", "cause_a", "must be 'none' when status is 'right'"),
        ("right", np.nan, "cannot contain missing values"),
        ("right", "none", "requires at least one observed cause"),
    ],
    ids=[
        "left-censoring",
        "invalid-status",
        "event-without-cause",
        "censoring-with-cause",
        "missing-cause",
        "no-observed-cause",
    ],
)
def test_competing_risks_rejects_invalid_status_cause_pairs(status, cause, message):
    """Test invalid combinations of event status and cause are rejected."""
    with pytest.raises(ValueError, match=message):
        CompetingRisks()([1.0], [status], [cause])


def test_counts_stacks_responses_and_validates_totals():
    """Test count responses are stacked and validated against scalar or vector totals."""
    first = np.array([1, 2, 3])
    second = np.array([3, 4, 3])
    totals = np.array([4, 6, 6])

    actual = counts(first, second)

    np.testing.assert_array_equal(actual, np.column_stack([first, second]))
    np.testing.assert_array_equal(counts(first, second, n=totals), actual)
    np.testing.assert_array_equal(
        counts([1, 2], [3, 2], n=4),
        [[1, 3], [2, 2]],
    )


def test_counts_rejects_incorrect_totals():
    """Test count responses reject totals inconsistent with the observed counts."""
    first = np.array([1, 2, 3])
    second = np.array([3, 4, 3])

    with pytest.raises(ValueError, match="must sum to 'n'"):
        counts(first, second, n=5)

    with pytest.raises(ValueError, match="length of 'n'"):
        counts(first, second, n=np.array([4, 6]))


@pytest.mark.parametrize(
    ("lower", "upper", "expected_lower", "expected_upper"),
    [
        (-5, None, -5, np.inf),
        (None, 4.5, -np.inf, 4.5),
        (-5, 4.5, -5, 4.5),
        (np.array([-5] * 6 + [-4] * 4), None, np.array([-5] * 6 + [-4] * 4), np.inf),
        (None, np.array([5] * 6 + [5.35] * 4), -np.inf, np.array([5] * 6 + [5.35] * 4)),
        (
            np.array([-5] * 6 + [-4] * 4),
            np.array([5] * 6 + [5.35] * 4),
            np.array([-5] * 6 + [-4] * 4),
            np.array([5] * 6 + [5.35] * 4),
        ),
    ],
    ids=[
        "lower-scalar",
        "upper-scalar",
        "both-scalars",
        "lower-array",
        "upper-array",
        "both-arrays",
    ],
)
def test_truncated_encodes_bounds(lower, upper, expected_lower, expected_upper):
    """Test truncated responses encode scalar, vector, and missing bounds."""
    values = np.array([-3, -2, -1, 0, 0, 0, 1, 1, 2, 3])

    result = truncated(values, lb=lower, ub=upper)

    assert result.shape == (len(values), 3)
    np.testing.assert_array_equal(result[:, 0], values)
    np.testing.assert_array_equal(result[:, 1], np.broadcast_to(expected_lower, values.shape))
    np.testing.assert_array_equal(result[:, 2], np.broadcast_to(expected_upper, values.shape))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "'lb' and 'ub' cannot both be None"),
        ({"lb": np.array([-5, -6])}, "The length of 'lb' must be equal to the one of 'x'"),
        ({"ub": np.array([5, 6])}, "The length of 'ub' must be equal to the one of 'x'"),
        ({"lb": np.ones((10, 2))}, "'lb' must be 0 or 1 dimensional."),
        ({"ub": np.ones((10, 2))}, "'ub' must be 0 or 1 dimensional."),
    ],
    ids=["missing-bounds", "short-lower", "short-upper", "matrix-lower", "matrix-upper"],
)
def test_truncated_rejects_invalid_bounds(kwargs, message):
    """Test truncated responses reject missing or improperly shaped bounds."""
    values = np.array([-3, -2, -1, 0, 0, 0, 1, 1, 2, 3])

    with pytest.raises(ValueError, match=re.escape(message)):
        truncated(values, **kwargs)


def test_truncated_rejects_nan_bound():
    """Reject NaN in a truncation bound."""
    # A comparison between the bounds alone would let NaN through.
    values = np.array([1.0, 2.0])

    with pytest.raises(ValueError, match="Truncation bounds cannot be NaN"):
        truncated(values, lb=np.nan, ub=5)


def test_truncated_rejects_multidimensional_responses():
    """Test truncated responses require one-dimensional observations."""
    values = np.arange(5)

    with pytest.raises(ValueError, match="'truncated' only works with 1-dimensional arrays"):
        truncated(np.column_stack([values, values]), lb=-5)


@pytest.mark.parametrize(
    ("lower", "upper", "expected_lower", "expected_upper"),
    [
        (-5, None, -5, np.inf),
        (None, 4.5, -np.inf, 4.5),
        (-5, 4.5, -5, 4.5),
    ],
    ids=["lower", "upper", "both"],
)
def test_constrained_encodes_scalar_bounds(lower, upper, expected_lower, expected_upper):
    """Test constrained responses encode scalar limits and unbounded sides."""
    values = np.array([-3, -2, -1, 0, 0, 0, 1, 1, 2, 3])

    result = constrained(values, lb=lower, ub=upper)

    assert result.shape == (len(values), 3)
    np.testing.assert_array_equal(result[:, 0], values)
    np.testing.assert_array_equal(result[:, 1], np.broadcast_to(expected_lower, values.shape))
    np.testing.assert_array_equal(result[:, 2], np.broadcast_to(expected_upper, values.shape))


@pytest.mark.parametrize("kwargs", [{"lb": [-5, -5]}, {"ub": [4.5, 4.5]}], ids=["lower", "upper"])
def test_constrained_rejects_nonscalar_bounds(kwargs):
    """Test constrained responses reject observation-specific bound arrays."""
    values = np.arange(3)
    message = "'lb' must be None or scalar." if "lb" in kwargs else "'ub' must be None or scalar."

    with pytest.raises(ValueError, match=re.escape(message)):
        constrained(values, **kwargs)


def test_weighted_encodes_vector_and_scalar_weights():
    """Test weighted responses repeat scalars and preserve observation weights."""
    vector = weighted([1.2, 3.4, 2.1], [0.5, 0, 2])
    scalar = weighted([1.2, 3.4], 2)

    np.testing.assert_array_equal(vector, [[1.2, 0.5], [3.4, 0], [2.1, 2]])
    np.testing.assert_array_equal(scalar, [[1.2, 2], [3.4, 2]])


def test_weighted_accepts_column_vector():
    """A single response column leaves the second column for the weights."""
    result = weighted([[1.2], [3.4]], [0.5, 2])
    np.testing.assert_array_equal(result, [[1.2, 0.5], [3.4, 2]])


@pytest.mark.parametrize("x", [1.2, np.empty((2, 0)), [[1, 11], [2, 12]]])
def test_weighted_rejects_invalid_response_shapes(x):
    """Extra response columns would be read as weights by the backend."""
    with pytest.raises(ValueError, match="one value per observation"):
        weighted(x, [0.5, 2])


@pytest.mark.parametrize("weights", [[1, -0.5], -0.5], ids=["vector", "scalar"])
def test_weighted_rejects_negative_weights(weights):
    """Test negative scalar or observation-specific weights are rejected."""
    with pytest.raises(ValueError, match="Weights must be positive"):
        weighted([1.2, 3.4], weights)


@pytest.mark.parametrize("weights", [[[1, 2], [3, 4]], [1, 2, 3]], ids=["matrix", "wrong-length"])
def test_weighted_rejects_incompatible_weight_shapes(weights):
    """Test weights must be scalar or one-dimensional with matching length."""
    with pytest.raises(ValueError, match="one-dimensional array matching 'x'"):
        weighted([1.2, 3.4], weights)


# HSGP transformations


def test_hsgp_training_and_new_data():
    """Test grouped HSGP transforms retain training domain statistics on new data."""
    x = np.array([0.0, 2.0, 4.0, 6.0])
    z = np.array([0.0, 3.0, 0.0, 3.0])
    groups = np.array(["b", "a", "b", "a"])
    transform = HSGP()

    values = transform(x, z, m=[3, 5], c=[1.5, 2.0], by=groups)

    np.testing.assert_array_equal(values, [[0, 0, 1], [2, 3, 0], [4, 0, 1], [6, 3, 0]])
    np.testing.assert_array_equal(transform.by_levels, ["a", "b"])
    np.testing.assert_allclose(transform.mean, [[4, 3], [2, 0]])
    assert transform.maximum_distance == pytest.approx(np.sqrt(45))
    np.testing.assert_array_equal(transform.m, [[3, 5]])
    np.testing.assert_array_equal(transform.c, [[1.5, 2], [1.5, 2]])

    new_values = transform([10.0, 12.0], [1.0, 2.0], m=[3, 5], by=["b", "a"])

    # New data preserves the group codes and fitted domain statistics.
    np.testing.assert_array_equal(new_values, [[10, 1, 1], [12, 2, 0]])
    np.testing.assert_allclose(transform.mean, [[4, 3], [2, 0]])
    assert transform.maximum_distance == pytest.approx(np.sqrt(45))


def test_hsgp_without_groups():
    """Test ungrouped HSGP transforms record basis size and domain parameters."""
    transform = HSGP()

    values = transform([0.0, 2.0, 5.0], m=4, L=8)

    np.testing.assert_array_equal(values, [[0], [2], [5]])
    np.testing.assert_array_equal(transform.mean, [7 / 3])
    assert transform.maximum_distance == 5
    np.testing.assert_array_equal(transform.m, [[4]])
    np.testing.assert_array_equal(transform.L, [[8]])


def test_hsgp_requires_basis_size_and_domain_parameter(hsgp_data):
    """Test HSGP requires a basis size and either c or L."""
    with pytest.raises(TypeError, match="missing 1 required keyword-only argument: 'm'"):
        HSGP()(hsgp_data["x"], c=1.5)

    with pytest.raises(ValueError, match="Provide one of 'c' or 'L'"):
        HSGP()(hsgp_data["x"], m=10)


def test_hsgp_rejects_conflicting_domain_parameters(hsgp_data):
    """Test HSGP rejects providing both c and L."""
    with pytest.raises(ValueError, match="Provide one of 'c' or 'L'"):
        HSGP()(hsgp_data["x"], m=10, c=1.5, L=10)


def test_hsgp_rejects_invalid_basis_sizes(hsgp_data):
    """Test basis sizes must match the number of variables and grouping structure."""
    message = "'m' must be scalar or a sequence with length equal to the number of variables"

    with pytest.raises(ValueError, match=message):
        HSGP()(hsgp_data["x2"], c=2, m=[12, 5])

    with pytest.raises(ValueError, match=message):
        HSGP()(hsgp_data["x2"], c=2, m=[[12, 5], [10, 6], [11, 7]], by=hsgp_data["fac"])

    with pytest.raises(ValueError, match=message):
        HSGP()(hsgp_data["x"], hsgp_data["y"], c=2, m=[10, 10, 10])

    with pytest.raises(ValueError, match=message):
        HSGP()(
            hsgp_data["x"],
            hsgp_data["y"],
            c=2,
            m=[[10, 10], [10, 10], [10, 10]],
            by=hsgp_data["group"],
        )


@pytest.mark.parametrize("parameter", ["c", "L"])
def test_hsgp_rejects_invalid_domain_parameter_shapes(hsgp_data, parameter):
    """Test HSGP domain parameters follow variable and group dimensions."""
    one_dimensional_error = re.escape("1D sequences must be of shape (variables_n, )")
    two_dimensional_error = re.escape("2D sequences must be of shape (groups_n, variables_n)")

    with pytest.raises(ValueError, match=one_dimensional_error):
        HSGP()(hsgp_data["x2"], by=hsgp_data["fac"], m=10, **{parameter: [2, 1.5, 1.4]})

    with pytest.raises(ValueError, match=two_dimensional_error):
        HSGP()(hsgp_data["x2"], by=hsgp_data["fac"], m=10, **{parameter: [[2], [1.5]]})

    with pytest.raises(ValueError, match=one_dimensional_error):
        HSGP()(hsgp_data["x"], hsgp_data["y"], m=10, **{parameter: [2]})

    with pytest.raises(ValueError, match=two_dimensional_error):
        HSGP()(
            hsgp_data["x"],
            hsgp_data["y"],
            by=hsgp_data["group"],
            m=10,
            **{parameter: [[2, 1.5], [1.8, 1.6]]},
        )

import math

import pytest

from kura.stats import (
    clopper_pearson,
    percentile,
    regularized_beta,
)


@pytest.mark.parametrize(
    ("p", "expected"),
    [(0, 1.0), (10, 1.0), (50, 5.0), (90, 9.0), (95, 10.0), (100, 10.0)],
)
def test_percentile_nearest_rank(p: float, expected: float) -> None:
    values = [float(v) for v in range(10, 0, -1)]  # unsorted on purpose
    assert percentile(values, p) == expected


def test_percentile_returns_an_observed_value() -> None:
    assert percentile([1.0, 100.0], 50) == 1.0


def test_percentile_rejects_empty() -> None:
    with pytest.raises(ValueError, match="empty"):
        percentile([], 50)


@pytest.mark.parametrize("p", [-1, 101])
def test_percentile_rejects_out_of_range(p: float) -> None:
    with pytest.raises(ValueError, match="p must be"):
        percentile([1.0], p)


# Clopper-Pearson. Reference values are from R's binom.test, which computes the
# same interval with its own beta quantile code.
@pytest.mark.parametrize(
    ("k", "n", "lower", "upper"),
    [
        (3, 10, 0.06673951, 0.65245285),
        (50, 100, 0.39832112, 0.60167888),
        (0, 20, 0.0, 0.16843347),
        (20, 20, 0.83156653, 1.0),
    ],
)
def test_clopper_pearson_matches_reference(k: int, n: int, lower: float, upper: float) -> None:
    got = clopper_pearson(k, n)
    assert got == pytest.approx((lower, upper), abs=1e-7)


@pytest.mark.parametrize("n", [1, 7, 500, 200_000])
def test_clopper_pearson_closed_forms_at_the_edges(n: int) -> None:
    """With no successes, the upper bound solves (1 - p)^n = 0.025 exactly."""
    assert clopper_pearson(0, n)[1] == pytest.approx(1 - 0.025 ** (1 / n), rel=1e-9)
    assert clopper_pearson(n, n)[0] == pytest.approx(0.025 ** (1 / n), rel=1e-9)


@pytest.mark.parametrize(("k", "n"), [(0, 5), (2, 9), (450, 10_000), (61_234, 150_000)])
def test_clopper_pearson_is_symmetric(k: int, n: int) -> None:
    lower, upper = clopper_pearson(k, n)
    flipped_lower, flipped_upper = clopper_pearson(n - k, n)
    assert lower == pytest.approx(1 - flipped_upper, abs=1e-10)
    assert upper == pytest.approx(1 - flipped_lower, abs=1e-10)
    assert lower <= k / n <= upper


@pytest.mark.parametrize(("k", "n"), [(1, 1000), (7, 40), (13, 200), (199, 200)])
def test_clopper_pearson_bounds_meet_their_definition(k: int, n: int) -> None:
    """At the lower bound, seeing k or more successes has probability 0.025; at
    the upper bound, seeing k or fewer does. Checked with direct binomial sums."""

    def pmf(i: int, p: float) -> float:
        return math.comb(n, i) * p**i * (1 - p) ** (n - i)

    lower, upper = clopper_pearson(k, n)
    assert sum(pmf(i, lower) for i in range(k, n + 1)) == pytest.approx(0.025, abs=1e-12)
    assert sum(pmf(i, upper) for i in range(k + 1)) == pytest.approx(0.025, abs=1e-12)


def test_regularized_beta_equals_the_binomial_tail() -> None:
    """P(X >= k) for X ~ Binomial(n, p) is I_p(k, n - k + 1), summed directly here."""
    n = 30
    for p in (0.01, 0.2, 0.5, 0.93):
        for k in range(1, n + 1):
            tail = sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))
            assert regularized_beta(p, k, n - k + 1) == pytest.approx(tail, abs=1e-12)


@pytest.mark.parametrize("x", [0.0, 0.1, 0.5, 0.99, 1.0])
def test_regularized_beta_closed_forms(x: float) -> None:
    assert regularized_beta(x, 1, 1) == pytest.approx(x)
    assert regularized_beta(x, 4, 1) == pytest.approx(x**4)
    assert regularized_beta(x, 1, 3) == pytest.approx(1 - (1 - x) ** 3)


@pytest.mark.parametrize(
    ("k", "n", "confidence"), [(-1, 5, 0.95), (6, 5, 0.95), (0, 0, 0.95), (1, 5, 1.0)]
)
def test_clopper_pearson_rejects_bad_input(k: int, n: int, confidence: float) -> None:
    with pytest.raises(ValueError, match=r"must be|need"):
        clopper_pearson(k, n, confidence)

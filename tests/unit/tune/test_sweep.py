import numpy as np
import pytest

from kura.stats import clopper_pearson
from kura.tune.scores import Scores
from kura.tune.sweep import GRID, Point, choose, near_miss_floor, recommend, sweep


def scores(*values: float) -> Scores:
    return np.array(values, dtype=np.float64)


def test_grid_runs_from_half_to_one_in_thousandths() -> None:
    assert (GRID[0], GRID[1], GRID[-1], len(GRID)) == (0.5, 0.501, 1.0, 501)


def test_counts_hits_at_or_above_the_threshold() -> None:
    s = scores(0.95, 0.9, 0.9, 0.7, np.nan)
    labels = [True, False, True, True, False]
    p90, p91 = sweep(s, labels, thresholds=[0.9, 0.91])
    assert (p90.hits, p90.false_hits) == (3, 1)  # a score equal to the threshold hits
    assert (p91.hits, p91.false_hits) == (1, 0)
    assert p90.pairs == 5  # the unreadable pair counts, as a miss
    assert p90.acceptable == 3
    assert p90.false_hit_rate == pytest.approx(1 / 3)
    assert p90.hit_share == pytest.approx(3 / 5)
    assert p90.recall == pytest.approx(2 / 3)
    assert p90.interval == clopper_pearson(1, 3)


def test_no_hits_means_no_rate_and_never_meets_the_target() -> None:
    [p] = sweep(scores(0.5), [False], thresholds=[0.9])
    assert p.hits == 0
    assert p.false_hit_rate is None
    assert not p.meets(0.05)


def test_rejects_mismatched_labels() -> None:
    with pytest.raises(ValueError, match="differ"):
        sweep(scores(0.5, 0.6), [True])


def point(threshold: float, hits: int, false_hits: int) -> Point:
    return Point(threshold, 1000, 500, hits, false_hits, clopper_pearson(false_hits, hits))


def test_choose_takes_the_loosest_threshold_whose_upper_bound_meets_the_target() -> None:
    points = [
        point(0.80, 400, 40),  # 10%
        point(0.85, 300, 6),  # 2%, upper bound about 4.3%
        point(0.90, 200, 2),
        point(0.95, 20, 0),  # 0%, but the upper bound is about 17%
    ]
    chosen = choose(points, target=0.05)
    assert chosen is not None
    assert chosen.threshold == 0.85
    assert choose(points, target=0.05, floor=0.86) == points[2]
    assert choose(points, target=0.05, floor=0.91) is None  # too few hits above it
    assert choose(points, target=0.001) is None


def test_point_estimate_alone_is_not_enough() -> None:
    p = point(0.9, 100, 4)  # 4%, but the upper bound is about 9.9%
    assert p.false_hit_rate is not None and p.false_hit_rate < 0.05
    assert not p.meets(0.05)


def test_near_miss_floor_is_the_first_threshold_above_every_score() -> None:
    assert near_miss_floor([0.7, 0.991]) == 0.992
    assert near_miss_floor([0.992]) == 0.993  # equal would hit
    assert near_miss_floor([0.2]) == 0.5
    assert near_miss_floor([1.0]) is None
    assert near_miss_floor([]) == 0.5


def test_tuning_set_needs_a_point_of_headroom_held_out_does_not() -> None:
    tuning = [
        point(0.85, 300, 6),  # upper bound about 4.3%: under the target, not under 4%
        point(0.90, 200, 2),  # about 3.6%
    ]
    held_out = [point(0.85, 300, 6), point(0.90, 400, 11)]  # 0.90: about 4.9%, which passes
    rec = recommend(tuning, held_out, 0.05, near_miss_scores=None)
    assert rec.chosen is not None and rec.chosen.threshold == 0.90
    assert rec.held_out is not None and rec.held_out.interval is not None
    assert 0.04 < rec.held_out.interval[1] <= 0.05
    assert rec.verified


def test_recommend_checks_the_held_out_set_once_and_never_chooses_again() -> None:
    tuning = [point(0.88, 300, 4), point(0.90, 200, 2)]
    held_out_bad = [point(0.88, 300, 30), point(0.90, 200, 2)]  # 0.90 would have passed
    rec = recommend(tuning, held_out_bad, 0.05, near_miss_scores=None)
    assert rec.chosen is not None and rec.chosen.threshold == 0.88
    assert rec.held_out == held_out_bad[0]
    assert not rec.verified


def test_recommend_respects_the_near_miss_pairs() -> None:
    tuning = held_out = [point(0.88, 300, 4), point(0.90, 200, 2)]
    rec = recommend(tuning, held_out, 0.05, near_miss_scores=[0.89])
    assert rec.labels_only is not None and rec.labels_only.threshold == 0.88
    assert rec.floor == 0.891
    assert rec.chosen is not None and rec.chosen.threshold == 0.90
    assert rec.verified


def test_recommend_rejects_a_target_inside_the_headroom() -> None:
    with pytest.raises(ValueError, match="headroom"):
        recommend([], [], 0.01, near_miss_scores=None)


def test_recommend_reports_when_no_threshold_clears_the_near_miss_pairs() -> None:
    tuning = [point(0.88, 300, 4)]
    rec = recommend(tuning, tuning, 0.05, near_miss_scores=[1.0])
    assert rec.labels_only is not None
    assert (rec.floor, rec.chosen, rec.held_out, rec.verified) == (None, None, None, False)

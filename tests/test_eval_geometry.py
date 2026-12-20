"""Gap geometry used by the convoy evaluation (tools/eval_convoy.py) and angle wrapping (tools/pose_stats.py)."""
import math

import numpy as np
import pytest

import eval_convoy as ev
import pose_stats

BED = [[1.07, 0.505], [1.07, -0.505], [-1.07, -0.505], [-1.07, 0.505]]
GO2 = [[0.35, 0.155], [0.35, -0.155], [-0.35, -0.155], [-0.35, 0.155]]


def test_point_inside_the_footprint_has_no_gap():
    assert ev.point_gap(BED, (0.0, 0.0, 0.0), [(0.5, 0.2)])[0] == 0.0


def test_point_ahead_of_the_bed():
    assert ev.point_gap(BED, (0.0, 0.0, 0.0), [(2.07, 0.0)])[0] == pytest.approx(1.0)


def test_point_gap_follows_the_pose():
    pose = (10.0, -3.0, math.pi / 2)              # bed facing +y
    assert ev.point_gap(BED, pose, [(10.0, -3.0 + 2.07)])[0] == pytest.approx(1.0)
    assert ev.point_gap(BED, pose, [(10.0 + 1.505, -3.0)])[0] == pytest.approx(1.0)


def test_point_gap_off_a_corner_is_euclidean():
    assert ev.point_gap(BED, (0.0, 0.0, 0.0), [(1.07 + 0.3, 0.505 + 0.4)])[0] == pytest.approx(0.5)


def test_outline_points_lie_on_the_boundary():
    pose = (2.0, 1.0, 0.7)
    pts = ev.outline(BED, *pose, n=20)
    assert pts.shape == (80, 2)
    assert np.allclose(ev.point_gap(BED, pose, pts), 0.0, atol=1e-9)


def test_gap_between_go2_and_bed_in_a_line():
    go2_pose, bed_pose = (0.0, 0.0, 0.0), (-(0.35 + 1.0 + 1.07), 0.0, 0.0)   # bed 1 m behind the Go2, same heading
    assert ev.rect_rect(GO2, go2_pose, BED, bed_pose) == pytest.approx(1.0, abs=1e-6)


def test_rect_gap_is_symmetric():
    a, b = (0.0, 0.0, 0.3), (2.5, 1.5, -1.1)
    assert ev.rect_rect(GO2, a, BED, b) == pytest.approx(ev.rect_rect(BED, b, GO2, a))


def test_overlapping_rects_have_no_gap():
    assert ev.rect_rect(GO2, (0.0, 0.0, 0.0), BED, (0.5, 0.0, 0.4)) == 0.0


def test_stats_skip_missing_values():
    assert ev.stats([]) == "n/a"
    assert ev.stats([float("nan")]) == "n/a"
    assert ev.stats([1.0, float("nan"), 3.0]) == "min 1.00  mean 2.00  max 3.00 m"


@pytest.mark.parametrize("a, expected", [(0.0, 0.0), (3 * math.pi / 2, -math.pi / 2), (-3 * math.pi / 2, math.pi / 2),
                                         (4 * math.pi + 0.1, 0.1)])
def test_wrap(a, expected):
    assert pose_stats.wrap(a) == pytest.approx(expected)

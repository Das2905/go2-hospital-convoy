"""The camera-only follower law (follower/follower_law.py): tag choice, tag size, speed and steering."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

import follower_law as law


def tag(tag_id):
    return SimpleNamespace(tag_id=tag_id)


def square(side, cx=320.0, cy=240.0, angle=0.0):
    h = side / 2.0
    pts = np.array([[-h, -h], [h, -h], [h, h], [-h, h]])
    c, s = math.cos(angle), math.sin(angle)
    return pts @ np.array([[c, s], [-s, c]]) + (cx, cy)


# ---- tag choice ----

def test_centre_tag_preferred_over_side_tags():
    target, shift = law.select_target_tag([tag(law.LEFT_TAG_ID), tag(law.CENTER_TAG_ID), tag(law.RIGHT_TAG_ID)])
    assert target.tag_id == law.CENTER_TAG_ID
    assert shift == 0.0


def test_side_tags_shift_the_aim_to_the_leader_centre_line():
    left, shift_left = law.select_target_tag([tag(law.LEFT_TAG_ID)])
    right, shift_right = law.select_target_tag([tag(law.RIGHT_TAG_ID)])
    assert left.tag_id == law.LEFT_TAG_ID and shift_left == law.SIDE_TAG_CENTER_OFFSET_PX
    assert right.tag_id == law.RIGHT_TAG_ID and shift_right == -law.SIDE_TAG_CENTER_OFFSET_PX


def test_left_tag_wins_over_right_tag():
    target, _ = law.select_target_tag([tag(law.RIGHT_TAG_ID), tag(law.LEFT_TAG_ID)])
    assert target.tag_id == law.LEFT_TAG_ID


@pytest.mark.parametrize("results", [[], [tag(7)], [tag(3), tag(42)]])
def test_no_tracked_tag_gives_no_target(results):
    assert law.select_target_tag(results) == (None, 0.0)


# ---- tag size ----

def test_tag_width_of_a_square_is_its_side():
    assert law.tag_width(square(44.0)) == pytest.approx(44.0)


@pytest.mark.parametrize("angle", [0.3, 1.0, math.pi / 4, 2.5])
def test_tag_width_ignores_in_plane_rotation(angle):
    assert law.tag_width(square(30.0, angle=angle)) == pytest.approx(30.0)


def test_tag_width_ignores_corner_order():
    corners = square(50.0)
    assert law.tag_width(corners[::-1]) == pytest.approx(law.tag_width(corners))


def test_tag_width_of_a_rectangle_is_the_root_of_its_area():
    corners = np.array([[0.0, 0.0], [40.0, 0.0], [40.0, 10.0], [0.0, 10.0]])
    assert law.tag_width(corners) == pytest.approx(20.0)


# ---- speed from tag size ----

def test_speed_holds_at_the_set_point():
    assert law.speed_from_width(law.TARGET_WIDTH) == 0.0


@pytest.mark.parametrize("w", [45, 60, 78.9])
def test_speed_holds_between_set_point_and_too_close(w):
    assert law.speed_from_width(w) == 0.0


@pytest.mark.parametrize("w", [law.WIDTH_TOO_CLOSE, 100, 300])
def test_speed_backs_off_when_too_close(w):
    assert law.speed_from_width(w) == law.BACK_OFF_SPEED < 0.0


@pytest.mark.parametrize("w", [0, 10, 26.9])
def test_speed_is_maximum_when_far(w):
    assert law.speed_from_width(w) == law.MAX_FORWARD_SPEED


def test_speed_ramp_is_continuous_at_its_ends():
    assert law.speed_from_width(law.FAR_WIDTH) == pytest.approx(law.MAX_FORWARD_SPEED)
    assert law.speed_from_width(law.TARGET_WIDTH - 1e-9) == pytest.approx(law.MIN_TRACK_SPEED)


def test_speed_never_increases_as_the_tag_grows():
    widths = np.linspace(0, 120, 1201)
    speeds = [law.speed_from_width(w) for w in widths]
    assert all(b <= a + 1e-12 for a, b in zip(speeds, speeds[1:]))


# ---- steering ----

@pytest.mark.parametrize("offset", [0.0, 0.05, -0.119])
def test_no_steering_inside_the_deadband(offset):
    assert law.steer_from_offset(offset) == (0.0, 1.0, "OBS")


def test_normal_steering_uses_the_normal_gain():
    steer, scale, state = law.steer_from_offset(0.2)
    assert steer == pytest.approx(law.STEER_GAIN_NORMAL * 0.2)
    assert (scale, state) == (1.0, "OBS")


def test_edge_steering_slows_down_and_clamps():
    steer, scale, state = law.steer_from_offset(1.0)
    assert steer == law.MAX_STEER
    assert (scale, state) == (law.EDGE_SPEED_SCALE, "OBS-EDGE")


@pytest.mark.parametrize("offset", [0.2, 0.31, 0.8, 1.0])
def test_steering_is_symmetric(offset):
    right, left = law.steer_from_offset(offset), law.steer_from_offset(-offset)
    assert left[0] == pytest.approx(-right[0])
    assert left[1:] == right[1:]


@pytest.mark.parametrize("offset", np.linspace(-1.0, 1.0, 41))
def test_steering_never_exceeds_the_clamp(offset):
    assert abs(law.steer_from_offset(offset)[0]) <= law.MAX_STEER


# ---- wheel commands ----

def test_straight_ahead_drives_both_wheels_equally():
    assert law.wheel_commands(0.3, 0.0) == (0.3, 0.3)


def test_no_reversed_wheel_while_driving_forward():
    left, right = law.wheel_commands(0.05, law.MAX_STEER)
    assert left > 0.0 and right == 0.0


def test_backing_off_may_reverse_both_wheels():
    left, right = law.wheel_commands(law.BACK_OFF_SPEED, 0.0)
    assert left == right == law.BACK_OFF_SPEED


def test_wheel_commands_are_clamped():
    assert law.wheel_commands(5.0, 0.0) == (law.WHEEL_MAX, law.WHEEL_MAX)
    assert law.wheel_commands(-5.0, 0.0) == (law.WHEEL_MIN, law.WHEEL_MIN)

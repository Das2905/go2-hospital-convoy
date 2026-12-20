"""The camera-only follower law, free of ROS so it can be unit-tested (tests/test_follower_law.py).

follower/bed_follower.py wraps it in a ROS 2 node: AprilTag detections in, wheel commands out. The law itself is
described in that file's docstring; the numbers live here.
"""
import numpy as np

CAM_W, CAM_H = 640, 480
CENTER_TAG_ID, LEFT_TAG_ID, RIGHT_TAG_ID = 0, 1, 2
TRACK_TAG_IDS = (CENTER_TAG_ID, LEFT_TAG_ID, RIGHT_TAG_ID)
SIDE_TAG_CENTER_OFFSET_PX = 85.0
TARGET_WIDTH = 44
WIDTH_TOO_CLOSE = 79
FAR_WIDTH = 27
DETECT_ADAPTIVE_FALLBACK = True
STEER_GAIN_NORMAL, STEER_GAIN_EDGE = 0.25, 0.55
MAX_STEER, EDGE_OFFSET, EDGE_SPEED_SCALE = 0.18, 0.30, 0.65
STEER_DEADBAND, LAST_DIR_OFFSET = 0.12, 0.10
MAX_FORWARD_SPEED, MIN_TRACK_SPEED = 0.52, 0.12
BACK_OFF_SPEED = -0.12
WHEEL_MIN, WHEEL_MAX = -0.3, 1.0
LOST_SEARCH_S, COAST_TURN_RATE, COAST_FORWARD_RATE = 0.35, 0.08, 0.06


def select_target_tag(results):
    """Centre tag first, then a side tag with the aim shifted to the leader's centre line."""
    visible = {tag.tag_id: tag for tag in results if tag.tag_id in TRACK_TAG_IDS}
    if CENTER_TAG_ID in visible:
        return visible[CENTER_TAG_ID], 0.0
    if LEFT_TAG_ID in visible:
        return visible[LEFT_TAG_ID], SIDE_TAG_CENTER_OFFSET_PX
    if RIGHT_TAG_ID in visible:
        return visible[RIGHT_TAG_ID], -SIDE_TAG_CENTER_OFFSET_PX
    return None, 0.0


def tag_width(c):
    """Tag size: sqrt of the corner quadrilateral's area (shoelace)."""
    area = 0.5 * abs((c[0, 0] * c[1, 1] - c[1, 0] * c[0, 1]) + (c[1, 0] * c[2, 1] - c[2, 0] * c[1, 1])
                     + (c[2, 0] * c[3, 1] - c[3, 0] * c[2, 1]) + (c[3, 0] * c[0, 1] - c[0, 0] * c[3, 1]))
    return float(np.sqrt(area))


def speed_from_width(w):
    """Forward speed from the tag size (44 px set point)."""
    if w >= WIDTH_TOO_CLOSE:
        return BACK_OFF_SPEED
    if w >= TARGET_WIDTH:
        return 0.0
    if w < FAR_WIDTH:
        return MAX_FORWARD_SPEED
    gap = (TARGET_WIDTH - w) / max(TARGET_WIDTH - FAR_WIDTH, 1)
    return MIN_TRACK_SPEED + gap * (MAX_FORWARD_SPEED - MIN_TRACK_SPEED)


def steer_from_offset(offset):
    """Steering from the normalised horizontal aim offset (-1 left edge .. +1 right edge): (steer, speed scale, state)."""
    if abs(offset) < STEER_DEADBAND:
        return 0.0, 1.0, "OBS"
    if abs(offset) > EDGE_OFFSET:
        return max(min(STEER_GAIN_EDGE * offset, MAX_STEER), -MAX_STEER), EDGE_SPEED_SCALE, "OBS-EDGE"
    return max(min(STEER_GAIN_NORMAL * offset, MAX_STEER), -MAX_STEER), 1.0, "OBS"


def wheel_commands(speed, steer):
    """Left and right wheel commands, clamped; no reversed wheel while driving forward."""
    left = max(min(speed + steer, WHEEL_MAX), WHEEL_MIN)
    right = max(min(speed - steer, WHEEL_MAX), WHEEL_MIN)
    if speed >= 0.0:
        left, right = max(left, 0.0), max(right, 0.0)
    return left, right

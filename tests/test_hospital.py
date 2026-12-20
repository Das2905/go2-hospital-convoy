"""The hospital layout helpers (task/hospital.py): map/world frames, bed clearance and parking poses, on the real CAD."""
import math
import os
import subprocess
import sys

import pytest

import hospital
from urdf import FOOTPRINT as BED_FOOTPRINT

POSES = [(0.0, 0.0, 0.0), (57.9, -6.8, 1.0), (12.5, 30.0, -2.9), (-4.0, 7.25, math.pi)]
ROOMS = ["32", "36", "42"]


def test_home_is_the_map_origin():
    assert hospital.world_to_map(*hospital.HOME) == pytest.approx((0.0, 0.0, 0.0), abs=1e-12)


@pytest.mark.parametrize("pose", POSES)
def test_world_map_round_trip(pose):
    back = hospital.map_to_world(*hospital.world_to_map(*pose))
    assert back[:2] == pytest.approx(pose[:2], abs=1e-9)
    assert math.remainder(back[2] - pose[2], 2 * math.pi) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("pose", POSES)
def test_yaw_is_wrapped(pose):
    for frame in (hospital.world_to_map(*pose), hospital.map_to_world(*pose)):
        assert -math.pi <= frame[2] <= math.pi


def test_bed_store_has_room_for_the_bed():
    assert hospital.clearance(*hospital.HOME, footprint=BED_FOOTPRINT) > 0.5


def test_clearance_is_negative_inside_a_wall():
    wall = next(b for b in hospital.H["walls"] if b["min"][2] <= hospital.Z_LIDAR <= b["max"][2])
    cx, cy = (wall["min"][0] + wall["max"][0]) / 2, (wall["min"][1] + wall["max"][1]) / 2
    assert hospital.clearance(cx, cy, 0.0, footprint=BED_FOOTPRINT) == -0.01


def test_default_footprint_is_the_bed():
    assert hospital.clearance(*hospital.HOME) == hospital.clearance(*hospital.HOME, footprint=BED_FOOTPRINT)


def test_default_footprint_loads_without_other_imports():
    """Regression: clearance() looked for urdf.py in description/ instead of description/bed/, so it only worked when
    another import had already put description/bed on sys.path."""
    code = ("import sys; sys.path.insert(0, 'task'); import hospital; "
            "print(hospital.clearance(*hospital.HOME))")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert float(out.stdout) > 0.5


@pytest.mark.parametrize("room", ROOMS)
def test_park_pose_is_clear_and_inside_the_room(room):
    x, y, yaw = hospital.park_pose(room)
    assert hospital.clearance(x, y, yaw) >= 0.15
    r = hospital.ROOM[room]
    assert r["min"][0] <= x <= r["max"][0]
    assert r["min"][1] <= y <= r["max"][1]


@pytest.mark.parametrize("room", ROOMS)
def test_park_pose_faces_away_from_the_corridor(room):
    ux, uy = hospital.room_door(room)["into_corridor"]
    _, _, yaw = hospital.park_pose(room)
    assert math.cos(yaw) * ux + math.sin(yaw) * uy == pytest.approx(-1.0, abs=1e-9)


@pytest.mark.parametrize("room", ROOMS)
def test_door_in_starts_in_the_corridor_and_ends_parked(room):
    approach, park = hospital.door_in(room)
    assert approach == hospital.approach_pose(room)
    assert park == hospital.park_pose(room)
    assert hospital.back_out(room) == pytest.approx(math.dist(approach[:2], park[:2]))

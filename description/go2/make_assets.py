"""Assets of the Go2 leader that are not in Unitree's go2_description:

  * meshes/marker_mast.stl   the AprilTag marker mast I designed and 3D-printed (rev. A, PLA), from its
                             Fusion 360 STEP export; turned into the Go2's frame: tag face towards the rear (-x),
                             up = +z, origin at the middle of the clip's underside (where it sits on the bar), metres;
  * meshes/tag36h11_<id>.png the tags for the mast face: tag36h11, 120 mm black square, 15 mm white border = 150 mm,
                             the plate's full width (ids 0 centre, 1 left, 2 right, as the follower expects).

    ~/portfolio_mech/.venv/bin/python description/go2/make_assets.py <mast.step>     # needs cadquery; outputs committed
"""
import os, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "meshes")
TAG_FACE_Z_MM = 15.0          # in the STEP: the tag face is the plate's +z face at z = 15 mm
PLATE_CX_MM = 31.58           # plate centre across (STEP x: -43.42 .. 106.58)
TAG_CY_MM = 92.0              # tag centre height above the clip's underside (STEP y, from the mast CAD)


def mast(step_path):
    import cadquery as cq
    shape = cq.importers.importStep(step_path).val()
    verts, tris = shape.tessellate(0.2, 0.3)
    v = np.array([p.toTuple() for p in verts]) - [PLATE_CX_MM, 0.0, TAG_FACE_Z_MM]
    # STEP (x across, y up, z = tag normal) -> Go2 (x forward, y left, z up): tag normal -> -x, up -> +z, across -> -y
    R = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float)
    v = v @ R.T / 1000.0
    t = np.array(tris)
    with open(os.path.join(OUT, "marker_mast.stl"), "wb") as f:
        f.write(b"marker mast rev A, Go2 frame, m".ljust(80, b" ")); f.write(struct.pack("<I", len(t)))
        for a, b, c in t:
            n = np.cross(v[b] - v[a], v[c] - v[a]); n = n / (np.linalg.norm(n) or 1)
            f.write(struct.pack("<12fH", *n, *v[a], *v[b], *v[c], 0))
    lo, hi = v.min(0), v.max(0)
    print(f"marker_mast.stl: {len(t)} triangles, bbox {np.round(lo, 4)} .. {np.round(hi, 4)} m")


def tags(px_per_cell=64):
    import cv2
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    for i in (0, 1, 2):
        img = cv2.aruco.generateImageMarker(d, i, 8 * px_per_cell)               # 8 x 8 cells incl. black border
        img = cv2.copyMakeBorder(img, px_per_cell, px_per_cell, px_per_cell, px_per_cell, cv2.BORDER_CONSTANT, value=255)
        cv2.imwrite(os.path.join(OUT, f"tag36h11_{i}.png"), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    print("tag36h11_{0,1,2}.png: 10 x 10 cells (150 mm with a 120 mm black square)")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if len(sys.argv) > 1:
        mast(sys.argv[1])
    tags()

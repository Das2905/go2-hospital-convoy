"""KISS-ICP corridor test, step 2 (offline): runs KISS-ICP variants over the recorded corridor walk (out/clouds.npz,
tools/kiss_corridor_record.py) and prints the estimated against the true distance walked -> results/kiss_corridor.txt.

    ./run.sh python tools/kiss_corridor_test.py > results/kiss_corridor.txt
"""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "leader"))
from kiss_icp_node import kiss_config, LIDAR_IN_BASE  # noqa: E402
from kiss_icp.kiss_icp import KissICP  # noqa: E402

d = np.load(os.path.join(ROOT, "out", "clouds.npz")); tr = d["truth"]; N = len(tr)
C = [d[f"c{i}"].astype(np.float64) for i in range(N)]


def yaw(q):
    x, y, z, w = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def T2(p):                                                   # planar true pose
    c, s = np.cos(yaw(p[3:])), np.sin(yaw(p[3:])); T = np.eye(4); T[:2, :2] = [[c, -s], [s, c]]; T[:2, 3] = p[:2]
    return T


ok = ~np.isnan(tr[:, 0]); i0 = int(np.argmax(ok))
Tt = [T2(tr[i]) if ok[i] else None for i in range(N)]
ref = np.linalg.inv(Tt[i0]) @ Tt[-1]
DIST = float(np.linalg.norm(ref[:2, 3]))
Tbl = np.eye(4); Tbl[:3, 3] = LIDAR_IN_BASE


def run(name, crop=True, prior=True, voxel=0.1, rng=10.0):
    c = kiss_config(); c.mapping.voxel_size = voxel; c.data.max_range = rng
    icp = KissICP(c); rs = np.random.default_rng(0)
    for i in range(i0, N):
        p = C[i]; p = p[~((p[:, 0] >= -0.45) & (p[:, 0] <= 0.2) & (np.abs(p[:, 1]) <= 0.28))]   # self-filter
        if crop:
            p = p[(p[:, 2] > -0.30) & (p[:, 2] < 2.3)]                                         # floor / ceiling
        if prior and i > i0:
            D = np.linalg.inv(Tt[i - 1]) @ Tt[i]                       # body motion (truth) as leg odometry:
            D[:2, 3] *= 1.03; D[:2, 3] += rs.normal(0, 0.003, 2)       # +3 % scale, 3 mm noise per frame
            icp.last_delta = np.linalg.inv(Tbl) @ D @ Tbl
        icp.register_frame(p, np.zeros(len(p)))
    est = Tbl @ icp.last_pose @ np.linalg.inv(Tbl)
    e = float(np.linalg.norm(est[:2, 3] - ref[:2, 3]))
    print(f"{name:52s} {np.linalg.norm(est[:2, 3]):6.2f} m  {e:6.2f} m ({100 * e / DIST:.1f} %)", flush=True)


print(f"KISS-ICP on a straight {DIST:.2f} m walk along the main corridor (Sim, {N - i0} clouds; "
      "tools/kiss_corridor_test.py)")
print(f"{'variant':52s} estimate  error")
run("voxel 0.1 only", crop=False, prior=False)
run("voxel 0.1 + floor/ceiling removed", prior=False)
run("voxel 0.1 + floor/ceiling removed + prior (in use)")
run("voxel 0.2 + floor/ceiling removed + odometry prior", voxel=0.2)
run("in use, with max_range 30 m", rng=30.0)
print("odometry prior: true motion +3 % scale, 3 mm noise per frame (the simulated built-in odometry's error model)")

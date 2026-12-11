"""Pose-error statistics (Sim) from a task/pose_logger.py CSV: path length, KISS-ICP odometry drift and SLAM map-pose
error against Gazebo's true pose. Writes a text table and a plot next to the CSV.

    ./run.sh python tools/pose_stats.py out/eval/mapping_poses.csv
"""
import csv, math, os, sys
import numpy as np


def load(path):
    rows = list(csv.DictReader(open(path)))
    f = lambda r, k: float(r[k]) if r.get(k) else math.nan          # noqa: E731
    keys = ["t", "true_x", "true_y", "true_yaw", "odom_x", "odom_y", "odom_yaw", "map_x", "map_y", "map_yaw", "map_t"]
    d = {k: np.array([f(r, k) for r in rows]) for k in keys}
    if np.isnan(d["map_t"]).all():          # older logs without the stamp: a repeated pose dates from its first row
        mt = d["t"].copy()
        for i in range(1, len(mt)):
            if d["map_x"][i] == d["map_x"][i - 1] and d["map_y"][i] == d["map_y"][i - 1]:
                mt[i] = mt[i - 1]
        d["map_t"] = np.where(np.isnan(d["map_x"]), np.nan, mt)
    step = np.hypot(np.diff(d["true_x"]), np.diff(d["true_y"]))
    moving = np.nonzero(step > 0.005)[0]                                 # drop the idle tail after the drive
    end = min(len(step), moving[-1] + 10) + 1 if len(moving) else len(d["t"])
    return {k: v[:end] for k, v in d.items()}


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def main(path):
    d = load(path)
    seg = np.hypot(np.diff(d["true_x"]), np.diff(d["true_y"]))
    dist = np.concatenate([[0], np.cumsum(seg)])
    e_odom = np.hypot(d["odom_x"] - d["true_x"], d["odom_y"] - d["true_y"])
    ok = ~np.isnan(d["map_x"]) & ~np.isnan(d["map_t"])
    at = lambda k: np.interp(d["map_t"], d["t"], d[k])                # truth at the map pose's own stamp  # noqa: E731
    e_map = np.hypot(d["map_x"] - at("true_x"), d["map_y"] - at("true_y"))
    y_map = np.abs(np.degrees(wrap(d["map_yaw"] - np.interp(d["map_t"], d["t"], np.unwrap(d["true_yaw"])))))
    lag = d["t"] - d["map_t"]
    lines = [f"Pose statistics (Sim) — {os.path.basename(path)}",
             f"duration {d['t'][-1] - d['t'][0]:.0f} s sim, true path length {dist[-1]:.1f} m", "",
             f"KISS-ICP odometry (/odom): final error {e_odom[-1]:.2f} m = {100 * e_odom[-1] / dist[-1]:.2f} % of path, "
             f"max {np.nanmax(e_odom):.2f} m",
             f"SLAM map pose (TF map->base_link): RMS {np.sqrt(np.mean(e_map[ok] ** 2)):.2f} m, "
             f"median {np.median(e_map[ok]):.2f} m, p95 {np.percentile(e_map[ok], 95):.2f} m, "
             f"max {e_map[ok].max():.2f} m, final {e_map[ok][-1]:.2f} m",
             f"SLAM map yaw error: median {np.median(y_map[ok]):.2f} deg, max {y_map[ok].max():.2f} deg",
             "(map pose compared with the truth at the stamp of its TF; SLAM Toolbox's lag behind the clock: "
             f"median {np.median(lag[ok]):.2f} s, p95 {np.percentile(lag[ok], 95):.2f} s, max {lag[ok].max():.2f} s)"]
    txt = "\n".join(lines)
    print(txt)
    base = os.path.splitext(path)[0]
    open(base + "_stats.txt", "w").write(txt + "\n")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1.6, 1]})
        ax[0].plot(d["true_x"], d["true_y"], color="#222", lw=2, label="true (Gazebo)")
        ax[0].plot(d["odom_x"], d["odom_y"], color="#c44", lw=1.2, label="KISS-ICP odometry")
        ax[0].plot(d["map_x"], d["map_y"], color="#27c", lw=1.2, label="SLAM map pose")
        ax[0].set_aspect("equal"); ax[0].set_xlabel("x in start frame [m]"); ax[0].set_ylabel("y [m]")
        ax[0].legend(loc="best", frameon=False); ax[0].grid(alpha=.25)
        ax[1].plot(dist, e_odom, color="#c44", lw=1.2, label="odometry")
        ax[1].plot(dist, e_map, color="#27c", lw=1.2, label="map pose")
        ax[1].set_xlabel("distance walked [m]"); ax[1].set_ylabel("position error [m]"); ax[1].grid(alpha=.25)
        ax[1].legend(frameon=False)
        fig.suptitle("Go2 mapping run — pose error vs Gazebo truth (Sim)")
        fig.tight_layout(); fig.savefig(base + "_stats.png", dpi=130)
    except ImportError:
        pass


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out/eval/mapping_poses.csv")

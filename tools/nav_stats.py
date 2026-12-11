"""Navigation statistics (Sim) for a mission run: task/pose_logger.py <log>_poses.csv (truth in the map frame, run
with the 'map' option) + task/convoy_mission.py <log>_mission.json.

  * localization: SLAM Toolbox map pose vs truth (at the pose's TF stamp), while walking and while standing;
  * goals: the true position when the mission judged arrival (its own localization within 0.35 m), and the closest
    true approach to the goal before the next goal was sent;
  * path tracking: the true pose's distance to Nav2's current global plan while walking;
  * goal re-sends after a Nav2 abort.

    ./run.sh python tools/nav_stats.py out/eval/go2_imaging
"""
import csv, json, math, os, sys
import numpy as np


def main(log):
    rows = list(csv.DictReader(open(f"{log}_poses.csv")))
    f = lambda r, k: float(r[k]) if r.get(k) else math.nan          # noqa: E731
    d = {k: np.array([f(r, k) for r in rows]) for k in rows[0].keys()}
    m = json.load(open(f"{log}_mission.json"))
    t = d["t"]; v = np.concatenate([[0], np.hypot(np.diff(d["true_x"]), np.diff(d["true_y"])) / np.maximum(np.diff(t), 1e-3)])
    walking = v > 0.05
    ok = np.isfinite(d["map_x"]) & np.isfinite(d["map_t"])
    at = lambda k: np.interp(d["map_t"], t, d[k])                    # noqa: E731
    e = np.hypot(d["map_x"] - at("true_x"), d["map_y"] - at("true_y"))
    lag = t - d["map_t"]
    L = [f"Navigation statistics (Sim) — {os.path.basename(log)}, mission {m.get('mission')}",
         f"{t[-1] - t[0]:.0f} s, true path {np.sum(v[1:] * np.diff(t)):.1f} m, goal re-sends after a Nav2 abort: {m.get('resends', 0)}",
         "legs: " + ", ".join(f"{g['leg']} {'ok' if g['ok'] else 'FAILED'} {g['t_s']:.0f} s" for g in m["legs"]), "",
         "Localization (SLAM Toolbox map pose vs truth):"]
    for name, sel in (("walking", ok & walking), ("standing", ok & ~walking)):
        if sel.any():
            L.append(f"  {name:8s} RMS {np.sqrt(np.mean(e[sel] ** 2)) * 1000:.0f} mm, p95 {np.percentile(e[sel], 95) * 1000:.0f} mm, "
                     f"max {e[sel].max() * 1000:.0f} mm  (n {sel.sum()})")
    if ok.any():
        L.append(f"  TF lag of the map pose: median {np.median(lag[ok]):.2f} s, max {lag[ok].max():.2f} s")
    if "xtrack" in d and np.isfinite(d["xtrack"][walking]).any():
        x = d["xtrack"][walking]; x = x[np.isfinite(x)]
        L.append(f"Path tracking (true pose to Nav2's plan, walking): RMS {np.sqrt(np.mean(x ** 2)) * 1000:.0f} mm, "
                 f"p95 {np.percentile(x, 95) * 1000:.0f} mm, max {x.max() * 1000:.0f} mm")
    L.append("Goals (true position; arrival = the mission's own localization within 0.35 m; 'through' = a corner-arc point:")
    L.append("       the next goal is given 1.0 m before it, so the Go2 never reaches it by design):")
    goals = m.get("goals", [])
    for i, g in enumerate(goals):
        gx, gy, ga = g["goal_map"]; tr = g["t_reached"]
        t_next = goals[i + 1]["t_sent"] if i + 1 < len(goals) else t[-1]
        xr, yr = np.interp(tr, t, d["true_x"]), np.interp(tr, t, d["true_y"])
        w = (t >= g["t_sent"]) & (t <= t_next)
        dmin = np.min(np.hypot(d["true_x"][w] - gx, d["true_y"][w] - gy)) if w.any() else math.nan
        L.append(f"  {i + 1:2d} world ({g['goal_world'][0]:.2f}, {g['goal_world'][1]:.2f}): {tr - g['t_sent']:5.1f} s, "
                 f"at arrival {math.hypot(xr - gx, yr - gy) * 1000:4.0f} mm, closest {dmin * 1000:4.0f} mm, re-sends {g['resends']}"
                 + ("  through" if g.get("through") else ""))
    txt = "\n".join(L); print(txt); open(f"{log}_nav.txt", "w").write(txt + "\n")


if __name__ == "__main__":
    main(sys.argv[1])

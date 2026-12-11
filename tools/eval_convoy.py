"""Evaluate a convoy run (Sim) from its ground-truth log, scene and follower log.

Inputs (same <log> prefix as task/scenario.py and follower/bed_follower.py -p log:=<log>_follow):
  <log>_truth.csv     true Go2 and bed poses, 10 Hz
  <log>_scene.json    actor waypoints and obstacle footprints
  <log>_follow.csv    the follower's per-frame log (law columns + extensions), optional

Reported, every number Sim:
  * convoy gap: the Go2's tag face to the bed's foot-end bumper (true), and outline to outline;
  * clearances: the Go2's and the bed's outlines to walls / fixtures, to people (circle r 0.25 m) and to placed
    equipment;
  * follower: detection rate, w (mean, std), centre offset RMS, losses / recoveries, longest gap, guard stops, the
    metric range from the tag size against the true tag-to-camera distance.

    ./run.sh python tools/eval_convoy.py out/eval/run1
"""
import csv, json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "task"), os.path.join(ROOT, "description"), os.path.join(ROOT, "description", "bed")]
from hospital import clearance  # noqa: E402
from people import actor_pose  # noqa: E402
from go2 import FOOTPRINT as GO2_FP, MAST_X  # noqa: E402
from urdf import FOOTPRINT as BED_FP  # noqa: E402
from bed import FOLLOW_CAM  # noqa: E402

PERSON_R = 0.25
BED_FRONT = max(p[0] for p in BED_FP)


def outline(fp, x, y, yaw, n=20):
    fp = np.asarray(fp, float)
    e = np.concatenate([np.linspace(fp[i], fp[(i + 1) % len(fp)], n, endpoint=False) for i in range(len(fp))])
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([x + c * e[:, 0] - s * e[:, 1], y + s * e[:, 0] + c * e[:, 1]], 1)


def point_gap(fp, pose, pts):
    """Distance from points (N, 2) to the rectangle fp at pose; 0 inside."""
    x, y, yaw = pose; c, s = math.cos(yaw), math.sin(yaw)
    d = np.atleast_2d(pts) - (x, y); lx, ly = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
    hx, hy = max(p[0] for p in fp), max(p[1] for p in fp); lo = min(p[0] for p in fp)
    cx = (hx + lo) / 2; hxx = (hx - lo) / 2
    return np.hypot(np.maximum(np.abs(lx - cx) - hxx, 0), np.maximum(np.abs(ly) - hy, 0))


def rect_rect(fa, pa, fb, pb):
    return float(min(point_gap(fa, pa, outline(fb, *pb)).min(), point_gap(fb, pb, outline(fa, *pa)).min()))


def stats(a):
    a = np.asarray([v for v in a if np.isfinite(v)])
    if not len(a):
        return "n/a"
    return f"min {a.min():.2f}  mean {a.mean():.2f}  max {a.max():.2f} m"


def follower_stats(path, truth):
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return []
    det = np.array([int(r["detected"]) for r in rows]); t = np.array([float(r["t_s"]) for r in rows])
    w = np.array([float(r["w"]) for r in rows if r["w"]]); off = np.array([float(r["offset"]) for r in rows if r["offset"]])
    guard = np.array([int(r.get("guard") or 0) for r in rows])
    losses = recoveries = 0; gaps = []; start = None
    for i in range(1, len(det)):
        if det[i - 1] and not det[i]:
            losses += 1; start = t[i - 1]
        if not det[i - 1] and det[i] and start is not None:
            recoveries += 1; gaps.append(t[i] - start); start = None
    if start is not None:
        gaps.append(t[-1] - start)
    out = [f"frames {len(rows)} over {t[-1] - t[0]:.0f} s ({len(rows) / max(t[-1] - t[0], 1e-9):.1f} Hz)",
           f"detection rate {100 * det.mean():.1f} %  (adaptive fallback {sum(int(r['adaptive']) for r in rows)} frames)",
           f"w: mean {w.mean():.1f} px, std {w.std():.1f} px (set point 44 px)" if len(w) else "w: n/a",
           f"centre offset RMS {np.sqrt(np.mean(off ** 2)):.3f}" if len(off) else "offset: n/a",
           f"losses {losses}, recoveries {recoveries}, longest gap {max(gaps, default=0):.2f} s",
           f"guard-stopped frames {int(guard.sum())}"]
    rng = [(float(r["t_s"]), float(r["range_m"])) for r in rows if r.get("range_m")]
    if rng and truth is not None:
        T, d = np.asarray(truth[0], float), np.asarray(truth[1], float)
        fin = np.isfinite(T) & np.isfinite(d); T, d = T[fin], d[fin]           # rows logged before both poses came
        errs = [r - np.interp(ts, T, d) for ts, r in rng]
        out.append(f"metric range f*s/w vs true camera-to-tag distance: bias {np.mean(errs):+.3f} m, "
                   f"RMS {np.sqrt(np.mean(np.square(errs))):.3f} m")
    return out


def main(log):
    tr = list(csv.DictReader(open(f"{log}_truth.csv")))
    scene = json.load(open(f"{log}_scene.json"))
    T = np.array([float(r["t"]) for r in tr])
    G = np.array([[float(r["go2_x"]), float(r["go2_y"]), float(r["go2_yaw"])] for r in tr])
    B = np.array([[float(r["bed_x"]), float(r["bed_y"]), float(r["bed_yaw"])] for r in tr])
    have_bed = np.isfinite(B).all(1)
    tag = np.stack([G[:, 0] + np.cos(G[:, 2]) * MAST_X, G[:, 1] + np.sin(G[:, 2]) * MAST_X], 1)
    bump = np.stack([B[:, 0] + np.cos(B[:, 2]) * BED_FRONT, B[:, 1] + np.sin(B[:, 2]) * BED_FRONT], 1)
    cam = np.stack([B[:, 0] + np.cos(B[:, 2]) * FOLLOW_CAM[0], B[:, 1] + np.sin(B[:, 2]) * FOLLOW_CAM[0]], 1)
    gap_tag = np.where(have_bed, np.hypot(*(tag - bump).T), np.nan)
    cam_tag = np.where(have_bed, np.hypot(*(tag - cam).T), np.nan)
    every = slice(None, None, 5)                                       # 2 Hz for the slower checks
    gap_body = [rect_rect(GO2_FP, g, BED_FP, b) if hb else np.nan for g, b, hb in zip(G[every], B[every], have_bed[every])]
    wall_go2 = [clearance(*g, footprint=GO2_FP) for g in G[every]]
    wall_bed = [clearance(*b) for b, hb in zip(B[every], have_bed[every]) if hb]
    dist = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(G[:, :2], axis=0).T))])
    L = [f"Convoy evaluation (Sim) — {os.path.basename(log)}, mission {scene.get('mission')}",
         f"{T[-1] - T[0]:.0f} s sim, Go2 walked {dist[-1]:.1f} m", "",
         "Convoy gap (true):",
         f"  Go2 tag face -> bed bumper     {stats(gap_tag)}",
         f"  Go2 outline  -> bed outline    {stats(gap_body)}",
         "Clearance to walls / fixtures (true outlines, scan plane):",
         f"  Go2  {stats(wall_go2)}", f"  bed  {stats(wall_bed)}"]
    if scene["actors"]:
        L.append("People (circle r 0.25 m) — closest approach:")
        for name, a in scene["actors"].items():
            if name == "warmup":
                continue
            wps = [tuple(w) for w in a["wps"]]
            P = np.array([actor_pose(wps, t)[:2] for t in T])
            dg = [max(float(point_gap(GO2_FP, g, p[None])[0]) - PERSON_R, 0) for g, p in zip(G, P)]
            db = [max(float(point_gap(BED_FP, b, p[None])[0]) - PERSON_R, 0) if hb else np.nan
                  for b, p, hb in zip(B, P, have_bed)]
            ig, ib = int(np.argmin(dg)), int(np.nanargmin(db)) if np.isfinite(db).any() else None
            L.append(f"  {name:17s} Go2 {dg[ig]:.2f} m (t {T[ig]:.0f} s)" +
                     (f", bed {db[ib]:.2f} m (t {T[ib]:.0f} s)" if ib is not None else ""))
    if scene["obstacles"]:
        L.append("Placed equipment — closest approach:")
        for name, o in scene["obstacles"].items():
            x, y, yaw, l, w = o["footprint"]; fp = [[l / 2, w / 2], [l / 2, -w / 2], [-l / 2, -w / 2], [-l / 2, w / 2]]
            dg = min(rect_rect(GO2_FP, g, fp, (x, y, yaw)) for g in G[every])
            db = min((rect_rect(BED_FP, b, fp, (x, y, yaw)) for b, hb in zip(B[every], have_bed[every]) if hb), default=np.nan)
            L.append(f"  {name:17s} Go2 {dg:.2f} m, bed {db:.2f} m")
    fpath = f"{log}_follow.csv"
    if os.path.exists(fpath):
        L += ["", "Bed follower (Sim):"] + ["  " + s for s in follower_stats(fpath, (T, cam_tag))]
    txt = "\n".join(L); print(txt); open(f"{log}_eval.txt", "w").write(txt + "\n")


if __name__ == "__main__":
    main(sys.argv[1])

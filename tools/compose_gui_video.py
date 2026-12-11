"""Compose the combined video from a tools/record_screen.py folder: Gazebo (left) and RViz (right) as recorded from
the screen, the bed's follow camera (with the AprilTag it follows outlined) and the Go2's YOLO view as insets, all on
the simulation's clock, with the mission's current leg as a caption.

    ./run.sh python tools/compose_gui_video.py out/screen/<run> [out.mp4] [--speed 3] [--preview]

--preview writes a few stills (<folder>/preview_*.jpg) instead of the video, to check the crops.
"""
import argparse, bisect, glob, json, os, subprocess
import cv2
import numpy as np
from pupil_apriltags import Detector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FFMPEG = os.path.join(ROOT, ".pixi", "envs", "default", "bin", "ffmpeg")
W, H, FPS = 1920, 1080, 30
# window regions on the main display in points (x0, y0, x1, y1), from config/video/*: the Gazebo 3D view (below its
# title bar and header) and RViz's render panel (below its title bar and tool bar, above its status bar)
GZ_BOX = (0, 112, 860, 880)
RV_BOX = (877, 108, 1449, 858)
TOP, BOTTOM = 58, 40                        # title strip, footer strip
DET = Detector(families="tag36h11", nthreads=2)
INK, DIM, BG = (20, 20, 20), (90, 90, 90), (246, 246, 246)


def frames(folder):
    fs = sorted(glob.glob(os.path.join(folder, "*.jpg")))
    return [int(os.path.basename(f)[:-4]) / 1000.0 for f in fs], fs


def nearest(ts, fs, t):
    if not ts:
        return None
    i = bisect.bisect_left(ts, t)
    i = min(range(max(0, i - 1), min(len(ts), i + 1)), key=lambda j: abs(ts[j] - t))
    return fs[i] if abs(ts[i] - t) < 1.0 else None


def text(img, s, org, scale=0.7, color=INK, thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def inset(canvas, img, x, y, w, label):
    h = int(round(img.shape[0] * w / img.shape[1]))
    canvas[y:y + h, x:x + w] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    cv2.rectangle(canvas, (x - 1, y - 1), (x + w, y + h), (255, 255, 255), 2)
    cv2.rectangle(canvas, (x, y), (x + w - 1, y + 26), (30, 30, 30), -1)
    text(canvas, label, (x + 8, y + 19), 0.52, (255, 255, 255))


def follow_view(path):
    img = cv2.imread(path)
    for d in DET.detect(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)):
        c = d.corners.astype(int)
        cv2.polylines(img, [c], True, (0, 220, 0), 2)
        w = float(np.sqrt(cv2.contourArea(d.corners.astype(np.float32))))
        text(img, f"tag {d.tag_id}  {w:.0f} px", (int(c[:, 0].min()), int(c[:, 1].min()) - 8), 0.6, (0, 220, 0), 2)
    return img


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("folder"); ap.add_argument("out", nargs="?")
    ap.add_argument("--speed", type=float, default=3.0); ap.add_argument("--preview", action="store_true")
    a = ap.parse_args(); F = a.folder
    meta = json.load(open(os.path.join(F, "screen.json"))); sc = meta["screen_scale"]
    clk = np.loadtxt(os.path.join(F, "clock.csv"), delimiter=",", skiprows=1)
    wall2sim = lambda w: float(np.interp(w, clk[:, 0], clk[:, 1]))          # noqa: E731
    sim2wall = lambda s: float(np.interp(s, clk[:, 1], clk[:, 0]))          # noqa: E731
    ev = [json.loads(l) for l in open(os.path.join(F, "events.jsonl"))]
    legs = [e for e in ev if e["k"] == "status"]
    stops = [e for e in ev if e["k"] == "stop"]
    fts, ffs = frames(os.path.join(F, "follow")); yts, yfs = frames(os.path.join(F, "yolo"))
    # the mission: from 3 s before its first leg starts to 4 s after its last one ends
    starts = [e["t"] for e in legs if json.loads(e["v"]).get("state") == "start"]
    ends = [e["t"] for e in legs if json.loads(e["v"]).get("state") in ("done", "failed")]
    s0, s1 = (starts[0] - 3.0, ends[-1] + 4.0) if starts and ends else (clk[0, 1], clk[-1, 1])
    w0, w1 = sim2wall(s0), sim2wall(s1)

    cap = cv2.VideoCapture(os.path.join(F, "screen.mkv"))
    first = meta["first_frame_wall"]

    def leg_at(s):
        cur = None
        for e in legs:
            if e["t"] <= s:
                v = json.loads(e["v"]); cur = (v["leg"], v["state"])
        return cur

    def stopped_at(s):
        cur = False
        for e in stops:
            if e["t"] <= s:
                cur = e["v"]
        return cur

    gx0, gy0, gx1, gy1 = [v * sc for v in GZ_BOX]; rx0, ry0, rx1, ry1 = [v * sc for v in RV_BOX]
    ch = H - TOP - BOTTOM
    gw = int(round((gx1 - gx0) * ch / (gy1 - gy0))); rw = int(round((rx1 - rx0) * ch / (ry1 - ry0)))
    k = W / (gw + rw + 6) if gw + rw + 6 > W else 1.0           # fit both side by side
    gw, rw, chh = int(gw * k), int(rw * k), int(ch * k)
    xg, xr, y = (W - gw - rw - 6) // 2, (W - gw - rw - 6) // 2 + gw + 6, TOP + (ch - chh) // 2

    n_out = int((w1 - w0) / a.speed * FPS)
    picks = list(range(0, n_out, max(1, n_out // 4)))[:4] if a.preview else range(n_out)
    writer = None
    if not a.preview:
        out = a.out or os.path.join(F, "combined.mp4")
        writer = subprocess.Popen([FFMPEG, "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                   "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium",
                                   "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-y", out],
                                  stdin=subprocess.PIPE)
    frame, frame_wall = None, -1e9
    for i in picks:
        wt = w0 + i * a.speed / FPS
        if a.preview:
            cap.set(cv2.CAP_PROP_POS_MSEC, (wt - first) * 1000.0); ok, frame = cap.read()
        else:
            while frame_wall < wt:                                  # read forward to the frame shown at wall time wt
                ok, f = cap.read()
                if not ok:
                    break
                frame, frame_wall = f, first + cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if frame is None:
            break
        st = wall2sim(wt)
        c = np.full((H, W, 3), BG, np.uint8)
        c[y:y + chh, xg:xg + gw] = cv2.resize(frame[gy0:gy1, gx0:gx1], (gw, chh), interpolation=cv2.INTER_AREA)
        c[y:y + chh, xr:xr + rw] = cv2.resize(frame[ry0:ry1, rx0:rx1], (rw, chh), interpolation=cv2.INTER_AREA)
        for x, lab in ((xg, "Gazebo  -  the hospital, the Go2 and the bed"),
                       (xr, "RViz  -  Go2's SLAM map, LiDAR, costmaps, Nav2 path")):
            cv2.rectangle(c, (x, y), (x + len(lab) * 11 + 16, y + 30), (30, 30, 30), -1)
            text(c, lab, (x + 8, y + 21), 0.6, (255, 255, 255))
        fp = nearest(fts, ffs, st); yp = nearest(yts, yfs, st)
        iw = int(gw * 0.27)
        if fp:
            inset(c, follow_view(fp), xg + 12, y + 44, iw, "Bed camera: following the Go2's AprilTag")
        if yp:
            inset(c, cv2.imread(yp), xg + gw - iw - 12, y + 44, iw, "Go2 camera: YOLO people detection")
        text(c, "Unitree Go2 leading an autonomous hospital bed  (simulation)", (24, 38), 0.95, INK, 2)
        L = leg_at(st)
        cap_txt = ("Person in the Go2's path: stop, wait, replan" if stopped_at(st)
                   else (f"{L[0]}" + ("  -  Go2 at its goal, bed closing up" if L[1] == "done" else "") if L else "starting"))
        tw = cv2.getTextSize(cap_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0][0]
        text(c, cap_txt, (W - tw - 24, 38), 0.8, (0, 110, 200), 2)
        text(c, f"ROS 2 Jazzy  |  Gazebo Harmonic  |  SLAM Toolbox  |  Nav2  |  AprilTag follower  |  "
                f"sim time {st - s0 + 3.0:5.1f} s  |  {a.speed:g}x", (24, H - 14), 0.55, DIM)
        if a.preview:
            cv2.imwrite(os.path.join(F, f"preview_{i:05d}.jpg"), c)
        else:
            writer.stdin.write(c.tobytes())
    if writer:
        writer.stdin.close(); writer.wait()
        print("wrote", a.out or os.path.join(F, "combined.mp4"), f"({n_out / FPS:.0f} s)")


if __name__ == "__main__":
    main()

"""Render a recorded convoy run (task/recorder.py during tools/run_mission.sh with REC=true) to a 1920 x 1080 MP4
(layout and style adapted from the autonomous-hospital-bed project's video).

    ./run.sh python tools/render_video.py <run name> [recording folder, default: newest] [--preview]

Layout: chase camera | the bed's follow camera, the tag found by the follower's own detector (w, offset, state) |
the Go2's D435i with the YOLO boxes | floor plan (both robots, trails, Nav2 plan, people) | convoy gap |
speeds | mission legs and events. Every number on screen is from the simulation (Sim).
Variable speed: 2x around events (people near, stops, tag losses, corners), 6x otherwise. Writes out/<run>.mp4.
"""
import bisect, glob, json, math, os, sys
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "task"), os.path.join(ROOT, "follower"), os.path.join(ROOT, "description"),
                os.path.join(ROOT, "description", "bed")]
from hospital import H  # noqa: E402
from people import actor_pose  # noqa: E402
from bed_follower import select_target_tag, tag_width, TARGET_WIDTH  # noqa: E402
from go2 import MAST_X, FOOTPRINT as GO2_FP  # noqa: E402
from urdf import FOOTPRINT as BED_FP  # noqa: E402
from pupil_apriltags import Detector  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
PREVIEW = "--preview" in sys.argv
RUN = args[0]
REC_ROOT = os.path.join(ROOT, "out", "recording")
REC = os.path.abspath(args[1]) if len(args) > 1 else os.path.join(REC_ROOT, open(os.path.join(REC_ROOT, "latest.txt")).read().strip())
EV = os.path.join(ROOT, "out", "eval", RUN)
W, HGT, FPS = 1920, 1080, 30
SLOW, FAST = 2.0, 6.0

FD = "/System/Library/Fonts/"


def font(name, size, idx=0):
    try:
        return ImageFont.truetype(FD + name, size, index=idx)
    except OSError:
        return ImageFont.load_default(size)


F_TITLE = font("Avenir Next.ttc", 28, 2); F_H = font("Avenir Next.ttc", 19, 2); F_S = font("Avenir Next.ttc", 16, 0)
F_XS = font("Avenir Next.ttc", 14, 0); F_NUM = font("Menlo.ttc", 16); F_BIG = font("Avenir Next.ttc", 54, 2)
F_MID = font("Avenir Next.ttc", 26, 0); F_BADGE = font("Avenir Next.ttc", 22, 2)
BG = (16, 20, 26); PANEL = (24, 29, 37); EDGE = (52, 60, 72); TXT = (226, 232, 240); DIM = (140, 152, 168)
ACC = (56, 189, 248); OK = (74, 222, 128); WARN = (251, 191, 36); BAD = (248, 113, 113); ORG = (251, 146, 60)
GO2C = (250, 204, 21); BEDC = (226, 232, 240)
RCOL = {r["id"]: tuple(int(255 * c) for c in r["colour"]) for r in H["rooms"]}

# ------------------------------------------------------------------ data
L = [json.loads(l) for l in open(os.path.join(REC, "signals.jsonl")) if l.strip()]
SCENE = json.load(open(f"{EV}_scene.json")) if os.path.exists(f"{EV}_scene.json") else {"actors": {}, "obstacles": {}}
ACTORS = {k: [tuple(w) for w in v["wps"]] for k, v in SCENE["actors"].items() if k != "warmup"}
ST = [x for x in L if x["k"] == "status"]
if not ST and os.path.exists(f"{EV}_mission.json"):
    # recordings made before the recorder's /mission/status QoS fix have no status: rebuild the leg timeline from the
    # mission's own log (each goal's sent / reached sim time) and the mission's legs
    from convoy_mission import MISSIONS  # noqa: E402
    MJ = json.load(open(f"{EV}_mission.json")); gi = 0
    for (label, wps), leg in zip(MISSIONS[MJ["mission"]], MJ["legs"]):
        G = MJ["goals"][gi:gi + len(wps)]; gi += len(wps)
        if G:
            ST.append({"t": G[0]["t_sent"], "k": "status", "leg": label, "state": "start"})
            ST.append({"t": G[-1]["t_reached"], "k": "status", "leg": label, "state": "done" if leg["ok"] else "failed"})
    ST.sort(key=lambda x: x["t"])


def series(k):
    X = [x for x in L if x["k"] == k]
    return np.array([x["t"] for x in X]), np.array([x["p"] for x in X]) if X else np.zeros((0, 3))


GT, GP = series("go2"); BT, BP = series("bed")
t_start = (ST[0]["t"] - 3.0) if ST else GT[0]
t_end = (ST[-1]["t"] + 5.0) if ST else GT[-1]


def speed(T, P):
    V = np.zeros(len(T))
    for i in range(len(T)):
        a, b = max(i - 3, 0), min(i + 3, len(T) - 1)
        V[i] = np.hypot(*(P[b, :2] - P[a, :2])) / max(T[b] - T[a], 1e-6)
    return V


GV, BV = speed(GT, GP), speed(BT, BP)
BPi = np.stack([np.interp(GT, BT, BP[:, k]) for k in range(3)], 1) if len(BT) else None
TAG = np.stack([GP[:, 0] + np.cos(GP[:, 2]) * MAST_X, GP[:, 1] + np.sin(GP[:, 2]) * MAST_X], 1)
BUMP = np.stack([BPi[:, 0] + np.cos(BPi[:, 2]) * 1.07, BPi[:, 1] + np.sin(BPi[:, 2]) * 1.07], 1)
GAP = np.hypot(*(TAG - BUMP).T)


def outline_gap(fp, pose, px, py):
    x, y, yaw = pose; c, s = math.cos(yaw), math.sin(yaw); dx, dy = px - x, py - y
    lx, ly = c * dx + s * dy, -s * dx + c * dy; hx = max(p[0] for p in fp); hy = max(p[1] for p in fp)
    return math.hypot(max(abs(lx) - hx, 0.0), max(abs(ly) - hy, 0.0))


PGAP = np.full(len(GT), 9.9)                                   # closest person to either robot's outline
for w in ACTORS.values():
    for i, t in enumerate(GT):
        px, py, _ = actor_pose(w, t)
        if abs(px - GP[i, 0]) < 8 and abs(py - GP[i, 1]) < 8:
            PGAP[i] = min(PGAP[i], outline_gap(GO2_FP, GP[i], px, py) - 0.25, outline_gap(BED_FP, BPi[i], px, py) - 0.25)

FOL = [x for x in L if x["k"] == "follower"]; PAC = [x for x in L if x["k"] == "pacer"]
HUM = [x for x in L if x["k"] == "human"]; STP = [x for x in L if x["k"] == "stop"]
PLAN = [x for x in L if x["k"] == "plan"]


def last(X, t, default=None):
    k = bisect.bisect_right([x["t"] for x in X], t) - 1
    return X[k] if k >= 0 else default


def frames(kind):
    fs = sorted(glob.glob(os.path.join(REC, kind, "*.jpg")))
    return np.array([int(os.path.basename(f)[:-4]) / 1000 for f in fs]), fs


CH_T, CH_F = frames("chase"); FO_T, FO_F = frames("follow"); YO_T, YO_F = frames("yolo")
sel = (CH_T >= t_start) & (CH_T <= t_end); CH_T, CH_F = CH_T[sel], [f for f, s in zip(CH_F, sel) if s]
DET = Detector(families="tag36h11", nthreads=2, quad_decimate=1.0, refine_edges=1)

# events -> slow motion
EV_T = np.array([x["t"] for x in ST] + [x["t"] for x in FOL if x["s"].startswith(("COAST", "SEARCH", "STOP"))]
                + [x["t"] for x in HUM if x["v"]] + [x["t"] for x in PAC if x["s"] in ("wait", "lost")])


def slow_at(t):
    if len(EV_T) and np.min(np.abs(EV_T - t)) < 3.0:
        return True
    i = int(np.clip(np.searchsorted(GT, t), 0, len(GT) - 1))
    return PGAP[i] < 2.5 or abs(math.remainder(GP[i, 2] - BPi[i, 2], 2 * math.pi)) > 0.5


# ------------------------------------------------------------------ drawing helpers
def panel(d, x0, y0, x1, y1, title=None):
    d.rounded_rectangle([x0, y0, x1, y1], 10, fill=PANEL, outline=EDGE)
    if title:
        d.text((x0 + 14, y0 + 8), title, font=F_H, fill=TXT)


def fit(path, w, h):
    return cv2.resize(cv2.imread(path)[:, :, ::-1], (w, h), interpolation=cv2.INTER_AREA)


def badge(d, x, y, text, f=F_BADGE, col=TXT):
    bw = d.textlength(text, font=f) + 28; bh = f.size + 16
    d.rounded_rectangle([x, y, x + bw, y + bh], 8, fill=(16, 20, 26))
    d.text((x + 14, y + bh / 2), text, font=f, fill=col, anchor="lm")
    return y + bh + 8


def chart(d, x0, y0, x1, y1, t, lines, ymax, limits=(), ylabel="", window=40.0, step=None):
    d.rectangle([x0, y0, x1, y1], fill=(19, 23, 30), outline=EDGE)
    X = lambda tt: x0 + (tt - (t - window)) / window * (x1 - x0)            # noqa: E731
    Y = lambda v: y1 - np.clip(v / ymax, 0, 1) * (y1 - y0)                 # noqa: E731
    for v in np.arange(0, ymax + 1e-9, step or ymax / 4):
        d.line([x0, Y(v), x1, Y(v)], fill=(34, 40, 50)); d.text((x0 - 6, Y(v)), f"{v:g}", font=F_XS, fill=DIM, anchor="rm")
    for v, col, lab in limits:
        yy = Y(v)
        for xx in range(int(x0), int(x1), 12):
            d.line([xx, yy, min(xx + 6, x1), yy], fill=col, width=2)
        d.text((x0 + 8, yy - 3), lab, font=F_XS, fill=col, anchor="lb")
    for TT, YY, col in lines:
        k = (TT > t - window) & (TT <= t)
        if k.sum() > 1:
            d.line(list(zip(X(TT[k]), Y(YY[k]))), fill=col, width=2)
    d.text((x0 + 6, y0 + 4), ylabel, font=F_XS, fill=DIM)


MX0, MX1, MY0, MY1 = 8.0, 64.0, -9.5, 19.5            # the part of the floor the missions use
MAP_W, MAP_H = 560, 236
MS = min(MAP_W / (MX1 - MX0), MAP_H / (MY1 - MY0))


def mp(x, y):
    return (MAP_W - (MX1 - MX0) * MS) / 2 + (x - MX0) * MS, (MY1 - y) * MS


def base_map():
    img = Image.new("RGB", (MAP_W, MAP_H), (19, 23, 30)); d = ImageDraw.Draw(img)
    for r in H["rooms"]:
        c = RCOL[r["id"]]; f = tuple(int(0.35 * v + 0.65 * 30) for v in c)
        d.rectangle([*mp(r["min"][0], r["max"][1]), *mp(r["max"][0], r["min"][1])], fill=f)
    for w in H["walls"]:
        d.rectangle([*mp(w["min"][0], w["max"][1]), *mp(w["max"][0], w["min"][1])], fill=(150, 158, 170))
    for o in SCENE.get("obstacles", {}).values():
        x, y, yaw, l, wd = o["footprint"]; c, s = math.cos(yaw), math.sin(yaw)
        d.polygon([mp(x + c * u - s * v, y + s * u + c * v) for u, v in ((l / 2, wd / 2), (l / 2, -wd / 2), (-l / 2, -wd / 2), (-l / 2, wd / 2))], fill=(120, 120, 140))
    return img


BASE = base_map()


def robot(d, pose, fp, col):
    x, y, yaw = pose; c, s = math.cos(yaw), math.sin(yaw)
    d.polygon([mp(x + c * u - s * v, y + s * u + c * v) for u, v in fp], fill=col, outline=BG)


def draw_map(t):
    img = BASE.copy(); d = ImageDraw.Draw(img)
    p = last(PLAN, t)
    if p and t - p["t"] < 6 and len(p["xy"]) > 1:
        d.line([mp(*q) for q in p["xy"]], fill=ACC, width=2)
    j = int(np.searchsorted(GT, t, side="right"))
    for P, col in ((GP, GO2C), (BPi, BEDC)):
        tr = [mp(*q[:2]) for q in P[max(0, j - 4000):j:5]]
        if len(tr) > 1:
            d.line(tr, fill=tuple(int(v * 0.55) for v in col), width=1)
    for w in ACTORS.values():
        px, py, _ = actor_pose(w, t); x, y = mp(px, py); d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=ORG)
    if j > 0:
        bfp = [(u, v) for u, v in BED_FP]; robot(d, BPi[j - 1], bfp, BEDC); robot(d, GP[j - 1], [(u, v) for u, v in GO2_FP], GO2C)
    return img


def follow_view(t):
    """The follow camera frame with the follower's own tag detection drawn in (same detector and size measure)."""
    j = int(np.clip(np.searchsorted(FO_T, t, side="right") - 1, 0, len(FO_F) - 1))
    bgr = cv2.imread(FO_F[j]); g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    tag, shift = select_target_tag(DET.detect(g))
    img = Image.fromarray(bgr[:, :, ::-1]); d = ImageDraw.Draw(img)
    d.line([320, 0, 320, 480], fill=(90, 100, 115)); info = None
    if tag is not None:
        c = np.asarray(tag.corners); d.polygon([tuple(p) for p in c], outline=OK, width=3)
        w = tag_width(c); off = (tag.center[0] + shift - 320) / 320
        d.line([tag.center[0] + shift, 0, tag.center[0] + shift, 480], fill=OK)
        info = (tag.tag_id, w, off)
    return img, info


# ------------------------------------------------------------------ frame
def compose(t, f_chase, play):
    canvas = Image.new("RGB", (W, HGT), BG); d = ImageDraw.Draw(canvas)
    d.text((22, 14), "Go2 + autonomous hospital bed · AprilTag convoy", font=F_TITLE, fill=TXT)
    d.text((W - 22, 20), f"simulation (Gazebo Harmonic) · ROS 2 Jazzy · Nav2 · {play:g}× speed", font=F_S, fill=DIM, anchor="ra")
    canvas.paste(Image.fromarray(fit(f_chase, 1280, 720)), (0, 60))
    s = last(ST, t, {}); y = 76
    if s:
        y = badge(d, 16, y, f"{s.get('leg', '')}  ·  {s.get('state', '')}")
    i = int(np.clip(np.searchsorted(GT, t), 0, len(GT) - 1))
    h = last(HUM, t); stp = last(STP, t); pac = last(PAC, t); fol = last(FOL, t)
    if stp and stp["v"]:
        y = badge(d, 16, y, "Go2: person in its path, stopped (wait-and-replan)", F_S, BAD)
    elif h and h["v"]:
        y = badge(d, 16, y, "Go2: YOLO person in the path", F_S, WARN)
    if pac and pac["s"] in ("wait", "slow", "lost"):
        y = badge(d, 16, y, {"wait": "Go2 waits for the bed (convoy pacer)", "slow": "Go2 slows for the bed (convoy pacer)",
                             "lost": "bed lost: Go2 waits, staff alarm"}[pac["s"]], F_S, WARN)
    if fol and not fol["s"].startswith("OBS"):
        y = badge(d, 16, y, f"bed follower: {fol['s'].replace('+GUARD', ' + LiDAR guard')}", F_S, WARN)
    elif fol and "GUARD" in fol["s"]:
        y = badge(d, 16, y, "bed: LiDAR guard holds it (something within 0.45 m ahead)", F_S, WARN)
    # follow camera (4:3) and the Go2's YOLO view
    img, info = follow_view(t)
    canvas.paste(img.resize((640, 480)), (1280, 60))
    lab = "bed follow camera · AprilTag 36h11 on the Go2's mast"
    d.rounded_rectangle([1290, 70, 1290 + d.textlength(lab, font=F_XS) + 20, 96], 6, fill=(16, 20, 26))
    d.text((1300, 83), lab, font=F_XS, fill=TXT, anchor="lm")
    if info:
        tid, w, off = info
        d.rounded_rectangle([1290, 500, 1910, 532], 6, fill=(16, 20, 26))
        d.text((1300, 516), f"tag {tid}   w {w:5.1f} px (set point {TARGET_WIDTH})   offset {off:+.2f}   "
                            f"{fol['s'] if fol else ''}", font=F_NUM, fill=OK, anchor="lm")
    else:
        d.rounded_rectangle([1290, 500, 1600, 532], 6, fill=(16, 20, 26)); d.text((1300, 516), "no tag in view", font=F_NUM, fill=BAD, anchor="lm")
    if len(YO_F):
        j = int(np.clip(np.searchsorted(YO_T, t, side="right") - 1, 0, len(YO_F) - 1))
        canvas.paste(Image.fromarray(fit(YO_F[j], 424, 240)), (1280, 548))
        d.text((1290, 556), "Go2 D435i · YOLOv8n", font=F_XS, fill=TXT)
    panel(d, 1712, 548, W - 10, 788, "Convoy")
    d.text((1726, 584), f"gap {GAP[i]:4.2f} m", font=F_NUM, fill=TXT)
    d.text((1726, 608), f"Go2 {GV[i]:4.2f} m/s", font=F_NUM, fill=GO2C)
    d.text((1726, 632), f"bed {np.interp(t, BT, BV):4.2f} m/s", font=F_NUM, fill=BEDC)
    g = PGAP[i]; d.text((1726, 656), f"person {g:4.1f} m" if g < 9 else "person –", font=F_NUM, fill=ORG)
    d.text((1726, 690), "true values (Gazebo);", font=F_XS, fill=DIM); d.text((1726, 708), "the robots never read them", font=F_XS, fill=DIM)
    # bottom row
    yb0, yb1 = 796, HGT - 12
    panel(d, 10, yb0, 590, yb1); canvas.paste(draw_map(t), (20, yb0 + 8))
    d.text((24, yb1 - 20), "Go2 (yellow) · bed (white) · Nav2 plan · people (orange)", font=F_XS, fill=DIM)
    panel(d, 600, yb0, 1250, yb1, "Gap: Go2 tag to bed bumper")
    chart(d, 645, yb0 + 40, 1232, yb1 - 28, t, [(GT, GAP, TXT)], 4.0, limits=[(1.30, OK, "1.30 m = 44 px set point"), (0.72, BAD, "0.72 m = back off")],
          ylabel="m", step=1.0)
    panel(d, 1260, yb0, W - 10, yb1, "Speed")
    chart(d, 1305, yb0 + 40, W - 28, yb1 - 28, t, [(GT, GV, GO2C), (BT, BV, BEDC)], 0.6, ylabel="m/s", step=0.2,
          limits=[(0.30, DIM, "Go2 0.30 m/s (Nav2 RPP)")])
    return canvas


def card(lines, sub=None):
    canvas = Image.new("RGB", (W, HGT), BG); d = ImageDraw.Draw(canvas); y = 300
    for text, f, col in lines:
        d.text((W / 2, y), text, font=f, fill=col, anchor="mm"); y += f.size * 1.7
    if sub:
        d.text((W / 2, HGT - 90), sub, font=F_S, fill=DIM, anchor="mm")
    return canvas


def outro_lines():
    """The run's own evaluation (tools/nav_stats.py, tools/eval_convoy.py), as plain sentences."""
    import re
    ev = open(f"{EV}_eval.txt").read() if os.path.exists(f"{EV}_eval.txt") else ""
    nav = open(f"{EV}_nav.txt").read() if os.path.exists(f"{EV}_nav.txt") else ""
    num = lambda pat, txt: (re.search(pat, txt).groups() if re.search(pat, txt) else None)  # noqa: E731
    lines = [("This run, measured in the simulation", F_BIG, TXT)]
    legs = re.findall(r"(ok|FAILED) \d+ s", nav)
    if legs:
        n_ok = legs.count("ok")
        lines.append((f"{n_ok} of {len(legs)} legs completed, no goal sent twice" if "re-sends after a Nav2 abort: 0" in nav
                      else f"{n_ok} of {len(legs)} legs completed", F_MID, OK if n_ok == len(legs) else BAD))
    d = num(r"detection rate ([\d.]+) %", ev); g = num(r"losses (\d+), recoveries \d+, longest gap ([\d.]+) s", ev)
    if d and g:
        lines.append((f"bed saw the tag in {d[0]} % of frames; " + ("never lost it" if g[0] == "0" else
                      f"{g[0]} short losses, longest {g[1]} s"), F_MID, TXT))
    gp = num(r"tag face -> bed bumper\s+min ([\d.]+)\s+mean ([\d.]+)", ev)
    if gp:
        lines.append((f"gap from the Go2's tag to the bed: {gp[1]} m on average, never under {gp[0]} m", F_MID, TXT))
    wg, wb = num(r"Go2  min ([\d.]+)", ev), num(r"bed  min ([\d.]+)", ev)
    if wg and wb:
        lines.append((f"closest wall: Go2 {wg[0]} m, bed {wb[0]} m (the bed store's 2.0 m door)", F_MID, TXT))
    ppl = re.findall(r"^\s+(\w+)\s+Go2 [\d.]+ m \(t [\d.]+ s\), bed ([\d.]+) m", ev, re.M)
    if ppl:
        lines.append((f"{len(ppl)} people walked the corridor; closest to the bed {min(float(b) for _, b in ppl):.2f} m", F_MID, TXT))
    return lines


def timeline():
    out = []; acc = 0.0
    for i, t in enumerate(CH_T):
        sp = SLOW if slow_at(t) else FAST
        dt = min(max(CH_T[i + 1] - t, 0.0), 0.5) if i + 1 < len(CH_T) else 0.07
        acc += dt / sp * FPS
        while acc >= 1.0:
            out.append((i, sp)); acc -= 1.0
    return out


def main():
    out = os.path.join(ROOT, "out", f"{RUN}.mp4")
    tl = timeline()
    if PREVIEW:
        os.makedirs(os.path.join(ROOT, "out", "video_preview"), exist_ok=True)
        for n, k in enumerate(np.linspace(0, len(tl) - 1, 12).astype(int)):
            i, sp = tl[k]
            compose(CH_T[i], CH_F[i], sp).save(os.path.join(ROOT, "out", "video_preview", f"frame_{n:02d}.jpg"), quality=88)
        print(f"12 preview frames in out/video_preview ({len(tl) / FPS:.0f} s video, {CH_T[-1] - CH_T[0]:.0f} s sim)")
        return
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"avc1"), FPS, (W, HGT))
    intro = card([("Unitree Go2 leads, the hospital bed follows its AprilTag", F_BIG, TXT),
                  ("Go2: KISS-ICP, SLAM Toolbox, Nav2 RPP and YOLO wait-and-replan on a simulated Go2", F_MID, DIM),
                  ("bed: a camera-only AprilTag follower on the autonomous hospital bed", F_MID, DIM),
                  ("no link between the robots: the bed sees only the tag; the Go2 sees only the bed in its LiDAR", F_S, ACC)],
                 sub="simulation recording (Gazebo Harmonic); 2× around events, 6× otherwise")
    for _ in range(int(4 * FPS)):
        vw.write(np.asarray(intro)[:, :, ::-1])
    lastf = None
    for n, (i, sp) in enumerate(tl):
        if lastf is None or lastf[0] != i:
            lastf = (i, np.asarray(compose(CH_T[i], CH_F[i], sp))[:, :, ::-1])
        vw.write(lastf[1])
        if n % 300 == 0:
            print(f"frame {n}/{len(tl)}", flush=True)
    outro = card(outro_lines(), sub="all numbers measured in the simulation against Gazebo's true poses")
    for _ in range(int(7 * FPS)):
        vw.write(np.asarray(outro)[:, :, ::-1])
    vw.release()
    print(f"wrote {out}: {(len(tl) + 11 * FPS) / FPS:.0f} s")


if __name__ == "__main__":
    main()

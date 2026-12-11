"""Screen recording of a GUI run (Gazebo on the left, RViz on the right of the main display) for the combined video.

Two processes, so that a fault in one does not end the other (tools/record_gui_video.sh starts both once the run's
windows are up; both stop on SIGTERM, which run_mission's stop.sh sends when the mission is over):

    ./run.sh python tools/record_screen.py <out dir> ros      the ROS side: saves the bed's follow camera and the
        Go2's YOLO image with their simulation time (<out>/follow, <out>/yolo), the clock (<out>/clock.csv: wall
        time, simulation time) and the mission's and follower's state (<out>/events.jsonl), so
        tools/compose_gui_video.py can line them up with the screen;
    ./run.sh python tools/record_screen.py <out dir> screen   waits for the clock, points Gazebo's GUI camera at
        the bed, following it from behind and above (/gui/track) so the bed and the Go2 ahead stay in view, and
        records the main display with ffmpeg (AVFoundation) to <out>/screen.mkv, noting when its first frame was
        taken (wall clock) from ffmpeg's input start time on the host clock (<out>/screen.json).
"""
import json, os, queue, re, signal, subprocess, sys, threading, time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FFMPEG = os.path.join(ROOT, ".pixi", "envs", "default", "bin", "ffmpeg")
SCREEN = "Capture screen 0"                       # the main display (AVFoundation device name)
# GUI camera behind and above the bed, high enough (walls are 3 m) to see the Go2 ahead over the bed; TRACK_OFFSET="x,y,z"
OFF = [float(v) for v in os.environ.get("TRACK_OFFSET", "-3.2,0,4.8").split(",")]
TRACK = ('track_mode: FOLLOW, follow_target: {name: "hospital_bed"}, '
         'follow_offset: {x: %g, y: %g, z: %g}, follow_pgain: 0.08' % tuple(OFF))


def screen_index():
    out = subprocess.run([FFMPEG, "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                         capture_output=True, text=True).stderr
    m = re.search(r"\[(\d+)\] " + SCREEN, out)
    if not m:
        sys.exit("no AVFoundation device '%s' (screen recording permission?)" % SCREEN)
    return m.group(1)


class Rec(Node):
    def __init__(self, out):
        super().__init__("screen_recorder", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.out = out
        for d in ("follow", "yolo"):
            os.makedirs(os.path.join(out, d), exist_ok=True)
        new = not os.path.exists(os.path.join(out, "clock.csv"))            # appends after a restart
        self.clock = open(os.path.join(out, "clock.csv"), "a")
        if new:
            self.clock.write("wall,sim\n")
        self.events = open(os.path.join(out, "events.jsonl"), "a")
        self.sim = 0.0; self.last_clock = 0.0; self.last = {"follow": -1.0, "yolo": -1.0}
        self.create_subscription(Clock, "/clock", self.on_clock, 10)
        self.create_subscription(Image, "/bed/follow_camera/image", lambda m: self.image("follow", m, 0.1),
                                 qos_profile_sensor_data)
        self.create_subscription(Image, "/yolo/debug_image", lambda m: self.image("yolo", m, 0.1),
                                 qos_profile_sensor_data)
        q = QoSProfile(depth=10, durability=DurabilityPolicy.VOLATILE, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(String, "/mission/status", lambda m: self.event("status", m.data), q)
        self.create_subscription(String, "/bed/follower/state", lambda m: self.event("follower", m.data), 10)
        self.create_subscription(Bool, "/nav_emergency_stop", lambda m: self.event("stop", bool(m.data)), 10)
        self.prev = {}
        self.jobs = queue.Queue(maxsize=60)
        threading.Thread(target=self._writer, daemon=True).start()

    def on_clock(self, m):
        self.sim = m.clock.sec + m.clock.nanosec * 1e-9
        w = time.time()
        if w - self.last_clock >= 0.1:
            self.clock.write(f"{w:.3f},{self.sim:.3f}\n"); self.clock.flush(); self.last_clock = w

    def event(self, kind, data):
        if kind != "status" and self.prev.get(kind) == data:            # state topics: on change only
            return
        self.prev[kind] = data
        self.events.write(json.dumps({"t": round(self.sim, 3), "k": kind, "v": data}) + "\n"); self.events.flush()

    def image(self, kind, m, period):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if t - self.last[kind] < period:
            return
        self.last[kind] = t
        a = np.array(m.data, np.uint8).reshape(m.height, m.width, -1)          # own copy, written by the writer thread
        try:
            self.jobs.put_nowait((kind, t, m.encoding, a))
        except queue.Full:
            pass

    def _writer(self):
        while True:
            kind, t, enc, a = self.jobs.get()
            if enc in ("rgb8", "rgba8"):
                a = cv2.cvtColor(np.ascontiguousarray(a[:, :, :3]), cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(self.out, kind, f"{int(round(t * 1000)):09d}.jpg"), np.ascontiguousarray(a[:, :, :3]),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])


def track():
    subprocess.run(["gz", "topic", "-t", "/gui/track", "-m", "gz.msgs.CameraTrack", "-p", TRACK], capture_output=True)


def sim_time(out):
    try:
        return float(open(os.path.join(out, "clock.csv")).read().split()[-1].split(",")[1])
    except (OSError, IndexError, ValueError):
        return 0.0


def ros_main(out):
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    rclpy.init(); node = Rec(out)
    print("saving camera images, clock and events", flush=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    print("stopped", flush=True)


def screen_main(out):
    while sim_time(out) <= 0.0:                                  # simulation running (clock.csv from the ROS side)
        time.sleep(0.5)
    for _ in range(3):                                           # the GUI may still be loading the scene
        track(); time.sleep(1.0)
    log = open(os.path.join(out, "ffmpeg.log"), "w")
    wall0, up0 = time.time(), time.clock_gettime(time.CLOCK_UPTIME_RAW)
    ff = subprocess.Popen([FFMPEG, "-hide_banner", "-nostats", "-f", "avfoundation", "-pixel_format", "nv12",
                           "-capture_cursor", "0", "-framerate", "30", "-i", f"{screen_index()}:none",
                           "-c:v", "h264_videotoolbox", "-b:v", "16M", "-y", os.path.join(out, "screen.mkv")],
                          stdin=subprocess.PIPE, stdout=log, stderr=log, text=True, start_new_session=True)
    start = None
    for _ in range(100):                                         # "Duration: N/A, start: <host clock s>, ..."
        m = re.search(r"start: ([0-9.]+)", open(os.path.join(out, "ffmpeg.log")).read())
        if m:
            start = float(m.group(1)); break
        time.sleep(0.1)
    first_wall = wall0 + (start - up0) if start else wall0 + 0.4
    json.dump({"first_frame_wall": first_wall, "screen_scale": 2}, open(os.path.join(out, "screen.json"), "w"))
    print(f"recording the screen (first frame at wall {first_wall:.3f})", flush=True)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *a: stop.set()); signal.signal(signal.SIGINT, lambda *a: stop.set())
    while not stop.is_set() and ff.poll() is None:               # keep the GUI camera on the bed (a request sent
        track(); stop.wait(10.0)                                 # while the GUI was still loading is lost)
    try:                                                         # stop.sh may have ended ffmpeg already
        ff.stdin.write("q"); ff.stdin.flush(); ff.wait(timeout=30)
    except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
        pass
    print("stopped", flush=True)


def main():
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    (ros_main if sys.argv[2] == "ros" else screen_main)(out)


if __name__ == "__main__":
    main()

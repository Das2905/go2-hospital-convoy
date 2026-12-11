"""Recorder for the demo video (adapted from the autonomous-hospital-bed project's recorder). Start it with the
simulation running and stop it with Ctrl-C / SIGTERM; tools/render_video.py turns the folder into the video.

Spawns a chase camera (1280 x 720, 15 Hz) behind and above the convoy (it looks at the point between the Go2 and
the bed, along the convoy's heading) and writes out/recording/<date-time>/ (newest: latest.txt):
  chase/<sim ms>.jpg    the chase camera
  follow/<sim ms>.jpg   the bed's follow camera (what the tag follower sees), 640 x 480, 10 Hz
  yolo/<sim ms>.jpg     the Go2's D435i colour image with the YOLO boxes (/yolo/debug_image), as published
  signals.jsonl         one JSON object per line, sim time t [s]:
      {"k": "go2" | "bed", "p": [x, y, yaw]}     true poses (Gazebo, world frame), 10 Hz
      {"k": "status", ...}                       /mission/status (task/convoy_mission.py)
      {"k": "follower", "s"}                     /bed/follower/state, on change
      {"k": "pacer", "s"}                        /convoy/pacer, on change
      {"k": "human", "v"}                        /yolo/human_in_path, on change
      {"k": "stop", "v"}                         /nav_emergency_stop (wait-and-replan), on change
      {"k": "go2_cmd" | "bed_cmd", "v", "w"}     /cmd_vel (Sport API bridge input) and /bed/cmd_vel, 10 Hz
      {"k": "plan", "xy": [[x, y], ...]}         Nav2's plan (world frame, every ~0.4 m), every 2 s
The actors' scripts come from task/scenario.py's <log>_scene.json (give its path to the renderer).

    ./run.sh python task/recorder.py
"""
import json, math, os, queue, signal, sys, threading, time
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
from std_msgs.msg import Bool, String
from geometry_msgs.msg import Twist
from nav_msgs.msg import Path
from sensor_msgs.msg import Image
from gz.transport13 import Node as GzNode
from gz.msgs10.image_pb2 import Image as GzImage
from gz.msgs10.pose_pb2 import Pose
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.msgs10.boolean_pb2 import Boolean

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "task"))
from people import spawn  # noqa: E402
from convoy_mission import MAP_ORIGIN  # noqa: E402

CHASE_RATE, FOLLOW_RATE, YOLO_RATE = 15.0, 10.0, 7.5
BACK, UP, HFOV = 6.0, 7.0, 1.22
TAU_YAW, TAU_POS = 2.0, 0.4


def map_to_world(x, y):
    x0, y0, a0 = MAP_ORIGIN; c, s = math.cos(a0), math.sin(a0)
    return x0 + c * x - s * y, y0 + s * x + c * y


def chase_sdf():
    return f"""<?xml version="1.0"?><sdf version="1.9"><model name="chase_cam"><pose>58 -12 7 0 0.8 1.57</pose>
  <link name="link"><gravity>false</gravity><kinematic>true</kinematic>
    <sensor name="chase" type="camera"><topic>chase_camera/image</topic><update_rate>{CHASE_RATE}</update_rate>
      <always_on>1</always_on><camera><horizontal_fov>{HFOV}</horizontal_fov><image><width>1280</width>
      <height>720</height><format>R8G8B8</format></image><clip><near>0.2</near><far>70</far></clip></camera></sensor>
  </link></model></sdf>"""


class Recorder(Node):
    def __init__(self, out):
        super().__init__("recorder", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.out = out
        for d in ("chase", "follow", "yolo"):
            os.makedirs(os.path.join(out, d), exist_ok=True)
        self.sig = open(os.path.join(out, "signals.jsonl"), "w"); self.lock = threading.Lock()
        self.jobs = queue.Queue(maxsize=400); self.n = {"chase": 0, "follow": 0, "yolo": 0}
        self.last = {k: -1.0 for k in ("chase", "follow", "yolo", "go2", "bed", "go2_cmd", "bed_cmd", "plan")}
        self.pose = {}; self.state = {}
        threading.Thread(target=self._writer, daemon=True).start()
        self.gz = GzNode()
        spawn(chase_sdf(), "chase_cam").wait()
        self.gz.subscribe(GzImage, "/chase_camera/image", lambda m: self._gz_image("chase", m, CHASE_RATE))
        self.gz.subscribe(GzImage, "/bed/follow_camera/image", lambda m: self._gz_image("follow", m, FOLLOW_RATE))
        self.gz.subscribe(Pose_V, "/world/hospital/dynamic_pose/info", self._poses)
        q = QoSProfile(depth=10, durability=DurabilityPolicy.VOLATILE, reliability=ReliabilityPolicy.RELIABLE)  # as published
        self.create_subscription(String, "/mission/status", lambda m: self.write(**{**json.loads(m.data), "t": self.now(), "k": "status"}), q)
        self.create_subscription(String, "/bed/follower/state", lambda m: self.on_change("follower", m.data), 10)
        self.create_subscription(String, "/convoy/pacer", lambda m: self.on_change("pacer", m.data), 10)
        self.create_subscription(Bool, "/yolo/human_in_path", lambda m: self.on_change("human", bool(m.data)), 10)
        self.create_subscription(Bool, "/nav_emergency_stop", lambda m: self.on_change("stop", bool(m.data)), 10)
        self.create_subscription(Twist, "/cmd_vel", lambda m: self._cmd("go2_cmd", m), 20)
        self.create_subscription(Twist, "/bed/cmd_vel", lambda m: self._cmd("bed_cmd", m), 20)
        self.create_subscription(Path, "/plan", self._plan, 5)
        self.create_subscription(Image, "/yolo/debug_image", self._yolo, qos_profile_sensor_data)
        self.create_timer(10.0, self._tick)
        threading.Thread(target=self._chase, daemon=True).start()

    def _tick(self):
        with self.lock:
            self.sig.flush()
        self.get_logger().info(f"recording: {self.n}")

    def now(self):
        return round(self.get_clock().now().nanoseconds * 1e-9, 3)

    def write(self, **kw):
        with self.lock:
            self.sig.write(json.dumps(kw) + "\n")

    def on_change(self, k, v):
        if self.state.get(k) != v:
            self.state[k] = v; self.write(t=self.now(), k=k, s=v) if k in ("follower", "pacer") else self.write(t=self.now(), k=k, v=v)

    def _queue(self, kind, t, rgb):
        try:
            self.jobs.put_nowait((kind, t, rgb))
        except queue.Full:
            pass

    def _gz_image(self, kind, m, rate):
        t = m.header.stamp.sec + m.header.stamp.nsec * 1e-9
        if t - self.last[kind] < 1.0 / rate - 1e-3:
            return
        self.last[kind] = t
        self._queue(kind, t, np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3).copy())

    def _yolo(self, m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if t - self.last["yolo"] < 1.0 / YOLO_RATE - 1e-3:
            return
        self.last["yolo"] = t
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)[:, :, :3].copy()
        if m.encoding.lower().startswith("bgr"):
            img = img[:, :, ::-1].copy()
        self._queue("yolo", t, img)

    def _writer(self):
        while True:
            kind, t, rgb = self.jobs.get()
            cv2.imwrite(os.path.join(self.out, kind, f"{int(round(t * 1000)):010d}.jpg"),
                        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
            self.n[kind] += 1

    def _poses(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        for p in msg.pose:
            k = {"go2": "go2", "hospital_bed": "bed"}.get(p.name)
            if k is None:
                continue
            yaw = 2 * math.atan2(p.orientation.z, p.orientation.w)
            self.pose[k] = (t, p.position.x, p.position.y, yaw)
            if t - self.last[k] >= 0.1 - 1e-4:
                self.last[k] = t; self.write(t=round(t, 3), k=k, p=[round(p.position.x, 3), round(p.position.y, 3), round(yaw, 3)])

    def _cmd(self, k, m):
        t = self.now()
        if t - self.last[k] >= 0.1 - 1e-4:
            self.last[k] = t; self.write(t=t, k=k, v=round(m.linear.x, 3), w=round(m.angular.z, 3))

    def _plan(self, m):
        t = self.now()
        if t - self.last["plan"] < 2.0 or not m.poses:
            return
        self.last["plan"] = t; xy = []; px = None
        for p in m.poses:
            x, y = map_to_world(p.pose.position.x, p.pose.position.y)
            if px is None or math.hypot(x - px[0], y - px[1]) > 0.4:
                xy.append([round(x, 2), round(y, 2)]); px = (x, y)
        self.write(t=t, k="plan", xy=xy)

    def _chase(self):
        """Behind and above the convoy, looking at the point between the Go2 and the bed along the convoy's heading
        (bed -> Go2; the Go2's heading when they are close); filtered so turns swing the view slowly."""
        cam = None; t_prev = None
        while True:
            time.sleep(0.05)
            g = self.pose.get("go2")
            if g is None:
                continue
            t, gx, gy, gyaw = g; b = self.pose.get("bed")
            if b is not None and math.hypot(gx - b[1], gy - b[2]) > 1.5:
                tx, ty = (gx + b[1]) / 2, (gy + b[2]) / 2; yaw = math.atan2(gy - b[2], gx - b[1])
            else:
                tx, ty, yaw = gx, gy, gyaw
            if cam is None:
                cam = [tx, ty, yaw]
            else:
                dt = max(t - t_prev, 0.0)
                ky, kp = 1 - math.exp(-dt / TAU_YAW), 1 - math.exp(-dt / TAU_POS)
                cam[2] += ky * math.remainder(yaw - cam[2], 2 * math.pi)
                cam[0] += kp * (tx - cam[0]); cam[1] += kp * (ty - cam[1])
            t_prev = t
            m = Pose(); m.name = "chase_cam"
            m.position.x = cam[0] - BACK * math.cos(cam[2]); m.position.y = cam[1] - BACK * math.sin(cam[2]); m.position.z = UP
            pitch = math.atan2(UP - 0.5, BACK)
            cy, sy, cp, sp = math.cos(cam[2] / 2), math.sin(cam[2] / 2), math.cos(pitch / 2), math.sin(pitch / 2)
            m.orientation.w, m.orientation.x, m.orientation.y, m.orientation.z = cy * cp, -sy * sp, cy * sp, sy * cp
            try:
                self.gz.request("/world/hospital/set_pose", m, Pose, Boolean, 200)
            except Exception:                                          # noqa: BLE001
                pass


def main():
    rec_root = os.path.join(ROOT, "out", "recording")
    out = os.path.join(rec_root, time.strftime("%Y%m%d-%H%M%S")); os.makedirs(out, exist_ok=True)
    open(os.path.join(rec_root, "latest.txt"), "w").write(os.path.basename(out))
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    rclpy.init(); n = Recorder(out)
    print(f"recording to {os.path.relpath(out, ROOT)}", flush=True)
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.sig.flush()


if __name__ == "__main__":
    main()
